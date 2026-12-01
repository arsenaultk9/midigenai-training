import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import symusic
from midigenai import tokenizer
from midigenai.attributes import header_for_score
from midigenai.sequence_format import Specials

from generate_with_onnx import (
    generate_music,
    generate_with_onnx,
    repeated_ngram_next_tokens,
    top_k_sampling,
)


class CacheSession:
    def __init__(self, output_prefix, cache_axis):
        self.output_prefix = output_prefix
        self.cache_axis = cache_axis
        self.cache_lengths = []

    def get_inputs(self):
        return [SimpleNamespace(name=name) for name in ("ids", "past_k0", "past_v0")]

    def get_outputs(self):
        names = ("logits", f"{self.output_prefix}_k0", f"{self.output_prefix}_v0")
        return [SimpleNamespace(name=name) for name in names]

    def run(self, output_names, inputs):
        past = inputs["past_k0"]
        self.cache_lengths.append(past.shape[self.cache_axis])
        np.testing.assert_array_equal(past, inputs["past_v0"])
        shape = list(past.shape)
        shape[self.cache_axis] = inputs["ids"].shape[1]
        rows = np.ones(shape, dtype=np.float32)
        cache = (
            rows if self.output_prefix == "new"
            else np.concatenate((past, rows), axis=self.cache_axis)
        )
        return [np.array([[0.0, 100.0]]), cache, cache]


class GenerateWithOnnxTests(unittest.TestCase):
    def test_top_k_includes_ties_at_cutoff_and_samples_by_probability(self):
        logits = np.array([3.0, 2.0, 2.0, 0.0])
        with patch("numpy.random.choice", return_value=0) as choice:
            top_k_sampling(logits, top_k=2, temperature=1.0)
        probs = choice.call_args.kwargs["p"]
        self.assertEqual(probs[3], 0)
        self.assertGreater(probs[1], 0)
        self.assertAlmostEqual(probs[1], probs[2])
        self.assertAlmostEqual(probs[0] / probs[1], np.e)

    def test_end_token_stops_generation(self):
        session = CacheSession("new", 1)
        generated = generate_with_onnx(
            session, [3], {"n_layers": 1, "n_heads": 2, "head_dim": 3},
            4, eos_id=1,
        )
        self.assertEqual(generated, [])
        self.assertEqual(session.cache_lengths, [0])

    def test_minimum_length_masks_end_token(self):
        session = CacheSession("new", 1)
        generated = generate_with_onnx(
            session, [3], {"n_layers": 1, "n_heads": 2, "head_dim": 3},
            4, eos_id=1, min_new_tokens=2,
        )
        self.assertEqual(generated, [0, 0])
        self.assertEqual(session.cache_lengths, [0, 1, 2])

    def test_invalid_continuation_tokens_are_not_sampled(self):
        session = CacheSession("new", 1)
        generated = generate_with_onnx(
            session, [3], {"n_layers": 1, "n_heads": 2, "head_dim": 3},
            2, ban_ids=[1],
        )
        self.assertEqual(generated, [0, 0])

    def test_ngram_ban_blocks_previous_sequence_not_unrelated_tokens(self):
        self.assertEqual(repeated_ngram_next_tokens([1, 2, 3, 1, 2, 4, 1, 2], 3), {3, 4})
        self.assertEqual(repeated_ngram_next_tokens([1], 3), set())
        session = CacheSession("new", 1)
        generated = generate_with_onnx(
            session, [1], {"n_layers": 1, "n_heads": 2, "head_dim": 3},
            3, no_repeat_ngram_size=2,
        )
        self.assertEqual(generated, [1, 0, 1])

    def test_cache_grows_with_prompt_and_each_generated_token(self):
        config = {"n_layers": 1, "n_heads": 2, "head_dim": 3}
        for prefix, axis in (("new", 1), ("present", 2)):
            with self.subTest(prefix=prefix):
                session = CacheSession(prefix, axis)
                generated = generate_with_onnx(session, [3, 4, 5], config, 4)
                self.assertEqual(generated, [1, 1, 1, 1])
                self.assertEqual(session.cache_lengths, [0, 3, 4, 5])

    def test_unrecognized_cache_outputs_fail_explicitly(self):
        session = CacheSession("unknown", 1)
        with self.assertRaisesRegex(ValueError, "unrecognized KV cache"):
            generate_with_onnx(
                session, [3], {"n_layers": 1, "n_heads": 2, "head_dim": 3}, 1
            )

    def test_midi_primer_uses_upstream_prompt_and_preserves_tempo(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tok = tokenizer.build_tokenizer(scheme="v4")
            tokenizer.save_tokenizer(tok, root / "tokenizer.json")
            (root / "manifest.json").write_text(json.dumps({
                "version": "test", "vocab_size": len(tok.vocab),
                "files": {"cpu": {"file": "model.onnx"}},
            }))
            (root / "model.onnx").touch()
            score = symusic.Score(480)
            track = symusic.Track()
            track.notes.append(symusic.Note(time=0, duration=480, pitch=60, velocity=80))
            score.tracks.append(track)
            score.tempos.append(symusic.Tempo(time=0, qpm=90))
            primer = root / "primer.mid"
            score.dump_midi(primer)
            output = root / "out.mid"
            session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
            with (
                patch("generate_with_onnx.rt.get_available_providers", return_value=["CPUExecutionProvider"]),
                patch("generate_with_onnx.rt.InferenceSession", return_value=session),
                patch("generate_with_onnx.generate_with_onnx", return_value=[]) as decode,
            ):
                generate_music(
                    str(root), input_midi=str(primer), output_path=str(output),
                    max_tokens=8, min_new_tokens=4,
                )
            sp = Specials.from_tokenizer(tok)
            primer_score = symusic.Score(str(primer))
            header = sp.header_ids_for(
                tok, header_for_score(primer_score, tempo=primer_score.tempos[0].qpm)
            )
            self.assertEqual(
                decode.call_args.kwargs["prompt_ids"],
                [sp.bos, *header, *tokenizer.encode_midi(tok, primer)],
            )
            self.assertEqual(decode.call_args.kwargs["top_k"], 50)
            self.assertEqual(decode.call_args.kwargs["min_new_tokens"], 4)
            self.assertAlmostEqual(symusic.Score(str(output)).tempos[0].qpm, 90, places=2)

    def test_default_tempo_overrides_decoder_tempo(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tok = tokenizer.build_tokenizer(scheme="v4")
            tokenizer.save_tokenizer(tok, root / "tokenizer.json")
            (root / "manifest.json").write_text(json.dumps({
                "version": "test", "vocab_size": len(tok.vocab),
                "files": {"cpu": {"file": "model.onnx"}},
            }))
            (root / "model.onnx").touch()
            primer_score = symusic.Score(480)
            primer_score.tempos.append(symusic.Tempo(time=0, qpm=120))
            primer = root / "primer.mid"
            primer_score.dump_midi(primer)
            output = root / "out.mid"
            decoded_score = symusic.Score(480)
            decoded_score.tempos.append(symusic.Tempo(time=0, qpm=19))

            class FakeGenerator:
                tokenizer = SimpleNamespace(decode=lambda _ids: decoded_score)

                @staticmethod
                def detect_tempo(_path):
                    return 120.0

                @staticmethod
                def make_header(_path, tempo):
                    return []

                @staticmethod
                def encode_midi_file(_path):
                    return [3]

                @staticmethod
                def fit_to_context(prompt, max_tokens):
                    return prompt, max_tokens

                @staticmethod
                def generate_ids(*_args, **_kwargs):
                    return []

            session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
            with (
                patch("generate_with_onnx.rt.get_available_providers", return_value=["CPUExecutionProvider"]),
                patch("generate_with_onnx.rt.InferenceSession", return_value=session),
                patch("generate_with_onnx.Generator", return_value=FakeGenerator()),
            ):
                generate_music(
                    str(root), input_midi=str(primer), output_path=str(output),
                    max_tokens=8,
                )

            self.assertAlmostEqual(symusic.Score(str(output)).tempos[0].qpm, 120, places=2)


if __name__ == "__main__":
    unittest.main()
