# ONNX Model Music Generation

This guide explains how to generate MIDI continuations with an ONNX model and the midigenai tokenizer.

## Overview

The script performs the following steps:

1. **Loads an ONNX model** from the models folder (e.g., `models/orchestral-scratch/`)
2. **Loads a MIDI primer** or creates a random single-note primer using symusic with:
   - Random pitch (configurable range, default: C2-C6)
   - Random duration (configurable range, default: 0.25-2.0 beats)
3. **Encodes the primer** using the midigenai tokenizer
4. **Generates a continuation** using the upstream prompt format and top-k sampling
5. **Decodes to MIDI** using the midigenai tokenizer
6. **Outputs the result** as a MIDI file

## Prerequisites

- Python 3.14+
- Project dependencies installed: `uv sync`
- A trained ONNX model exported to the `models/` folder (see [TRAINING.md](./TRAINING.md) for exporting)
- The tokenizer matching the model (auto-detected from common locations)

Activate the virtual environment before running the examples:

```bash
source .venv/bin/activate
```

For the downloaded `v5` model, place its matching
[`tokenizer.json`](https://huggingface.co/nicholasbien/midigenai/blob/main/v5/tokenizer.json)
in `models/generic/`. A tokenizer from a different training run may be incompatible.

## Basic Usage

### Generate with Default Settings

```bash
python generate_with_onnx.py models/orchestral
```

This will:
- Use the GPU model when the CUDA provider is available, otherwise the CPU model (int8 quantized)
- Generate up to 512 tokens with top-k=50 and temperature=1.0 (stopping at EOS)
- Save output to `generated.mid`
- Use a random seed each time

### Generate with Specific Output File

```bash
python generate_with_onnx.py models/orchestral-scratch -o my_generation.mid
```

### Continue a MIDI File

A longer musical primer provides more context than a single random note:

```bash
python generate_with_onnx.py models/generic --input-midi riff.mid --min-new-tokens 256
```

The output includes the primer and its continuation, at the primer's first
tempo (120 BPM if absent). The primer may be truncated to fit the model context.
`--min-new-tokens` prevents the model from ending immediately after the primer.

### Generate with Reproducible Results

Use `--seed` to get consistent generations:

```bash
python generate_with_onnx.py models/orchestral-scratch --seed 42 -o seeded.mid
```

## Advanced Options

### Token Generation

Control the number of tokens generated:

```bash
python generate_with_onnx.py models/orchestral-scratch -t 256
```

Shorter sequences for quick testing:

```bash
python generate_with_onnx.py models/orchestral-scratch -t 50
```

### Sampling Parameters

**Reducing exact repetition**

The model can repeat phrases, especially with a one-note primer. To prevent
the same token sequence from occurring twice, set an n-gram size:

```bash
python generate_with_onnx.py models/generic --no-repeat-ngram-size 12
```

This is disabled by default. It blocks exact token sequences, not repeated
musical phrases expressed with different tokens, and may change musical structure.

**Top-k Sampling (Default)**

The upstream generator samples from the 50 highest-scoring tokens by default.
Change the cutoff with `--top-k`, or select top-p instead:

```bash
python generate_with_onnx.py models/generic --top-k 50
```

**Top-p Sampling (Nucleus Sampling, Optional)**

Top-p controls diversity. Lower values = more conservative, higher values = more diverse:

```bash
# Conservative (more predictable)
python generate_with_onnx.py models/orchestral-scratch -p 0.7

# Balanced
python generate_with_onnx.py models/orchestral-scratch -p 0.9

# Diverse (more creative)
python generate_with_onnx.py models/orchestral-scratch -p 0.95
```

**Temperature**

Temperature controls randomness. Lower = more deterministic, higher = more random:

```bash
# Deterministic
python generate_with_onnx.py models/orchestral-scratch --temperature 0.5

# Balanced (default)
python generate_with_onnx.py models/orchestral-scratch --temperature 1.0

# Very creative
python generate_with_onnx.py models/orchestral-scratch --temperature 1.5
```

### Primer Note

Control the random primer note characteristics:

**Custom pitch range** (MIDI pitch values: 0-127, e.g., 36=C2, 60=C4, 84=C6):

```bash
# Bass range
python generate_with_onnx.py models/orchestral-scratch --min-pitch 36 --max-pitch 60

# High range
python generate_with_onnx.py models/orchestral-scratch --min-pitch 72 --max-pitch 96
```

### Device Selection

By default, the script selects the GPU model when ONNX Runtime provides the
CUDA execution provider; otherwise it selects the CPU model. `--cpu` forces
the CPU execution provider and prefers the CPU model:

```bash
# Force CPU
python generate_with_onnx.py models/orchestral-scratch --cpu

# Use GPU (default if available)
python generate_with_onnx.py models/orchestral-scratch
```

### Custom Tokenizer Path

If the tokenizer is not auto-detected:

```bash
python generate_with_onnx.py models/orchestral-scratch \
  --tokenizer-path /path/to/tokenizer.json
```

## Complete Examples

### Quick Test Generation

```bash
python generate_with_onnx.py models/orchestral-scratch \
  -t 50 \
  --seed 42 \
  -o test.mid
```

### High-Quality Generation

```bash
python generate_with_onnx.py models/orchestral-scratch \
  -t 512 \
  -p 0.85 \
  --temperature 1.0 \
  --seed 123 \
  -o high_quality.mid
```

### Batch Generation with Different Seeds

```bash
for seed in 1 2 3 4 5; do
  python generate_with_onnx.py models/orchestral-scratch \
    -t 256 \
    --seed $seed \
    -o generation_seed_$seed.mid
done
```

### Creative Generation (High Diversity)

```bash
python generate_with_onnx.py models/orchestral-scratch \
  -t 256 \
  -p 0.95 \
  --temperature 1.3 \
  -o creative.mid
```

## Command-Line Arguments

```
usage: generate_with_onnx.py [-h] [--tokenizer-path TOKENIZER_PATH]
                             [-o OUTPUT] [-t TOKENS] [-p TOP_P | --top-k TOP_K]
                             [--temperature TEMPERATURE] [-s SEED]
                             [--min-pitch MIN_PITCH] [--max-pitch MAX_PITCH]
                             [--cpu] [--no-repeat-ngram-size NO_REPEAT_NGRAM_SIZE]
                             [--min-new-tokens MIN_NEW_TOKENS] [--input-midi INPUT_MIDI]
                             model_path

positional arguments:
  model_path            Path to the model folder (e.g., models/orchestral-scratch)

options:
  --tokenizer-path TOKENIZER_PATH
                        Path to tokenizer.json (auto-detected if not provided)
  -o, --output OUTPUT   Output MIDI file path (default: generated.mid)
  -t, --tokens TOKENS   Maximum tokens to generate (default: 512)
  -p, --top-p TOP_P     Use top-p sampling instead of top-k (e.g. 0.9)
  --top-k TOP_K         Top-k sampling parameter (default: 50)
  --temperature TEMPERATURE
                        Sampling temperature (default: 1.0)
  -s, --seed SEED       Random seed for reproducibility (optional)
  --min-pitch MIN_PITCH Minimum MIDI pitch for primer note (default: 36 = C2)
  --max-pitch MAX_PITCH Maximum MIDI pitch for primer note (default: 84 = C6)
  --cpu                 Prefer CPU model over GPU
  --no-repeat-ngram-size NO_REPEAT_NGRAM_SIZE
                        Forbid repeated token sequences of this size (0 disables; minimum 2)
  --min-new-tokens MIN_NEW_TOKENS
                        Minimum tokens before EOS is allowed (default: 0)
  --input-midi INPUT_MIDI
                        MIDI file to continue (default: random single note)
```

## Technical Details

### ONNX Model Support

The script supports ONNX models exported from midigenai training runs:

- **GPU model**: `decoder-webgpu-q4.onnx` (4-bit quantized)
- **CPU model**: `decoder-wasm-int8.onnx` (8-bit quantized)

The script selects the model based on the available ONNX Runtime execution providers.

### Top-p Sampling

Top-p (nucleus) sampling works by:
1. Sorting tokens by probability
2. Selecting the top tokens whose cumulative probability exceeds `top_p`
3. Sampling from this subset according to its renormalized probabilities

This avoids generating low-probability tokens while maintaining diversity.

### Token Encoding/Decoding

Tokens are encoded/decoded using the midigenai tokenizer. The upstream
`Generator` adds the beginning-of-sequence and MIDI attribute header, fits
the context and postprocesses the continuation. Generation stops at EOS, and
v4 continuation-only special tokens are masked.

## Troubleshooting

### "Tokenizer not found"

The script looks for `tokenizer.json` in:
1. Model folder
2. Parent of model folder
3. `data/orchestral/prepared/tokenizer.json`

If still not found, provide it explicitly:

```bash
python generate_with_onnx.py models/orchestral-scratch \
  --tokenizer-path /path/to/tokenizer.json
```

### Inference Performance

Generation speed depends on:
- Hardware (GPU >> CPU)
- Model size (reflected in layer/head counts from `manifest.json`)
- Number of tokens to generate
- Quantization (int8 is faster than fp32, but slightly lower quality)

For CPU generation, int8 models are significantly faster than full precision.

### Generated Music Quality

Generation quality depends on:
1. Model training quality
2. Primer note (some pitches may work better than others)
3. Sampling parameters
4. Number of tokens generated

Experiment with different seeds and parameters to find what works best for your use case.
The model itself may repeat a primer even when using the upstream generator;
sampling settings and a longer primer can change the result, but cannot
guarantee variation.

## See Also

- [Training](./TRAINING.md) - How to train models
- [Main Documentation](./README.md) - Project overview
- [midigenai Repository](https://github.com/nicholasbien/midigenai) - Original library
