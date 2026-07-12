# TrAI

A super AI — a small, fast GPT-style language model in pure PyTorch. One tiny codebase, no dependencies beyond `torch`.

## Features
- Decoder-only transformer: RMSNorm, SwiGLU, rotary embeddings, weight tying
- Character-level tokenizer built from your training text
- Trains and generates in seconds on CPU or GPU

## Quickstart

```bash
pip install -r requirements.txt

# train on any text file
python train.py data.txt

# generate from the trained checkpoint
python generate.py "Once upon a time"
```

## Files
- `trai/model.py` — the TrAI architecture
- `train.py` — training loop, saves `trai.pt`
- `generate.py` — sampling from a checkpoint

## Default config
| dim | layers | heads | context | params |
|-----|--------|-------|---------|--------|
| 256 | 6      | 8     | 256     | ~5M    |

Tune `Config` in `trai/model.py` to scale up.
