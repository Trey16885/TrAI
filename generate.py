"""Generate text from a trained TrAI checkpoint. Usage: python generate.py "prompt" [n_tokens]"""
import sys

import torch

from trai.model import TrAI


def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "The"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load("trai.pt", map_location=device, weights_only=False)
    chars = ckpt["chars"]
    stoi = {c: i for i, c in enumerate(chars)}

    model = TrAI(ckpt["cfg"]).to(device)
    model.load_state_dict(ckpt["model"])

    idx = torch.tensor([[stoi[c] for c in prompt if c in stoi]], device=device)
    out = model.generate(idx, max_new_tokens=n)
    print("".join(chars[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
