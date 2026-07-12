"""Train TrAI on a text file (character-level). Usage: python train.py data.txt"""
import sys

import torch

from trai.model import Config, TrAI


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data.txt"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    cfg = Config(vocab_size=len(chars))
    model = TrAI(cfg).to(device)
    print(f"TrAI: {sum(p.numel() for p in model.parameters()):,} params, "
          f"vocab {len(chars)}, device {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    batch, seq = 32, cfg.max_seq_len

    def get_batch():
        ix = torch.randint(len(data) - seq - 1, (batch,))
        x = torch.stack([data[i:i + seq] for i in ix])
        y = torch.stack([data[i + 1:i + seq + 1] for i in ix])
        return x.to(device), y.to(device)

    model.train()
    for step in range(steps):
        x, y = get_batch()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"step {step:5d}  loss {loss.item():.4f}")

    torch.save({"model": model.state_dict(), "cfg": cfg, "chars": chars}, "trai.pt")
    print("saved trai.pt")


if __name__ == "__main__":
    main()
