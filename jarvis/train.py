"""Pretrain (next-token prediction on packed .bin) or SFT (loss only on assistant tokens).

    python train.py --mode pretrain --data data/packed --max_steps 60000
    python train.py --mode sft --data data/sft/sft_mix.jsonl --init checkpoints/pretrain_last.pt \
        --seq_len 1024 --micro_bs 2 --accum 32 --lr 1e-4 --warmup 50 --max_steps 800
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from jarvis.chat import build_example, with_system
from jarvis.model import Jarvis, JarvisConfig

IGNORE = -100


def lr_at(step, max_lr, warmup, total, min_ratio=0.1):
    min_lr = max_lr * min_ratio
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * t)) * (max_lr - min_lr)


class PretrainData:
    def __init__(self, path, seq_len):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.T = seq_len

    def batch(self, B, device):
        ix = np.random.randint(0, len(self.data) - self.T - 1, size=B)
        x = np.stack([self.data[i:i + self.T] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + self.T] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


class SFTData:
    def __init__(self, path, tok, seq_len):
        self.T = seq_len
        self.pad = tok.token_to_id("<|pad|>")
        # Examples longer than the window are DROPPED, not truncated: truncating from the end
        # can cut off the assistant reply, leaving nothing to learn from.
        self.items, too_long, no_target = [], 0, 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                msgs = with_system(json.loads(line)["messages"])
                ids, labels = build_example(tok, msgs)
                if len(ids) > seq_len + 1:
                    too_long += 1
                    continue
                if all(l == IGNORE for l in labels):
                    no_target += 1
                    continue
                self.items.append((ids, labels))
        print(f"SFT examples kept: {len(self.items):,}  dropped as too long: {too_long:,}  "
              f"without assistant tokens: {no_target:,}")
        if not self.items:
            raise SystemExit(f"No SFT examples fit seq_len={seq_len}. Raise --seq_len (try 1024).")

    def batch(self, B, device):
        x = torch.full((B, self.T), self.pad, dtype=torch.long)
        y = torch.full((B, self.T), IGNORE, dtype=torch.long)
        for b, (ids, labels) in enumerate(random.choices(self.items, k=B)):
            n = len(ids) - 1
            x[b, :n] = torch.tensor(ids[:-1])   # input at position t is token t
            y[b, :n] = torch.tensor(labels[1:])  # target at t is token t+1, masked if not trained
        return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, data, device, batches=20, B=4):
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = data.batch(B, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def save(path, model, opt, step, cfg):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "step": step, "cfg": cfg.__dict__}, path)
    print(f"saved {path} (step {step})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--init", default=None, help="load weights only (typical for SFT)")
    ap.add_argument("--resume", default=None, help="load weights, optimizer and step")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--max_steps", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--grad_ckpt", action="store_true", help="trade speed for memory on the 6 GB card")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.set_float32_matmul_precision("high")
    os.makedirs(a.out, exist_ok=True)

    tok = Tokenizer.from_file(a.tokenizer)
    cfg = JarvisConfig(vocab_size=tok.get_vocab_size(), grad_checkpointing=a.grad_ckpt)
    assert a.seq_len <= cfg.max_seq_len, "seq_len exceeds the configured context"
    model = Jarvis(cfg).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    if a.mode == "pretrain":
        train_data = PretrainData(os.path.join(a.data, "train.bin"), a.seq_len)
        val_data = PretrainData(os.path.join(a.data, "val.bin"), a.seq_len)
    else:
        train_data = SFTData(a.data, tok, a.seq_len)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.95), fused=device.type == "cuda",
    )

    start = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"] + 1
        print(f"resumed from step {ck['step']}")
    elif a.init:
        model.load_state_dict(torch.load(a.init, map_location=device, weights_only=False)["model"])
        print(f"initialised weights from {a.init}")

    model.train()
    tokens_per_step = a.micro_bs * a.accum * a.seq_len
    t0 = time.time()
    for step in range(start, a.max_steps):
        lr = lr_at(step, a.lr, a.warmup, a.max_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)

        total_loss = 0.0
        for _ in range(a.accum):
            x, y = train_data.batch(a.micro_bs, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, loss = model(x, y)
            (loss / a.accum).backward()
            total_loss += loss.item() / a.accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0:
            dt = max(time.time() - t0, 1e-6)
            tps = tokens_per_step * 50 / dt if step > start else 0
            print(f"step {step:>6}  loss {total_loss:.4f}  lr {lr:.2e}  tok/s {tps:,.0f}")
            t0 = time.time()
        if a.mode == "pretrain" and step > 0 and step % a.eval_every == 0:
            print(f"  val loss {evaluate(model, val_data, device):.4f}")
        if (step > 0 and step % a.save_every == 0) or step == a.max_steps - 1:
            save(os.path.join(a.out, f"{a.mode}_last.pt"), model, opt, step, cfg)


if __name__ == "__main__":
    main()
