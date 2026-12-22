# Owner: B
"""Training loop. Reads configs/train.yaml, uses A's pairs, saves checkpoints to ckpt/."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src import audio, losses, model
from src.audio import SAMPLE_RATE
from src.data import get_pairs

KINDS = ("speaker", "style", "room", "content")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Awaaz.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument(
        "--run-name", default="baseline", help="checkpoints go to <ckpt_dir>/<run-name>/"
    )
    parser.add_argument("--resume", action="store_true", help="continue from last.pt")
    parser.add_argument("--epochs", type=int, default=None, help="override configs/train.yaml")
    parser.add_argument(
        "--max-steps", type=int, default=0, help="stop after N steps (0 = full run)"
    )
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    return parser.parse_args(argv)


def load_train_config(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def save_checkpoint(path, state):
    """Write atomically, so an interrupted run never leaves a truncated checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def collect_clips(split, kinds, max_pairs=None):
    """All waveforms A can give us for one split, from both sides of every pair."""
    clips = []
    for kind in kinds:
        pairs = get_pairs(split, kind, max_pairs=max_pairs)
        for wav_a, wav_b, _labels in pairs:
            clips.extend([wav_a, wav_b])
    return clips


def to_mel(wav):
    """Reference mel from C's audio module, as a float tensor."""
    return torch.as_tensor(audio.mel(wav), dtype=torch.float32)


def preflight():
    """Fail fast, before downloading WavLM weights, when another owner's code is a stub."""
    try:
        audio.mel(np.zeros(SAMPLE_RATE, dtype=np.float32))
    except NotImplementedError:
        raise SystemExit("src.audio.mel is not implemented yet (owner C); cannot train") from None


def run_epoch(model_, clips, optimizer, device, max_steps=0, step=0, grad_clip=1.0):
    model_.train()
    total, count = 0.0, 0
    for wav in clips:
        x = torch.as_tensor(wav, dtype=torch.float32, device=device)
        target = to_mel(wav).to(device)
        codes = model_.encode(x)
        pred = model_.decode(codes)
        loss = losses.mel_l1_loss(pred, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model_.parameters() if p.requires_grad], grad_clip
        )
        optimizer.step()

        total += float(loss.detach())
        count += 1
        step += 1
        if max_steps and step >= max_steps:
            break
    return total / max(count, 1), count, step


@torch.no_grad()
def evaluate(model_, clips, device):
    model_.eval()
    total, count = 0.0, 0
    for wav in clips:
        x = torch.as_tensor(wav, dtype=torch.float32, device=device)
        target = to_mel(wav).to(device)
        total += float(losses.mel_l1_loss(model_.decode(model_.encode(x)), target))
        count += 1
    return total / max(count, 1)


def build_optimizer(model_, cfg):
    params = [p for p in model_.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        params, lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.0))
    )


def build_scheduler(optimizer, cfg, total_steps):
    warmup = int(cfg.get("warmup_steps", 0))

    def rate(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, rate)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs

    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.get("ckpt_dir", "ckpt")) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"

    try:
        train_clips = collect_clips("train", KINDS)
        val_clips = collect_clips("val", KINDS)
    except NotImplementedError:
        raise SystemExit("src.data.get_pairs is not implemented yet (owner A)") from None
    except FileNotFoundError as exc:
        raise SystemExit(f"A's prepared data is missing: {exc}") from None
    if not train_clips:
        raise SystemExit("no training clips; run A's data preparation first")
    preflight()

    model_ = model.Awaaz(config=cfg).to(device)

    epochs = int(cfg.get("epochs", 1))
    steps_per_epoch = len(train_clips)
    total_steps = epochs * steps_per_epoch

    optimizer = build_optimizer(model_, cfg)
    scheduler = build_scheduler(optimizer, cfg, total_steps)

    start_epoch, global_step, best_val = 0, 0, float("inf")
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"--resume given but {last_path} does not exist")
        state = load_checkpoint(last_path, map_location=device)
        model_.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        global_step = state["step"]
        best_val = state.get("best_val", best_val)
        print(f"resumed {last_path} at epoch {start_epoch}, step {global_step}")

    print(f"device={device} clips={len(train_clips)} steps/epoch={steps_per_epoch}")

    for epoch in range(start_epoch, epochs):
        started = time.time()
        train_loss, steps, global_step = run_epoch(
            model_,
            train_clips,
            optimizer,
            device,
            args.max_steps,
            global_step,
            float(cfg.get("grad_clip", 1.0)),
        )
        val_loss = evaluate(model_, val_clips, device) if val_clips else float("nan")
        for _ in range(steps):
            scheduler.step()

        record = {
            "epoch": epoch,
            "step": global_step,
            "train_l1": round(train_loss, 6),
            "val_l1": None if math.isnan(val_loss) else round(val_loss, 6),
            "lr": round(scheduler.get_last_lr()[0], 8),
            "seconds": round(time.time() - started, 1),
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record))

        state = {
            "model": model_.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "step": global_step,
            "best_val": best_val,
            "config": cfg,
            "run": args.run_name,
        }
        save_checkpoint(last_path, state)
        if val_loss < best_val:
            best_val = val_loss
            state["best_val"] = best_val
            save_checkpoint(best_path, state)
        if args.max_steps and global_step >= args.max_steps:
            print(f"stopped at --max-steps {args.max_steps}")
            break


if __name__ == "__main__":
    main()
