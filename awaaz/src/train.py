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
FACTORS = model.FACTORS
META_KEYS = {"content": "sentence_id", "speaker": "speaker", "style": "style", "room": "room_id"}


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


def collect_pairs(split, kinds, max_pairs=None):
    """(wav_a, wav_b, labels) for every single-factor pair A can give us in one split."""
    pairs = []
    for kind in kinds:
        pairs.extend(get_pairs(split, kind, max_pairs=max_pairs))
    return pairs


def to_mel(wav):
    """Reference mel from C's audio module as a float tensor.

    Clips from A arrive as numpy arrays; C's `audio.mel()` takes a float tensor.
    """
    wav = torch.as_tensor(wav, dtype=torch.float32)
    return torch.as_tensor(audio.mel(wav), dtype=torch.float32)


def preflight():
    """Fail fast, before downloading WavLM weights, when another owner's code is a stub."""
    try:
        audio.mel(torch.zeros(SAMPLE_RATE, dtype=torch.float32))
    except NotImplementedError:
        raise SystemExit("src.audio.mel is not implemented yet (owner C); cannot train") from None


def ctc_loss_for(model_, logits, text, device):
    """CTC loss for one clip, or None when the transcript has no usable characters."""
    ids = model.text_to_ids(text).to(device)
    if ids.numel() == 0:
        return None
    return losses.ctc_loss(logits, ids, logits.shape[0], ids.shape[0])


class _Stats:
    """Running mean of the loss components, for epoch logs."""

    def __init__(self):
        self.totals, self.counts = {}, {}

    def add(self, name, value):
        self.totals[name] = self.totals.get(name, 0.0) + value
        self.counts[name] = self.counts.get(name, 0) + 1

    def means(self):
        return {name: self.totals[name] / self.counts[name] for name in self.totals}


def build_vocabs(pairs):
    """Class index per factor from A's pair metadata, for the adversarial probes."""
    values = {factor: set() for factor in FACTORS}
    for _wav_a, _wav_b, labels in pairs:
        for side in ("a", "b"):
            meta = labels.get(side, {})
            for factor, key in META_KEYS.items():
                if key in meta:
                    values[factor].add(str(meta[key]))
    return {f: {v: i for i, v in enumerate(sorted(vals))} for f, vals in values.items()}


def clip_targets(meta, vocabs):
    """Factor -> class index for one clip, skipping factors without a label or vocabulary."""
    out = {}
    for factor, key in META_KEYS.items():
        if factor in vocabs and key in meta and str(meta[key]) in vocabs[factor]:
            out[factor] = vocabs[factor][str(meta[key])]
    return out


def clip_code_row(code):
    """One clip's codes as 1-D float vectors for the batch-level penalties."""
    row = {f: code[f].float().reshape(-1) for f in ("speaker", "style", "room")}
    row["content"] = code["content_logits"].float().mean(dim=0)
    return row


def pair_terms(model_, pair, device, ctc_weight, consistency_weight, stats):
    """Per-pair losses (mel L1, CTC, consistency) as a list of scalar tensors."""
    wav_a, wav_b, labels = pair
    terms, codes = [], {}
    for side, wav in (("a", wav_a), ("b", wav_b)):
        x = torch.as_tensor(wav, dtype=torch.float32, device=device)
        target = to_mel(wav).to(device)
        code = model_.encode(x, return_logits=True)
        codes[side] = code

        l1 = losses.mel_l1_loss(model_.decode(code), target)
        terms.append(l1)
        stats.add("l1", float(l1.detach()))

        if ctc_weight:
            meta = labels.get(side, {})
            ctc = ctc_loss_for(model_, code["content_logits"], meta.get("text", ""), device)
            if ctc is not None:
                terms.append(ctc_weight * ctc)
                stats.add("ctc", float(ctc.detach()))

    if consistency_weight:
        cons = losses.pair_consistency_loss(codes["a"], codes["b"], labels.get("same", []))
        terms.append(consistency_weight * cons)
        stats.add("cons", float(cons.detach()))
    return terms, codes


def run_epoch(
    model_,
    probes,
    pairs,
    optimizer,
    device,
    *,
    step=0,
    max_steps=0,
    grad_clip=1.0,
    ctc_weight=0.0,
    consistency_weight=0.0,
    adv_weight=0.0,
    cov_weight=0.0,
    ramp_steps=0,
    batch_size=1,
    vocabs=None,
    scheduler=None,
):
    """One epoch over pairs. `batch_size` pairs are averaged into one optimizer step;
    adversarial probes and the cross-covariance penalty read the whole batch.
    The scheduler, when given, advances once per optimizer step. Returns
    ``(mean stats, optimizer steps this epoch, new global step)``."""
    model_.train()
    probes.train()
    stats = _Stats()
    pairs_per_step = max(1, int(batch_size))
    pairs = random.sample(pairs, len(pairs))
    epoch_steps = 0
    for start in range(0, len(pairs), pairs_per_step):
        chunk = pairs[start : start + pairs_per_step]
        terms, rows = [], {factor: [] for factor in FACTORS}
        targets = {factor: [] for factor in FACTORS}
        for pair in chunk:
            pair_loss_terms, codes = pair_terms(
                model_, pair, device, ctc_weight, consistency_weight, stats
            )
            terms.extend(pair_loss_terms)
            for side in ("a", "b"):
                row = clip_code_row(codes[side])
                for factor in FACTORS:
                    rows[factor].append(row[factor])
                for factor, idx in clip_targets(pair[2].get(side, {}), vocabs or {}).items():
                    targets[factor].append(idx)

        n_clips = len(chunk) * 2
        batch_codes = {f: torch.stack(rows[f]).to(device) for f in FACTORS if rows[f]}
        if probes is not None and batch_codes and n_clips > 1:
            complete = {
                f: torch.tensor(targets[f], dtype=torch.long, device=device)
                for f in FACTORS
                if len(targets[f]) == n_clips
            }
            if complete:
                adv = probes(batch_codes, complete)
                weight = losses.ramp_weight(step, adv_weight, ramp_steps)
                if weight:
                    terms.append(weight * adv)
                    stats.add("adv", float(adv.detach()))
        if cov_weight and len(batch_codes) > 1 and n_clips > 1:
            cov = losses.cross_covariance_loss(batch_codes)
            weight = losses.ramp_weight(step, cov_weight, ramp_steps)
            if weight:
                terms.append(weight * cov)
                stats.add("cov", float(cov.detach()))

        optimizer.zero_grad(set_to_none=True)
        torch.stack(terms).sum().backward()
        params = [
            p
            for m in (model_, probes)
            if m is not None
            for p in m.parameters()
            if p.requires_grad
        ]
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        step += 1
        epoch_steps += 1
        if max_steps and step >= max_steps:
            break
    return stats.means(), epoch_steps, step


@torch.no_grad()
def evaluate(model_, pairs, device, ctc_weight=0.0, consistency_weight=0.0):
    model_.eval()
    stats = _Stats()
    for pair in pairs:
        pair_terms(model_, pair, device, ctc_weight, consistency_weight, stats)
    return stats.means()


def build_optimizer(modules, cfg):
    params = [
        p for m in modules if m is not None for p in m.parameters() if p.requires_grad
    ]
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

    pair_caps = cfg.get("max_pairs_per_kind") or {}
    try:
        train_pairs = collect_pairs("train", KINDS, max_pairs=pair_caps.get("train"))
        val_pairs = collect_pairs("val", KINDS, max_pairs=pair_caps.get("val"))
    except NotImplementedError:
        raise SystemExit("src.data.get_pairs is not implemented yet (owner A)") from None
    except FileNotFoundError as exc:
        raise SystemExit(f"A's prepared data is missing: {exc}") from None
    if not train_pairs:
        raise SystemExit("no training pairs; run A's data preparation first")
    preflight()

    model_ = model.Awaaz(config=cfg).to(device)

    vocabs = build_vocabs(train_pairs)
    code_dims = {
        "content": model_.content_head.out_features,
        "speaker": model.SPEAKER_DIM,
        "style": model.STYLE_DIM,
        "room": model.ROOM_DIM,
    }
    factor_classes = {f: len(v) for f, v in vocabs.items() if len(v) > 1}
    probes = losses.AdversarialProbes(code_dims, factor_classes).to(device)

    epochs = int(cfg.get("epochs", 1))
    batch_pairs = max(1, int(cfg.get("batch_size", 1)))
    steps_per_epoch = math.ceil(len(train_pairs) / batch_pairs)
    total_steps = epochs * steps_per_epoch

    optimizer = build_optimizer([model_, probes], cfg)
    scheduler = build_scheduler(optimizer, cfg, total_steps)

    start_epoch, global_step, best_val = 0, 0, float("inf")
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"--resume given but {last_path} does not exist")
        state = load_checkpoint(last_path, map_location=device)
        model_.load_state_dict(state["model"], strict=False)
        if "probes" in state:
            probes.load_state_dict(state["probes"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        global_step = state["step"]
        best_val = state.get("best_val", best_val)
        print(f"resumed {last_path} at epoch {start_epoch}, step {global_step}")

    print(
        f"device={device} pairs={len(train_pairs)} batch_pairs={batch_pairs} "
        f"steps/epoch={steps_per_epoch} probes={len(probes.probes)}"
    )

    for epoch in range(start_epoch, epochs):
        started = time.time()
        ctc_weight = float(cfg.get("ctc_weight", 0.0))
        consistency_weight = float(cfg.get("consistency_weight", 0.0))
        adv_weight = float(cfg.get("adv_weight", 0.0))
        cov_weight = float(cfg.get("cross_cov_weight", 0.0))
        ramp_steps = int(cfg.get("ramp_steps", 0))
        train_mean, epoch_steps, global_step = run_epoch(
            model_,
            probes,
            train_pairs,
            optimizer,
            device,
            step=global_step,
            max_steps=args.max_steps,
            grad_clip=float(cfg.get("grad_clip", 1.0)),
            ctc_weight=ctc_weight,
            consistency_weight=consistency_weight,
            adv_weight=adv_weight,
            cov_weight=cov_weight,
            ramp_steps=ramp_steps,
            batch_size=batch_pairs,
            vocabs=vocabs,
            scheduler=scheduler,
        )
        val_mean = (
            evaluate(model_, val_pairs, device, ctc_weight, consistency_weight)
            if val_pairs
            else {}
        )
        record = {
            "epoch": epoch,
            "step": global_step,
            "lr": round(scheduler.get_last_lr()[0], 8),
            "seconds": round(time.time() - started, 1),
        }
        for name in ("l1", "ctc", "cons", "adv", "cov"):
            record[f"train_{name}"] = (
                round(train_mean[name], 6) if name in train_mean else None
            )
            record[f"val_{name}"] = round(val_mean[name], 6) if name in val_mean else None
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record))

        state = {
            "model": model.trainable_state(model_),
            "probes": probes.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "step": global_step,
            "best_val": best_val,
            "config": cfg,
            "run": args.run_name,
        }
        save_checkpoint(last_path, state)
        val_l1 = val_mean.get("l1")
        if val_l1 is not None and val_l1 < best_val:
            best_val = val_l1
            state["best_val"] = best_val
            save_checkpoint(best_path, state)
        if args.max_steps and global_step >= args.max_steps:
            print(f"stopped at --max-steps {args.max_steps}")
            break


if __name__ == "__main__":
    main()
