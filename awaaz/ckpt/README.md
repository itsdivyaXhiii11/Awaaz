# Checkpoints (Owner: B)

Weights are not stored in git. Trained checkpoints go on Hugging Face and are linked
from this file.

## Layout

`src/train.py` writes one directory per run under `ckpt/<run-name>/`:

```
ckpt/<run-name>/
  last.pt      model, probes, optimizer, scheduler, epoch, step, best_val, config, run
  best.pt      same contents, saved when validation mel L1 improves
  log.jsonl    one JSON line per epoch: epoch, step, lr, seconds,
               train/val l1, ctc, cons, adv, cov
```

`model` holds the `Awaaz` state dict (heads and decoder; the frozen WavLM encoder is
rebuilt from `encoder` in the config). `probes` holds the adversarial probes
(`losses.AdversarialProbes`), needed to resume training but not for inference.

## Runs

Run names used in the results table (`docs/readme_parts/A_data_results.md`):

| Run | Config | Status |
|---|---|---|
| `baseline` | `configs/train_baseline.yaml` (`ctc_weight: 0.5`, `consistency_weight: 0`, `adv_weight: 0`, `cross_cov_weight: 0`) | training pending |
| `v1` | `configs/train_v1.yaml` (+ `consistency_weight: 0.5`, four heads + pair consistency) | trained on Colab T4; upload/link pending |
| `final` | `configs/train_final.yaml` (+ `adv_weight: 0.05`, `cross_cov_weight: 0.05`, `ramp_steps: 2000`) | trained on Colab T4; upload/link pending |

Train or resume with:

```bash
cd awaaz
python -m src.train --config configs/train.yaml --run-name v1
python -m src.train --config configs/train.yaml --run-name v1 --resume
```

`--resume` needs `ckpt/<run-name>/last.pt` and continues from the next epoch with the
optimizer and scheduler state restored.

`model` holds only the heads and decoder (a few MB); WavLM is rebuilt from the config.

To use a trained checkpoint for the app or evaluation, either copy it to the path
C's `configs/app.yaml` expects or point the environment variable at it:

```bash
cp ckpt/final/best.pt ckpt/latest.pt
# or
export AWAZ_CHECKPOINT=ckpt/final/best.pt
```

`src.model.encode` / `decode` then load the trained heads automatically.

## Download link

Not uploaded yet. No trained weights exist in the repository; the Hugging Face link
will be added here once the first real run finishes.
