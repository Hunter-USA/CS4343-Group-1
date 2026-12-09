"""
RQ3 training entry point: trains for a fixed number of optimizer steps instead of a fixed number of
epochs, so runs at different segment lengths get the same update budget.

Why this exists (and why it is not train.py): RQ3 varies the segment length, which changes how many
segments a track yields -- 30 at 1 s, 10 at 3 s, 1 at 30 s. With epoch-based training a 1 s run takes
30x more optimizer steps per epoch than a 30 s run, so a "length" comparison silently becomes a
"training budget" comparison. Here every run is trained for --total-steps steps and validated every
--eval-every steps, so the only thing that changes between runs is how many spectrogram frames each
sample contains. The extra cost of long segments is recorded rather than hidden: config.json keeps
n_frames, segments_per_track, total_frames and audio_seconds.

    python rq3_train.py --run-name rq3_L1s_s1 --segment-seconds 1 --total-steps 40000
    python rq3.py train            # the whole RQ3 grid; this script is what it calls

Artifacts match train.py (config.json, history.csv, best.pt, summary.json) so evaluate.py, plot_curves.py
and rq3.py keep working. history.csv adds a `step` column and `epoch` is the evaluation index (1, 2, ...),
because "epoch" no longer has a fixed meaning once the budget is counted in steps.
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from fma_dataset import HOP_LENGTH, SR, make_dataloader
from train import build_model, compute_metrics, load_model_class, pick_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # data args
    p.add_argument("--features-dir", type=Path, default=Path("features/fma_small"))
    p.add_argument("--segment-seconds", type=float, default=3.0, help="input length in seconds (the RQ3 variable)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)

    # model args
    p.add_argument("--model", type=str, default="models/model_regularized_time_pool.py:GenreCNN",
                   help="path/to/file.py[:ClassName]")
    p.add_argument("--model-kwargs", type=json.loads, default={},
                   help='extra constructor kwargs as JSON, e.g. \'{"spatial_dropout": 0.1}\'')
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--no-batchnorm", action="store_true")

    # RQ3 budget args
    p.add_argument("--total-steps", type=int, default=40000,
                   help="optimizer steps to train for; held constant across segment lengths")
    p.add_argument("--eval-every", type=int, default=2000,
                   help="validate, log, step the scheduler and check early stopping every N steps")

    # optimization args
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-patience", type=int, default=5,
                   help="evaluations without val-loss improvement before halving the lr")
    p.add_argument("--early-stop-patience", type=int, default=8,
                   help="evaluations without val macro-F1 improvement before stopping")

    # logging args
    p.add_argument("--run-name", type=str, default=None, help="defaults to a timestamp")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=None, help="physical GPU index (sets CUDA_VISIBLE_DEVICES)")
    return p.parse_args()


def endless(loader):
    """Yield batches forever, reshuffling on every pass (the loader was built with shuffle=True)."""
    while True:
        for batch in loader:
            yield batch


def dataset_stats(dataset) -> dict[str, int]:
    """Frames per track, segments per track and segment count for one split."""
    n_frames = int(np.load(dataset.paths[0], mmap_mode="r").shape[1])
    return {"n_tracks": len(dataset.paths), "n_frames": n_frames,
            "segments_per_track": len(dataset) // len(dataset.paths), "n_segments": len(dataset)}


def _to_metrics(total_loss: float, probs: list, labels: list, tracks: list, n: int) -> dict[str, float]:
    return compute_metrics(total_loss / max(n, 1), torch.cat(probs).numpy(),
                           torch.cat(labels).numpy(), torch.cat(tracks).numpy())


def train_steps(model, batches, criterion, device, optimizer, n_steps: int) -> dict[str, float]:
    """Run n_steps optimizer steps, pulling batches from the endless iterator."""
    model.train(True)
    total_loss, n = 0.0, 0
    probs, labels, tracks = [], [], []
    for _ in range(n_steps):
        x, y, tid = next(batches)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        n += len(y)
        probs.append(torch.softmax(logits.detach(), dim=1).cpu())
        labels.append(y.cpu())
        tracks.append(tid)
    return _to_metrics(total_loss, probs, labels, tracks, n)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> dict[str, float]:
    """Full pass over a split in eval mode."""
    model.eval()
    total_loss, n = 0.0, 0
    probs, labels, tracks = [], [], []
    for x, y, tid in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        n += len(y)
        probs.append(torch.softmax(logits, dim=1).cpu())
        labels.append(y.cpu())
        tracks.append(tid)
    return _to_metrics(total_loss, probs, labels, tracks, n)


def main() -> None:
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)   # before the first CUDA call
    set_seed(args.seed)
    device = pick_device()

    run_name = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # length in frames; floor(SR * seconds / hop), the same convention as train.py and logmel_conversion.py
    segment_frames = int(SR * args.segment_seconds) // HOP_LENGTH
    if segment_frames < 8:
        raise SystemExit(f"segment length {args.segment_seconds}s is too short ({segment_frames} frames)")

    train_loader, val_loader, _, genres = make_dataloader(
        args.features_dir, batch_size=args.batch_size, num_workers=args.num_workers,
        seed=args.seed, segment_frames=segment_frames,
    )
    tr, va = dataset_stats(train_loader.dataset), dataset_stats(val_loader.dataset)

    model_cls, _ = load_model_class(args.model)
    model, model_kwargs = build_model(model_cls, len(genres), args)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    eval_every = max(1, min(args.eval_every, args.total_steps))
    n_evals = max(1, args.total_steps // eval_every)
    train_frames = args.total_steps * args.batch_size * segment_frames

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(run_name=run_name, segment_frames=segment_frames, device=str(device),
                  genres=genres, model_class=model_cls.__name__, model_kwargs_resolved=model_kwargs,
                  n_frames=tr["n_frames"], segments_per_track=tr["segments_per_track"],
                  n_train_segments=tr["n_segments"], n_val_segments=va["n_segments"],
                  steps_per_pass=len(train_loader), n_evals=n_evals,
                  audio_seconds=args.total_steps * args.batch_size * args.segment_seconds,
                  total_frames=train_frames, n_params=n_params)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                                           patience=args.lr_patience)

    print(f"Run {run_name} on {device} | {model_cls.__name__}({model_kwargs}) | {n_params:,} params | "
          f"{segment_frames} frames/segment ({args.segment_seconds:g}s) | {tr['segments_per_track']} segments/track")
    print(f"Budget {args.total_steps:,} steps, eval every {eval_every:,} ({n_evals} evaluations) | "
          f"{len(train_loader):,} steps/pass | {train_frames/1e6:.1f}M frames, "
          f"{config['audio_seconds']/1e6:.2f}M audio-seconds")

    monitor_key = "track_macro_f1"   # same selection criterion as train.py
    best_f1, best_eval, evals_without_improvement, step = -1.0, 0, 0, 0
    history = []
    batches = endless(train_loader)

    for k in range(1, n_evals + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]

        train_m = train_steps(model, batches, criterion, device, optimizer, eval_every)
        step += eval_every
        val_m = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_m["loss"])

        row = {"epoch": k, "step": step, "lr": lr,
               **{f"train_{a}": b for a, b in train_m.items()},
               **{f"val_{a}": b for a, b in val_m.items()},
               "seconds": round(time.time() - start, 1)}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        improved = val_m[monitor_key] > best_f1
        if improved:
            best_f1, best_eval, evals_without_improvement = val_m[monitor_key], k, 0
            torch.save({"model_state": model.state_dict(), "config": config, "genres": genres,
                        "epoch": k, "step": step, "val_metrics": val_m}, run_dir / "best.pt")
        else:
            evals_without_improvement += 1

        print(f"[{k:02d}] step {step:>6,} lr {lr:.1e} | train loss {train_m['loss']:.3f} acc {train_m['seg_acc']:.3f} | "
              f"val loss {val_m['loss']:.3f} | "
              f"seg acc {val_m['seg_acc']:.3f} f1 macro {val_m['seg_macro_f1']:.3f} micro {val_m['seg_micro_f1']:.3f} | "
              f"track acc {val_m['track_acc']:.3f} f1 macro {val_m['track_macro_f1']:.3f} micro {val_m['track_micro_f1']:.3f} | "
              f"{row['seconds']}s{' *' if improved else ''}")

        if evals_without_improvement >= args.early_stop_patience:
            print(f"Early stopping: no {monitor_key} improvement for {args.early_stop_patience} evaluations.")
            break

    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    summary = {"run_name": run_name, "best_epoch": best_eval, "best_step": best["step"],
               "epochs_run": k, "steps_run": step, "eval_every": eval_every,
               "monitor": monitor_key, "best_val_metrics": best["val_metrics"]}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    bm = best["val_metrics"]
    print(f"Best eval {best_eval} (step {best['step']:,}, by val {monitor_key}): "
          f"seg f1 macro {bm['seg_macro_f1']:.3f} micro {bm['seg_micro_f1']:.3f} | "
          f"track f1 macro {bm['track_macro_f1']:.3f} micro {bm['track_micro_f1']:.3f}. Saved to {run_dir}")


if __name__ == "__main__":
    main()