"""
Train the genre CNN on precomputed log-mel spectrograms.

Uses the official FMA 80/10/10 training/validation/test split from tracks.csv (via the manifest
written by logmel_conversion.py). Only the training and validation splits are touched here; the test
split is reserved for the final evaluation.

Schedule (proposal, "Loss & optimization"):
    - Adam, lr 1e-3, batch size 32, weight decay
    - Learning rate halved when validation loss stops improving for --lr-patience epochs (5)
    - Early stop when validation macro-F1 stops improving for --early-stop-patience epochs (10)
    - At most --epochs epochs (50)
    - The checkpoint with the best validation macro-F1 is kept

Each run writes to runs/<run-name>/:
    config.json   all arguments for the run
    history.csv   per-epoch train/val loss, accuracy, macro-F1 and learning rate
    best.pt       best checkpoint (model weights, config, genre list)
    summary.json  best epoch and its validation metrics

Usage:
    python train.py                                       # defaults from the proposal
    python train.py --run-name no_bn --no-batchnorm       # RQ2: no batch norm
    python train.py --run-name drop0 --dropout 0          # RQ2: no dropout
    python train.py --run-name seg1s --segment-seconds 1  # RQ3: 1-second segments
    python train.py --features-dir features/fma_small_mels64 --run-name mels64   # RQ2: mel bins
"""

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from fma_dataset import HOP_LENGTH, SR, make_dataloader
from model import GenreCNN, count_parameters


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    p.add_argument("--features-dir", type=Path, default=Path("features/fma_small"))
    p.add_argument("--segment-seconds", type=float, default=3.0, help="segment length in seconds (RQ3)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    # model
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--no-batchnorm", action="store_true", help="disable batch norm in conv blocks (RQ2)")
    p.add_argument("--base-filters", type=int, default=32)
    # optimization
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-patience", type=int, default=5, help="epochs without val-loss improvement before halving lr")
    p.add_argument("--early-stop-patience", type=int, default=10, help="epochs without val macro-F1 improvement before stopping")
    p.add_argument("--monitor", choices=["track", "segment"], default="track",
                   help="which validation macro-F1 drives early stopping and checkpointing")
    # bookkeeping
    p.add_argument("--run-name", type=str, default=None, help="defaults to a timestamp")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None, help="cuda, mps or cpu (auto-detected if omitted)")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, device: torch.device) -> dict[str, float]:
    model.train()
    total_loss, preds, labels = 0.0, [], []
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return {
        "loss": total_loss / len(labels),
        "acc": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="macro"),
    }


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, criterion: nn.Module,
            device: torch.device) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Run the model over a loader.

    Returns:
        mean loss, segment softmax probabilities (N, C), segment labels (N,), segment track ids (N,)
    """
    model.eval()
    total_loss, probs, labels, tracks = 0.0, [], [], []
    for x, y, tid in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += criterion(logits, y).item() * y.size(0)
        probs.append(torch.softmax(logits, dim=1).cpu())
        labels.append(y.cpu())
        tracks.append(tid)
    labels_np = torch.cat(labels).numpy()
    return (total_loss / len(labels_np), torch.cat(probs).numpy(), labels_np, torch.cat(tracks).numpy())


def track_level(probs: np.ndarray, labels: np.ndarray, tracks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average segment probabilities per track. Returns (track_probs, track_labels)."""
    unique, inverse = np.unique(tracks, return_inverse=True)
    summed = np.zeros((len(unique), probs.shape[1]))
    np.add.at(summed, inverse, probs)
    counts = np.bincount(inverse)[:, None]
    track_labels = np.zeros(len(unique), dtype=labels.dtype)
    track_labels[inverse] = labels
    return summed / counts, track_labels


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, float]:
    loss, probs, labels, tracks = predict(model, loader, criterion, device)
    seg_pred = probs.argmax(1)
    track_probs, track_labels = track_level(probs, labels, tracks)
    track_pred = track_probs.argmax(1)
    return {
        "loss": loss,
        "seg_acc": accuracy_score(labels, seg_pred),
        "seg_f1": f1_score(labels, seg_pred, average="macro"),
        "track_acc": accuracy_score(track_labels, track_pred),
        "track_f1": f1_score(track_labels, track_pred, average="macro"),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)

    run_name = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    segment_frames = int(SR * args.segment_seconds) // HOP_LENGTH
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(run_name=run_name, segment_frames=segment_frames, device=str(device))

    train_loader, val_loader, _, genres = make_dataloader(
        args.features_dir, batch_size=args.batch_size, num_workers=args.num_workers,
        seed=args.seed, segment_frames=segment_frames,
    )
    config["genres"] = genres
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    model = GenreCNN(
        n_classes=len(genres), base_filters=args.base_filters,
        dropout=args.dropout, use_batchnorm=not args.no_batchnorm,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=args.lr_patience)

    print(f"Run {run_name} on {device} | {count_parameters(model):,} params | "
          f"{segment_frames} frames/segment | genres: {genres}")

    monitor_key = f"{args.monitor}_f1"
    best_f1, best_epoch, epochs_without_improvement = -1.0, 0, 0
    fields = ["epoch", "lr", "train_loss", "train_acc", "train_f1",
              "val_loss", "val_seg_acc", "val_seg_f1", "val_track_acc", "val_track_f1", "seconds"]

    with open(run_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            start = time.time()
            lr = optimizer.param_groups[0]["lr"]
            train_m = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_m = evaluate(model, val_loader, criterion, device)
            scheduler.step(val_m["loss"])

            row = {"epoch": epoch, "lr": lr, "seconds": round(time.time() - start, 1),
                   **{f"train_{k}": v for k, v in train_m.items()},
                   **{f"val_{k}": v for k, v in val_m.items()}}
            writer.writerow(row)
            f.flush()

            improved = val_m[monitor_key] > best_f1
            if improved:
                best_f1, best_epoch, epochs_without_improvement = val_m[monitor_key], epoch, 0
                torch.save({"model_state": model.state_dict(), "config": config, "genres": genres,
                            "epoch": epoch, "val_metrics": val_m}, run_dir / "best.pt")
            else:
                epochs_without_improvement += 1

            print(f"[{epoch:02d}] lr {lr:.1e} | train loss {train_m['loss']:.3f} acc {train_m['acc']:.3f} | "
                  f"val loss {val_m['loss']:.3f} seg acc {val_m['seg_acc']:.3f} f1 {val_m['seg_f1']:.3f} | "
                  f"track acc {val_m['track_acc']:.3f} f1 {val_m['track_f1']:.3f} | "
                  f"{row['seconds']}s{' *' if improved else ''}")

            if epochs_without_improvement >= args.early_stop_patience:
                print(f"Early stopping: no {monitor_key} improvement for {args.early_stop_patience} epochs.")
                break

    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    summary = {"run_name": run_name, "best_epoch": best_epoch, "epochs_run": epoch,
               "monitor": monitor_key, "best_val_metrics": best["val_metrics"]}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Best epoch {best_epoch}: val {monitor_key} {best_f1:.3f}. Saved to {run_dir}")


if __name__ == "__main__":
    main()
