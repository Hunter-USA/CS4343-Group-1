"""
Train the genre CNN with the proposal's schedule (Adam, lr halving on plateau, early stopping on
validation macro-F1). Outputs config.json, history.csv, best.pt and summary.json to runs/<run-name>/.

    python train.py --run-name baseline
    python train.py --run-name seg1s --segment-seconds 1   # one change per experiment run
    python train.py --run-name wide --model models/wide_cnn.py:WideCNN --model-kwargs '{"base_filters": 64}'

--model takes any Python file defining an nn.Module whose constructor accepts n_classes and whose
forward maps (batch, 1, n_mels, time) to (batch, n_classes) logits. --dropout / --no-batchnorm are
passed only if the constructor accepts dropout / use_batchnorm.
"""

import argparse
import importlib.util
import inspect
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from fma_dataset import load_feature_config, make_dataloader


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # data args
    p.add_argument("--features-dir", type=Path, default=Path("features/fma_small"))
    p.add_argument("--segment-seconds", type=float, default=3.0, help="segment length in seconds (RQ3)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)

    # model args
    p.add_argument("--model", type=str, default="models/model.py:GenreCNN",
                   help="path/to/file.py[:ClassName]; class may be omitted if the file defines only one nn.Module")
    p.add_argument("--model-kwargs", type=json.loads, default={},
                   help='extra constructor kwargs as JSON, e.g. \'{"n_blocks": 5}\'')
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--no-batchnorm", action="store_true", help="disable batch norm in conv blocks (RQ2)")

    # optimization args
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-patience", type=int, default=5, help="epochs without val-loss improvement before halving lr")
    p.add_argument("--early-stop-patience", type=int, default=10, help="epochs without val macro-F1 improvement before stopping")

    # logging args
    p.add_argument("--run-name", type=str, default=None, help="defaults to a timestamp")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

# seed
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# device
def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# parameter counting
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# finds the model in the specified file
def load_model_class(spec: str) -> tuple[type[nn.Module], Path]:
    path_str, sep, class_name = spec.rpartition(":")
    if not sep or not class_name.isidentifier():
        path_str, class_name = spec, ""
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)

    if class_name:
        cls = getattr(module, class_name, None)
        if not (inspect.isclass(cls) and issubclass(cls, nn.Module)):
            raise ValueError(f"{class_name} is not an nn.Module class in {path}")
        return cls, path

    # no class given: use the single nn.Module defined in this file
    candidates = [c for _, c in inspect.getmembers(module, inspect.isclass)
                  if issubclass(c, nn.Module) and c.__module__ == module.__name__]
    if len(candidates) != 1:
        names = ", ".join(c.__name__ for c in candidates) or "none"
        raise ValueError(f"{path} defines {len(candidates)} nn.Module classes ({names}); "
                         f"pick one with {path}:ClassName")
    return candidates[0], path

# build a model instance from its class and arguments
def build_model(cls: type[nn.Module], n_classes: int, args: argparse.Namespace) -> tuple[nn.Module, dict]:
    params = inspect.signature(cls.__init__).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    optional = {"dropout": args.dropout, "use_batchnorm": not args.no_batchnorm}
    kwargs = {"n_classes": n_classes,
              **{k: v for k, v in optional.items() if accepts_any or k in params},
              **args.model_kwargs}
    return cls(**kwargs), kwargs


# full loop: train or eval over one pass of the loader
def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None
) -> dict[str, float]:
    # train if optimizer is provided. otherwise run eval
    training = optimizer is not None
    model.train(training)

    total_loss, probs, labels, tracks = 0.0, [], [], []
    with torch.set_grad_enabled(training):

        # input, label, track id
        for x, y, tid in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            # if in training mode, update weights
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(y)
            probs.append(torch.softmax(logits, dim=1).detach().cpu())
            labels.append(y.cpu())
            tracks.append(tid)

    # combine batches and score segments + tracks
    probs, labels, tracks = torch.cat(probs).numpy(), torch.cat(labels).numpy(), torch.cat(tracks).numpy()
    return compute_metrics(total_loss / len(labels), probs, labels, tracks)


def compute_metrics(loss: float, probs: np.ndarray, labels: np.ndarray, tracks: np.ndarray) -> dict[str, float]:
    """Segment- and track-level metrics from per-segment softmax probabilities (also used by evaluate.py)."""
    track_probs, track_labels = track_level(probs, labels, tracks)
    seg_pred, track_pred = probs.argmax(1), track_probs.argmax(1)

    # macro-F1 averages per-genre F1 equally; micro-F1 pools all predictions
    # (for single-label multiclass, micro-F1 equals accuracy)
    return {
        "loss": loss,
        "seg_acc": accuracy_score(labels, seg_pred),
        "seg_macro_f1": f1_score(labels, seg_pred, average="macro"),
        "seg_micro_f1": f1_score(labels, seg_pred, average="micro"),
        "track_acc": accuracy_score(track_labels, track_pred),
        "track_macro_f1": f1_score(track_labels, track_pred, average="macro"),
        "track_micro_f1": f1_score(track_labels, track_pred, average="micro"),
    }


def track_level(probs: np.ndarray, labels: np.ndarray, tracks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average segment probabilities per track. Returns (track_probs, track_labels)."""

    track_probs = pd.DataFrame(probs).groupby(tracks).mean().to_numpy()
    track_labels = pd.Series(labels).groupby(tracks).first().to_numpy()

    return track_probs, track_labels


def main() -> None:

    # args, seed, device
    args = parse_args()
    set_seed(args.seed)
    device = pick_device()

    # metadata for output
    run_name = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # prep data - segment length in frames follows the hop length the features were extracted with (RQ2)
    feature_config = load_feature_config(args.features_dir)
    segment_frames = int(feature_config["sr"] * args.segment_seconds) // feature_config["hop_length"]
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(run_name=run_name, segment_frames=segment_frames, feature_config=feature_config, device=str(device))

    # build train/val dataloaders
    train_loader, val_loader, _, genres = make_dataloader(
        args.features_dir, batch_size=args.batch_size, num_workers=args.num_workers,
        seed=args.seed, segment_frames=segment_frames,
    )

    # build the model from --model
    model_cls, model_file = load_model_class(args.model)
    model, model_kwargs = build_model(model_cls, len(genres), args)
    model = model.to(device)

    # save run config
    config.update(genres=genres, model_class=model_cls.__name__, model_kwargs_resolved=model_kwargs)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    # optimizer and scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=args.lr_patience)

    # log run metadata
    print(f"Run {run_name} on {device} | {model_cls.__name__}({model_kwargs}) | {count_parameters(model):,} params | "
          f"{feature_config['n_mels']} mels, hop {feature_config['hop_length']}, {segment_frames} frames/segment | "
          f"genres: {genres}")

    # prep early stopping and best model tracking
    monitor_key = "track_macro_f1"  # validation track-level macro-F1 drives early stopping and checkpointing
    best_f1, best_epoch, epochs_without_improvement = -1.0, 0, 0
    history = []

    # training loop for each epoch
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]

        # this puts run_epoch in training mode since an optimizer is provided
        train_m = run_epoch(model, train_loader, criterion, device, optimizer)

        # run_epoch in eval mode since no optimizer
        val_m = run_epoch(model, val_loader, criterion, device)

        # adjust lr
        scheduler.step(val_m["loss"])

        # record epoch's metrics
        row = {"epoch": epoch, "lr": lr,
               **{f"train_{k}": v for k, v in train_m.items()},
               **{f"val_{k}": v for k, v in val_m.items()},
               "seconds": round(time.time() - start, 1)}
        history.append(row)
        # rewritten every epoch so the file is current even if the run is interrupted
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        # boolean improved based on the monitor_key
        improved = val_m[monitor_key] > best_f1

        # if we have improved then update best metrics and save the model
        if improved:
            best_f1, best_epoch, epochs_without_improvement = val_m[monitor_key], epoch, 0
            torch.save({"model_state": model.state_dict(), "config": config, "genres": genres,
                        "epoch": epoch, "val_metrics": val_m}, run_dir / "best.pt")
        else:
            epochs_without_improvement += 1

        # logging
        print(f"[{epoch:02d}] lr {lr:.1e} | train loss {train_m['loss']:.3f} acc {train_m['seg_acc']:.3f} | "
              f"val loss {val_m['loss']:.3f} | "
              f"seg acc {val_m['seg_acc']:.3f} f1 macro {val_m['seg_macro_f1']:.3f} micro {val_m['seg_micro_f1']:.3f} | "
              f"track acc {val_m['track_acc']:.3f} f1 macro {val_m['track_macro_f1']:.3f} micro {val_m['track_micro_f1']:.3f} | "
              f"{row['seconds']}s{' *' if improved else ''}")

        # EARLY STOPPING: break training loop if we go over patience
        if epochs_without_improvement >= args.early_stop_patience:
            print(f"Early stopping: no {monitor_key} improvement for {args.early_stop_patience} epochs.")
            break

    # load best model and print summary
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    summary = {"run_name": run_name, "best_epoch": best_epoch, "epochs_run": epoch,
               "monitor": monitor_key, "best_val_metrics": best["val_metrics"]}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    bm = best["val_metrics"]
    print(f"Best epoch {best_epoch} (by val {monitor_key}): "
          f"seg f1 macro {bm['seg_macro_f1']:.3f} micro {bm['seg_micro_f1']:.3f} | "
          f"track f1 macro {bm['track_macro_f1']:.3f} micro {bm['track_micro_f1']:.3f}. Saved to {run_dir}")


if __name__ == "__main__":
    main()
