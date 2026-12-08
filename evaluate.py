"""
Evaluate trained runs on the held-out test split

    python evaluate.py                        # baseline CNN runs vs the chosen reg_time_pool runs
    python evaluate.py --runs time_pool_s1    # any runs; grouped by their config's model file
    python evaluate.py --split validation     # should reproduce each checkpoint's val metrics
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from torch import nn

from fma_dataset import make_dataloader
from train import build_model, compute_metrics, load_model_class, pick_device, track_level

DEFAULT_RUNS = {
    "baseline": "baseline",
    "reg_control_s1": "baseline",
    "reg_control_s2": "baseline",
    "reg_time_pool_s1": "reg_time_pool",
    "reg_time_pool_s2": "reg_time_pool",
}

DEFAULT_MODEL = "models/model.py:GenreCNN"

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--runs", nargs="+", default=None, help="run names to evaluate (default: the baseline and reg_time_pool runs in DEFAULT_RUNS)")
    p.add_argument("--features-dir", type=Path, default=Path("features/fma_small"),
                   help="used only for runs whose config.json has no features_dir; otherwise each run's own is used")
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def load_run(run_dir: Path) -> tuple[nn.Module, dict, dict, Path]:
    config = json.loads((run_dir / "config.json").read_text())
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cls, model_path = load_model_class(config.get("model", DEFAULT_MODEL))

    if "model_kwargs_resolved" in config:
        model = cls(**config["model_kwargs_resolved"])
    else: 
        args = argparse.Namespace(dropout=config["dropout"], no_batchnorm=config["no_batchnorm"],
                                  model_kwargs=config.get("model_kwargs", {}))
        model, _ = build_model(cls, len(ckpt["genres"]), args)

    model.load_state_dict(ckpt["model_state"])
    return model, config, ckpt, model_path


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, probs, labels, tracks = 0.0, [], [], []
    for x, y, tid in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        probs.append(torch.softmax(logits, dim=1).cpu())
        labels.append(y.cpu())
        tracks.append(tid)
    labels = torch.cat(labels).numpy()
    return total_loss / len(labels), torch.cat(probs).numpy(), labels, torch.cat(tracks).numpy()


def run_features_dir(config: dict, default: Path) -> Path:
    """The features directory a run was trained on (Windows-saved paths normalized), else default."""
    features_dir = config.get("features_dir")
    return Path(features_dir.replace("\\", "/")) if features_dir else Path(default)


def evaluate_run(name: str, run_dir: Path, split: str, device: torch.device, loaders: dict,
                 default_features_dir: Path, batch_size: int = 64, num_workers: int = 4,
                 group: str | None = None) -> tuple[dict, list[dict]]:
    """Score one run's best checkpoint on split and write run_dir/{split}_metrics.json.

    loaders caches (loader, genres) by (features_dir, segment_frames) across calls. Returns the run's
    results-table row and its per-genre F1 rows.
    """
    model, config, ckpt, model_path = load_run(run_dir)
    group = group or model_path.stem

    # each run is scored on the features it was trained on (RQ2 runs differ in n_mels / hop length)
    features_dir = run_features_dir(config, default_features_dir)
    frames = config["segment_frames"]
    key = (str(features_dir), frames)
    if key not in loaders:
        _, val_loader, test_loader, genres = make_dataloader(features_dir, batch_size=batch_size, num_workers=num_workers, segment_frames=frames)
        loaders[key] = (test_loader if split == "test" else val_loader, genres)
    loader, genres = loaders[key]
    if ckpt["genres"] != genres:
        raise ValueError(f"{name}: checkpoint genres {ckpt['genres']} differ from the dataset's {genres}")

    loss, probs, labels, tracks = predict(model.to(device), loader, device)
    metrics = {k: float(v) for k, v in compute_metrics(loss, probs, labels, tracks).items()}

    track_probs, track_labels = track_level(probs, labels, tracks)
    report = classification_report(track_labels, track_probs.argmax(1), labels=list(range(len(genres))),target_names=genres, output_dict=True, zero_division=0)
    per_genre = {g: {k: int(v) if k == "support" else float(v) for k, v in report[g].items()} for g in genres}

    val_m = ckpt["val_metrics"]
    result = {"run_name": name, "group": group, "model": config.get("model", DEFAULT_MODEL),
              "seed": config["seed"], "best_epoch": ckpt["epoch"], "split": split,
              "features_dir": str(features_dir), "metrics": metrics, "per_genre": per_genre}
    (run_dir / f"{split}_metrics.json").write_text(json.dumps(result, indent=2))

    row = {"group": group, "run": name, "seed": config["seed"], "best_epoch": ckpt["epoch"], "val_track_macro_f1": val_m.get("track_macro_f1", val_m.get("track_f1")),
           **{f"{split}_{k}": v for k, v in metrics.items()}}
    genre_rows = [{"group": group, "genre": g, "f1": per_genre[g]["f1-score"]} for g in genres]
    return row, genre_rows


def main() -> None:
    args = parse_args()
    device = pick_device()
    split = args.split
    runs = dict.fromkeys(args.runs) if args.runs else DEFAULT_RUNS

    loaders = {}
    rows, genre_rows = [], []
    for name, group in runs.items():
        row, g_rows = evaluate_run(name, args.runs_dir / name, split, device, loaders, args.features_dir,
                                   args.batch_size, args.num_workers, group)
        rows.append(row)
        genre_rows += g_rows

    df = pd.DataFrame(rows)
    df.to_csv(args.runs_dir / f"{split}_results.csv", index=False)
    groups = list(df["group"].unique())
    genres_f1 = (pd.DataFrame(genre_rows)
                 .pivot_table(index="genre", columns="group", values="f1", aggfunc="mean")
                 .reindex(index=list(dict.fromkeys(r["genre"] for r in genre_rows)), columns=groups))
    genres_f1.to_csv(args.runs_dir / f"{split}_per_genre_f1.csv")


if __name__ == "__main__":
    main()
