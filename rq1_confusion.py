"""
RQ1: which genres does the final model confuse most often?
Builds a track level confusion matrix on the test set and saves it to runs/rq1/.

    python rq1_confusion.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from evaluate import load_run, predict
from fma_dataset import make_dataloader
from train import pick_device, track_level

# one hue, light to dark (light = rare, dark = common)
BLUES = ["#f5f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["reg_time_pool_s1", "reg_time_pool_s2"])
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--features-dir", type=Path, default=Path("features/fma_small"))
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--out-dir", type=Path, default=Path("runs/rq1"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


def plot(percent: pd.DataFrame, title: str, out: Path) -> None:
    genres = list(percent.index)
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    im = ax.imshow(percent.values, cmap=cmap, vmin=0, vmax=100)

    for i in range(len(genres)):
        for j in range(len(genres)):
            v = percent.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if v >= 50 else "#1f1f1f")

    ax.set_xticks(range(len(genres)), genres, rotation=45, ha="right")
    ax.set_yticks(range(len(genres)), genres)
    ax.set_xlabel("Predicted genre")
    ax.set_ylabel("True genre")
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% of true genre's tracks")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = pick_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loaders, genres, total = {}, None, None
    for name in args.runs:
        model, config, ckpt, _ = load_run(args.runs_dir / name)
        frames = config["segment_frames"]
        if frames not in loaders:
            _, val_loader, test_loader, genres = make_dataloader(
                args.features_dir, batch_size=args.batch_size, num_workers=args.num_workers, segment_frames=frames)
            loaders[frames] = test_loader if args.split == "test" else val_loader

        _, probs, labels, tracks = predict(model.to(device), loaders[frames], device)
        track_probs, track_labels = track_level(probs, labels, tracks)
        cm = confusion_matrix(track_labels, track_probs.argmax(1), labels=list(range(len(genres))))
        acc = np.trace(cm) / cm.sum()
        print(f"{name}: track accuracy {acc:.3f} on {cm.sum()} {args.split} tracks")
        total = cm if total is None else total + cm

    counts = pd.DataFrame(total, index=genres, columns=genres)
    percent = counts.div(counts.sum(axis=1), axis=0) * 100
    counts.to_csv(args.out_dir / "confusion_counts.csv")
    percent.round(1).to_csv(args.out_dir / "confusion_percent.csv")

    # one direction at a time: "true X predicted as Y"
    cells = [{"true": t, "predicted": p, "tracks": int(counts.loc[t, p]), "percent_of_true": round(percent.loc[t, p], 1)}
             for t in genres for p in genres if t != p]
    top = pd.DataFrame(cells).sort_values("tracks", ascending=False)
    top.to_csv(args.out_dir / "top_confusions.csv", index=False)

    # both directions together: how often X and Y get mixed up at all
    pairs = pd.DataFrame([
        {"pair": f"{a} / {b}", "tracks": int(counts.loc[a, b] + counts.loc[b, a]),
         "detail": f"{a} as {b}: {counts.loc[a, b]}, {b} as {a}: {counts.loc[b, a]}"}
        for i, a in enumerate(genres) for b in genres[i + 1:]
    ]).sort_values("tracks", ascending=False)
    pairs.to_csv(args.out_dir / "confused_pairs.csv", index=False)

    n_seeds = len(args.runs)
    title = f"Track level confusion on {args.split} set ({', '.join(args.runs)})" if n_seeds <= 2 else f"Track level confusion ({n_seeds} runs)"
    plot(percent, title, args.out_dir / "confusion_matrix.png")

    print("\nRecall per genre (% of its tracks predicted correctly):")
    print(pd.Series(np.diag(percent.values), index=genres).round(1).sort_values().to_string())
    print("\nTop 8 single direction confusions:")
    print(top.head(8).to_string(index=False))
    print("\nTop 6 confused pairs (both directions):")
    print(pairs.head(6).to_string(index=False))
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
