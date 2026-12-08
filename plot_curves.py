"""
Plot learning curves from a training run's history.csv.

    python plot_curves.py runs/baseline
Saves curves.png into the run folder.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    run_dir = Path(sys.argv[1])
    h = pd.read_csv(run_dir / "history.csv")
    # older runs logged macro-F1 as "*_f1"
    h = h.rename(columns={c: c.replace("_f1", "_macro_f1") for c in h.columns
                          if c.endswith("_f1") and not c.endswith(("_macro_f1", "_micro_f1"))})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(h["epoch"], h["train_loss"], label="train")
    axes[0].plot(h["epoch"], h["val_loss"], label="val")
    axes[0].set_title("Loss")

    axes[1].plot(h["epoch"], h["train_seg_acc"], label="train (segment)")
    axes[1].plot(h["epoch"], h["val_seg_acc"], label="val (segment)")
    axes[1].plot(h["epoch"], h["val_track_acc"], label="val (track)")
    axes[1].set_title("Accuracy")

    axes[2].plot(h["epoch"], h["train_seg_macro_f1"], label="train (segment)")
    axes[2].plot(h["epoch"], h["val_seg_macro_f1"], label="val (segment)")
    axes[2].plot(h["epoch"], h["val_track_macro_f1"], label="val (track)")
    axes[2].set_title("Macro F1")

    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(run_dir.name)
    fig.tight_layout()
    out = run_dir / "curves.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
