import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_TITLES = {
    "domainnet": "DomainNet",
    "pacs": "PACS",
    "officehome": "OfficeHome",
}


def bin_summary(df: pd.DataFrame, x_col: str, y_col: str, bins: int, mode: str) -> pd.DataFrame:
    if mode == "quantile":
        edges = np.unique(np.quantile(df[x_col].to_numpy(), np.linspace(0.0, 1.0, bins + 1)))
    elif mode == "equal_width":
        x_min = float(df[x_col].min())
        x_max = float(df[x_col].max())
        edges = np.linspace(x_min, x_max, bins + 1)
    else:
        raise ValueError(f"Unknown binning mode: {mode}")

    if len(edges) < 3:
        return pd.DataFrame(columns=["x", "mean", "low", "high"])

    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right == edges[-1]:
            part = df[(df[x_col] >= left) & (df[x_col] <= right)]
        else:
            part = df[(df[x_col] >= left) & (df[x_col] < right)]
        if len(part) == 0:
            continue
        y = part[y_col].to_numpy()
        mean = float(np.mean(y))
        se = float(np.std(y, ddof=1) / np.sqrt(len(y))) if len(y) > 1 else 0.0
        rows.append(
            {
                "x": float(part[x_col].mean()),
                "mean": mean,
                "low": mean - 1.96 * se,
                "high": mean + 1.96 * se,
            }
        )
    return pd.DataFrame(rows)


def corr_text(df: pd.DataFrame, x_col: str, y_col: str) -> str:
    pearson = df[[x_col, y_col]].corr(method="pearson").iloc[0, 1]
    spearman = df[[x_col, y_col]].corr(method="spearman").iloc[0, 1]
    return f"Pearson r={pearson:.3f}\nSpearman rho={spearman:.3f}\nn={len(df):,}"


def style_axis(
    ax,
    title: str,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    bins: int,
    binning: str,
    point_color: str,
    point_alpha: float,
) -> None:
    ax.scatter(
        df[x_col],
        df[y_col],
        s=7,
        c=point_color,
        alpha=point_alpha,
        linewidths=0,
        rasterized=True,
    )

    summary = bin_summary(df, x_col, y_col, bins, binning)
    if not summary.empty:
        ax.plot(summary["x"], summary["mean"], color="#D62728", linewidth=2.2, label="Quantile-bin mean")
        ax.fill_between(
            summary["x"].to_numpy(),
            summary["low"].to_numpy(),
            summary["high"].to_numpy(),
            color="#D62728",
            alpha=0.16,
            linewidth=0,
            label="95% CI",
        )

    ax.axhline(0, color="#6B7280", linewidth=0.9, linestyle="--", alpha=0.65)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("CKA similarity")
    ax.set_ylabel("Class-selectivity profile similarity")
    ax.grid(True, color="#E5E7EB", linewidth=0.8)
    ax.text(
        0.98,
        0.04,
        corr_text(df, x_col, y_col),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.9},
    )


def plot_by_dataset(
    df: pd.DataFrame,
    out_prefix: Path,
    y_col: str,
    bins: int,
    binning: str,
    point_color: str,
    point_alpha: float,
) -> None:
    datasets = [d for d in ["domainnet", "pacs", "officehome"] if d in set(df["dataset"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.4), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        part = df[df["dataset"] == dataset].copy()
        style_axis(ax, DATASET_TITLES.get(dataset, dataset), part, "cka", y_col, bins, binning, point_color, point_alpha)

    axes[0].legend(loc="upper left", frameon=True, fontsize=9)
    fig.suptitle("CKA vs. Class-Selectivity Profile Similarity", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_overall(
    df: pd.DataFrame,
    out_prefix: Path,
    y_col: str,
    bins: int,
    binning: str,
    point_color: str,
    point_alpha: float,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    style_axis(ax, "Overall", df, "cka", y_col, bins, binning, point_color, point_alpha)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CKA vs. class-selectivity profile similarity.")
    parser.add_argument(
        "--input",
        default="class_selectivity_profile_validation/channel_pairs_sampled.csv",
        help="Path to channel_pairs_sampled.csv.",
    )
    parser.add_argument(
        "--out_dir",
        default="class_selectivity_profile_validation/figures",
        help="Directory for output figures.",
    )
    parser.add_argument("--y_col", default="profile_pearson", choices=["profile_pearson", "profile_spearman"])
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--binning", default="quantile", choices=["quantile", "equal_width"])
    parser.add_argument("--point_color", default="#4C78A8", help="Scatter point color, e.g. '#6B7280'.")
    parser.add_argument("--point_alpha", type=float, default=0.08, help="Scatter point opacity in [0, 1].")
    parser.add_argument(
        "--min_cka_quantile",
        type=float,
        default=None,
        help="Optional global CKA quantile cutoff. For example, 0.9 plots only the top 10% CKA pairs.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["cka", args.y_col, "dataset"])
    quantile_suffix = ""
    if args.min_cka_quantile is not None:
        if not 0.0 <= args.min_cka_quantile < 1.0:
            raise ValueError("--min_cka_quantile must be in [0, 1).")
        cutoff = float(df["cka"].quantile(args.min_cka_quantile))
        df = df[df["cka"] >= cutoff].copy()
        kept_percent = int(round((1.0 - args.min_cka_quantile) * 100))
        quantile_suffix = f"_top{kept_percent}pct"
        print(f"Filtering to CKA >= {cutoff:.6f}; kept {len(df)} rows.")

    suffix = "pearson" if args.y_col == "profile_pearson" else "spearman"
    binning_suffix = "" if args.binning == "quantile" else f"_{args.binning}"
    plot_by_dataset(
        df,
        out_dir / f"cka_vs_profile_similarity_by_dataset_{suffix}{quantile_suffix}{binning_suffix}",
        args.y_col,
        args.bins,
        args.binning,
        args.point_color,
        args.point_alpha,
    )
    plot_overall(
        df,
        out_dir / f"cka_vs_profile_similarity_overall_{suffix}{quantile_suffix}{binning_suffix}",
        args.y_col,
        args.bins,
        args.binning,
        args.point_color,
        args.point_alpha,
    )

    print(f"Wrote figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
