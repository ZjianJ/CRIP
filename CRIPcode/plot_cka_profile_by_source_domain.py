import argparse
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_TITLES = {
    "domainnet": "DomainNet",
    "pacs": "PACS",
    "officehome": "OfficeHome",
}

DOMAIN_TITLES = {
    "art_painting": "Art",
    "cartoon": "Cartoon",
    "photo": "Photo",
    "sketch": "Sketch",
    "clipart": "Clipart",
    "infograph": "Infograph",
    "painting": "Painting",
    "quickdraw": "Quickdraw",
    "real": "Real",
    "Art": "Art",
    "Clipart": "Clipart",
    "Product": "Product",
    "Real World": "Real World",
}

DOMAIN_ORDER = {
    "pacs": ["art_painting", "cartoon", "photo", "sketch"],
    "domainnet": ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"],
    "officehome": ["Art", "Clipart", "Product", "Real World"],
}


def pretty_domain(name: str) -> str:
    return DOMAIN_TITLES.get(name, name)


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def bin_summary(df: pd.DataFrame, y_col: str, bins: int, mode: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["x", "mean", "low", "high"])

    x = df["cka"].to_numpy()
    if mode == "quantile":
        edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, bins + 1)))
    elif mode == "equal_width":
        edges = np.linspace(float(np.min(x)), float(np.max(x)), bins + 1)
    else:
        raise ValueError(f"Unknown binning mode: {mode}")

    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right == edges[-1]:
            part = df[(df["cka"] >= left) & (df["cka"] <= right)]
        else:
            part = df[(df["cka"] >= left) & (df["cka"] < right)]
        if part.empty:
            continue
        y = part[y_col].to_numpy()
        mean = float(np.mean(y))
        se = float(np.std(y, ddof=1) / np.sqrt(len(y))) if len(y) > 1 else 0.0
        rows.append(
            {
                "x": float(part["cka"].mean()),
                "mean": mean,
                "low": mean - 1.96 * se,
                "high": mean + 1.96 * se,
            }
        )
    return pd.DataFrame(rows)


def corr_values(df: pd.DataFrame, y_col: str) -> tuple[float, float]:
    pearson = float(df[["cka", y_col]].corr(method="pearson").iloc[0, 1])
    spearman = float(df[["cka", y_col]].corr(method="spearman").iloc[0, 1])
    return pearson, spearman


def apply_optional_cka_filter(df: pd.DataFrame, min_cka_quantile: float | None) -> tuple[pd.DataFrame, float | None]:
    if min_cka_quantile is None:
        return df, None
    cutoff = float(df["cka"].quantile(min_cka_quantile))
    return df[df["cka"] >= cutoff].copy(), cutoff


def style_axis(
    ax,
    df: pd.DataFrame,
    title: str,
    y_col: str,
    bins: int,
    binning: str,
    point_color: str,
    point_alpha: float,
) -> dict[str, object]:
    ax.scatter(
        df["cka"],
        df[y_col],
        s=7,
        c=point_color,
        alpha=point_alpha,
        linewidths=0,
        rasterized=True,
    )

    summary = bin_summary(df, y_col, bins, binning)
    if not summary.empty:
        ax.plot(summary["x"], summary["mean"], color="#D62728", linewidth=2.0)
        ax.fill_between(
            summary["x"].to_numpy(),
            summary["low"].to_numpy(),
            summary["high"].to_numpy(),
            color="#D62728",
            alpha=0.16,
            linewidth=0,
        )

    pearson, spearman = corr_values(df, y_col)
    ax.axhline(0.0, color="#6B7280", linewidth=0.9, linestyle="--", alpha=0.65)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("CKA similarity")
    ax.set_ylabel("Profile similarity")
    ax.grid(True, color="#E5E7EB", linewidth=0.8)
    ax.text(
        0.98,
        0.04,
        f"r={pearson:.3f}\nrho={spearman:.3f}\nn={len(df):,}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.9},
    )
    return {
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "n": int(len(df)),
        "cka_min": float(df["cka"].min()),
        "cka_max": float(df["cka"].max()),
        "cka_mean": float(df["cka"].mean()),
        f"{y_col}_mean": float(df[y_col].mean()),
        f"{y_col}_median": float(df[y_col].median()),
    }


def plot_one_source(
    df: pd.DataFrame,
    dataset: str,
    source_domain: str,
    out_dir: Path,
    y_col: str,
    bins: int,
    binning: str,
    point_color: str,
    point_alpha: float,
    min_cka_quantile: float | None,
) -> list[dict[str, object]]:
    source_df = df[(df["dataset"] == dataset) & (df["source_domain"] == source_domain)].copy()
    targets = [d for d in DOMAIN_ORDER.get(dataset, sorted(source_df["target_domain"].unique())) if d in set(source_df["target_domain"])]
    targets = [t for t in targets if t != source_domain]
    if not targets:
        return []

    n_targets = len(targets)
    ncols = 3 if n_targets <= 3 else 3
    nrows = math.ceil(n_targets / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.1 * nrows), sharey=True)
    axes = np.array(axes).reshape(-1)

    summary_rows = []
    for ax, target_domain in zip(axes, targets):
        part = source_df[source_df["target_domain"] == target_domain].copy()
        part, cutoff = apply_optional_cka_filter(part, min_cka_quantile)
        stats = style_axis(
            ax,
            part,
            f"{pretty_domain(source_domain)} $\\rightarrow$ {pretty_domain(target_domain)}",
            y_col,
            bins,
            binning,
            point_color,
            point_alpha,
        )
        stats.update(
            {
                "dataset": dataset,
                "source_domain": source_domain,
                "target_domain": target_domain,
                "y_metric": y_col,
                "binning": binning,
                "min_cka_quantile": min_cka_quantile,
                "cka_cutoff": cutoff,
            }
        )
        summary_rows.append(stats)

    for ax in axes[n_targets:]:
        ax.axis("off")

    y_name = "Pearson" if y_col == "profile_pearson" else "Spearman"
    filter_text = "" if min_cka_quantile is None else f" | Top {int(round((1 - min_cka_quantile) * 100))}% CKA"
    fig.suptitle(
        f"{DATASET_TITLES.get(dataset, dataset)}: source = {pretty_domain(source_domain)}{filter_text}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.text(0.5, -0.01, f"CKA similarity vs. {y_name} class-selectivity profile similarity", ha="center", fontsize=11)
    fig.tight_layout()

    suffix = "pearson" if y_col == "profile_pearson" else "spearman"
    filter_suffix = "" if min_cka_quantile is None else f"_top{int(round((1 - min_cka_quantile) * 100))}pct"
    out_prefix = out_dir / dataset / f"{dataset}_source_{slug(source_domain)}_{suffix}{filter_suffix}_{binning}"
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CKA/profile similarity grouped by source domain.")
    parser.add_argument("--input", default="class_selectivity_profile_validation/channel_pairs_sampled.csv")
    parser.add_argument("--out_dir", default="class_selectivity_profile_validation/figures_by_source")
    parser.add_argument("--datasets", default="domainnet,pacs,officehome")
    parser.add_argument("--y_col", default="profile_pearson", choices=["profile_pearson", "profile_spearman"])
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--binning", default="quantile", choices=["quantile", "equal_width"])
    parser.add_argument("--point_color", default="#4C78A8")
    parser.add_argument("--point_alpha", type=float, default=0.09)
    parser.add_argument("--min_cka_quantile", type=float, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["dataset", "source_domain", "target_domain", "cka", args.y_col]
    )
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for dataset in datasets:
        dataset_df = df[df["dataset"] == dataset]
        sources = [d for d in DOMAIN_ORDER.get(dataset, sorted(dataset_df["source_domain"].unique())) if d in set(dataset_df["source_domain"])]
        for source_domain in sources:
            rows.extend(
                plot_one_source(
                    df,
                    dataset,
                    source_domain,
                    out_dir,
                    args.y_col,
                    args.bins,
                    args.binning,
                    args.point_color,
                    args.point_alpha,
                    args.min_cka_quantile,
                )
            )

    summary_path = out_dir / "source_domain_correlation_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(rows)} source-target summaries to {summary_path.resolve()}")
    print(f"Wrote figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
