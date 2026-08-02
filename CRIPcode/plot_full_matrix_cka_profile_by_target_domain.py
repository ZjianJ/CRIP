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


def scalar(item) -> str:
    value = np.asarray(item).item()
    return str(value)


def load_index(matrix_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(matrix_root.glob("*/*/*.npz")):
        with np.load(path, allow_pickle=False) as data:
            rows.append(
                {
                    "path": str(path),
                    "dataset": scalar(data["dataset"]),
                    "seed": int(np.asarray(data["seed"]).item()),
                    "target_domain": scalar(data["target_domain"]),
                    "source_domain": scalar(data["source_domain"]),
                    "layer": scalar(data["layer"]),
                }
            )
    if not rows:
        raise FileNotFoundError(f"No .npz files found under {matrix_root}")
    return pd.DataFrame(rows)


def load_pair_arrays(paths: list[str], y_col: str) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            xs.append(data["cka"].reshape(-1).astype("float32"))
            ys.append(data[y_col].reshape(-1).astype("float32"))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def apply_quantile_filter(x: np.ndarray, y: np.ndarray, quantile: float | None) -> tuple[np.ndarray, np.ndarray, float | None]:
    if quantile is None:
        return x, y, None
    cutoff = float(np.quantile(x, quantile))
    keep = x >= cutoff
    return x[keep], y[keep], cutoff


def bin_summary(x: np.ndarray, y: np.ndarray, bins: int, mode: str) -> pd.DataFrame:
    if mode == "quantile":
        edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, bins + 1)))
    elif mode == "equal_width":
        edges = np.linspace(float(np.min(x)), float(np.max(x)), bins + 1)
    else:
        raise ValueError(f"Unknown binning mode: {mode}")

    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right == edges[-1]:
            idx = (x >= left) & (x <= right)
        else:
            idx = (x >= left) & (x < right)
        if not np.any(idx):
            continue
        y_part = y[idx]
        mean = float(np.mean(y_part))
        se = float(np.std(y_part, ddof=1) / np.sqrt(len(y_part))) if len(y_part) > 1 else 0.0
        rows.append(
            {
                "x": float(np.mean(x[idx])),
                "mean": mean,
                "low": mean - 1.96 * se,
                "high": mean + 1.96 * se,
                "n": int(len(y_part)),
            }
        )
    return pd.DataFrame(rows)


def corr_values(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    pearson = float(pd.Series(x).corr(pd.Series(y), method="pearson"))
    spearman = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
    return pearson, spearman


def style_axis(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    bins: int,
    binning: str,
    point_color: str,
    point_alpha: float,
) -> dict[str, float | int]:
    ax.scatter(x, y, s=3.5, c=point_color, alpha=point_alpha, linewidths=0, rasterized=True)
    summary = bin_summary(x, y, bins, binning)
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

    pearson, spearman = corr_values(x, y)
    ax.axhline(0.0, color="#6B7280", linewidth=0.9, linestyle="--", alpha=0.65)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("CKA similarity")
    ax.set_ylabel("Profile similarity")
    ax.grid(True, color="#E5E7EB", linewidth=0.8)
    ax.text(
        0.98,
        0.04,
        f"r={pearson:.3f}\nrho={spearman:.3f}\nn={len(x):,}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.9},
    )
    return {
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "n": int(len(x)),
        "cka_min": float(np.min(x)),
        "cka_max": float(np.max(x)),
        "cka_mean": float(np.mean(x)),
        "profile_mean": float(np.mean(y)),
        "profile_median": float(np.median(y)),
    }


def plot_one_target(
    index: pd.DataFrame,
    dataset: str,
    target_domain: str,
    out_dir: Path,
    y_col: str,
    bins: int,
    binning: str,
    min_cka_quantile: float | None,
    point_color: str,
    point_alpha: float,
    ncols: int,
    formats: list[str],
) -> list[dict[str, object]]:
    target_index = index[(index["dataset"] == dataset) & (index["target_domain"] == target_domain)]
    sources = [d for d in DOMAIN_ORDER.get(dataset, sorted(target_index["source_domain"].unique())) if d in set(target_index["source_domain"])]
    sources = [s for s in sources if s != target_domain]
    if not sources:
        return []

    ncols = min(max(1, ncols), len(sources))
    nrows = math.ceil(len(sources) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.1 * nrows), sharey=True)
    axes = np.array(axes).reshape(-1)

    rows = []
    for ax, source_domain in zip(axes, sources):
        pair_index = target_index[target_index["source_domain"] == source_domain]
        x, y = load_pair_arrays(pair_index["path"].tolist(), y_col)
        x, y, cutoff = apply_quantile_filter(x, y, min_cka_quantile)
        stats = style_axis(
            ax,
            x,
            y,
            f"{pretty_domain(source_domain)} $\\rightarrow$ {pretty_domain(target_domain)}",
            bins,
            binning,
            point_color,
            point_alpha,
        )
        stats.update(
            {
                "dataset": dataset,
                "target_domain": target_domain,
                "source_domain": source_domain,
                "seeds": ",".join(str(s) for s in sorted(pair_index["seed"].unique())),
                "num_matrix_files": int(len(pair_index)),
                "y_metric": y_col,
                "binning": binning,
                "min_cka_quantile": min_cka_quantile,
                "cka_cutoff": cutoff,
            }
        )
        rows.append(stats)

    for ax in axes[len(sources):]:
        ax.axis("off")

    y_name = "Pearson" if y_col == "profile_pearson" else "Spearman"
    filter_text = "" if min_cka_quantile is None else f" | Top {int(round((1 - min_cka_quantile) * 100))}% CKA"
    fig.suptitle(
        f"{DATASET_TITLES.get(dataset, dataset)}: target = {pretty_domain(target_domain)}{filter_text}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.text(0.5, -0.01, f"CKA similarity vs. {y_name} class-selectivity profile similarity", ha="center", fontsize=11)
    fig.tight_layout()

    suffix = "pearson" if y_col == "profile_pearson" else "spearman"
    filter_suffix = "" if min_cka_quantile is None else f"_top{int(round((1 - min_cka_quantile) * 100))}pct"
    out_prefix = out_dir / dataset / f"{dataset}_target_{slug(target_domain)}_{suffix}{filter_suffix}_{binning}_fullmatrix"
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        save_kwargs = {"bbox_inches": "tight"}
        if fmt.lower() in {"png", "jpg", "jpeg"}:
            save_kwargs["dpi"] = 300
        fig.savefig(out_prefix.with_suffix(f".{fmt.lower()}"), **save_kwargs)
    plt.close(fig)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot target-domain CKA/profile figures from full 512x512 matrices.")
    parser.add_argument("--matrix_root", default="class_selectivity_profile_validation_full_matrices/full_matrices")
    parser.add_argument("--out_dir", default="class_selectivity_profile_validation_full_matrices/figures_by_target_top1_fullmatrix")
    parser.add_argument("--datasets", default="domainnet,pacs,officehome")
    parser.add_argument("--y_col", default="profile_pearson", choices=["profile_pearson", "profile_spearman"])
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--binning", default="equal_width", choices=["quantile", "equal_width"])
    parser.add_argument("--min_cka_quantile", type=float, default=0.99)
    parser.add_argument("--point_color", default="#2563EB")
    parser.add_argument("--point_alpha", type=float, default=0.12)
    parser.add_argument("--ncols", type=int, default=3)
    parser.add_argument("--formats", default="png,pdf", help="Comma-separated output formats, e.g. png,pdf,svg.")
    args = parser.parse_args()

    matrix_root = Path(args.matrix_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = load_index(matrix_root)
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    formats = [x.strip().lower().lstrip(".") for x in args.formats.split(",") if x.strip()]

    rows = []
    for dataset in datasets:
        dataset_index = index[index["dataset"] == dataset]
        targets = [d for d in DOMAIN_ORDER.get(dataset, sorted(dataset_index["target_domain"].unique())) if d in set(dataset_index["target_domain"])]
        for target_domain in targets:
            rows.extend(
                plot_one_target(
                    index,
                    dataset,
                    target_domain,
                    out_dir,
                    args.y_col,
                    args.bins,
                    args.binning,
                    args.min_cka_quantile,
                    args.point_color,
                    args.point_alpha,
                    args.ncols,
                    formats,
                )
            )

    summary_path = out_dir / "target_domain_fullmatrix_correlation_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(rows)} source-target summaries to {summary_path.resolve()}")
    print(f"Wrote figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
