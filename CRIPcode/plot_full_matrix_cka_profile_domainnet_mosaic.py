import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_full_matrix_cka_profile_by_target_domain import (
    DOMAIN_ORDER,
    apply_quantile_filter,
    load_index,
    load_pair_arrays,
    pretty_domain,
    style_axis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create one compact DomainNet target-domain mosaic figure.")
    parser.add_argument("--matrix_root", default="class_selectivity_profile_validation_full_matrices/full_matrices")
    parser.add_argument("--out_dir", default="class_selectivity_profile_validation_full_matrices/figures_domainnet_mosaic")
    parser.add_argument("--dataset", default="domainnet")
    parser.add_argument("--y_col", default="profile_pearson", choices=["profile_pearson", "profile_spearman"])
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--binning", default="equal_width", choices=["quantile", "equal_width"])
    parser.add_argument("--min_cka_quantile", type=float, default=0.99)
    parser.add_argument("--point_color", default="#2563EB")
    parser.add_argument("--point_alpha", type=float, default=0.08)
    parser.add_argument("--fig_width", type=float, default=19.0)
    parser.add_argument("--fig_height", type=float, default=13.2)
    parser.add_argument("--formats", default="png,pdf,svg")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = load_index(Path(args.matrix_root))
    dataset_index = index[index["dataset"] == args.dataset]
    domains = [d for d in DOMAIN_ORDER[args.dataset] if d in set(dataset_index["target_domain"])]

    nrows = len(domains)
    ncols = len(domains) - 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(args.fig_width, args.fig_height), sharey=True)

    summary_rows = []
    for row_idx, target_domain in enumerate(domains):
        sources = [d for d in domains if d != target_domain]
        for col_idx, source_domain in enumerate(sources):
            ax = axes[row_idx, col_idx]
            pair_index = dataset_index[
                (dataset_index["target_domain"] == target_domain)
                & (dataset_index["source_domain"] == source_domain)
            ]
            x, y = load_pair_arrays(pair_index["path"].tolist(), args.y_col)
            x, y, cutoff = apply_quantile_filter(x, y, args.min_cka_quantile)
            stats = style_axis(
                ax,
                x,
                y,
                f"{pretty_domain(source_domain)} $\\rightarrow$ {pretty_domain(target_domain)}",
                args.bins,
                args.binning,
                args.point_color,
                args.point_alpha,
            )
            ax.title.set_fontsize(8)
            ax.xaxis.label.set_size(7)
            ax.yaxis.label.set_size(7)
            ax.tick_params(axis="both", labelsize=7)
            stats.update(
                {
                    "dataset": args.dataset,
                    "target_domain": target_domain,
                    "source_domain": source_domain,
                    "seeds": ",".join(str(s) for s in sorted(pair_index["seed"].unique())),
                    "num_matrix_files": int(len(pair_index)),
                    "y_metric": args.y_col,
                    "binning": args.binning,
                    "min_cka_quantile": args.min_cka_quantile,
                    "cka_cutoff": cutoff,
                }
            )
            summary_rows.append(stats)

    # No global title or bottom annotation: keep the canvas compact for insertion into slides/papers.
    fig.subplots_adjust(left=0.045, right=0.995, top=0.985, bottom=0.055, wspace=0.12, hspace=0.34)

    suffix = "pearson" if args.y_col == "profile_pearson" else "spearman"
    filter_suffix = "" if args.min_cka_quantile is None else f"_top{int(round((1 - args.min_cka_quantile) * 100))}pct"
    out_prefix = out_dir / f"{args.dataset}_target_mosaic_{suffix}{filter_suffix}_{args.binning}_fullmatrix"
    formats = [x.strip().lower().lstrip(".") for x in args.formats.split(",") if x.strip()]
    for fmt in formats:
        save_kwargs = {"bbox_inches": "tight"}
        if fmt in {"png", "jpg", "jpeg"}:
            save_kwargs["dpi"] = 300
        fig.savefig(out_prefix.with_suffix(f".{fmt}"), **save_kwargs)
    plt.close(fig)

    summary_path = out_dir / f"{args.dataset}_target_mosaic_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"Wrote mosaic to {out_prefix}")
    print(f"Wrote summary to {summary_path.resolve()}")


if __name__ == "__main__":
    main()
