import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DATASET_NAMES = {
    "domainnet": "DomainNet",
    "pacs": "PACS",
    "officehome": "OfficeHome",
    "overall": "Overall",
}

METRIC_NAMES = {
    "profile_mean": "Profile similarity",
    "pearson_r": "Pearson $r$",
    "spearman_rho": "Spearman $\\rho$",
}


def scalar(value) -> str:
    return str(np.asarray(value).item())


def parse_contrast(text: str) -> tuple[str, float, float]:
    name, bottom_text, top_text = text.split(":")
    return name, float(bottom_text), float(top_text)


def sci_latex(value: float) -> str:
    if not np.isfinite(value):
        return "--"
    if value == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10**exponent)
    return f"{mantissa:.2f} \\times 10^{{{exponent}}}"


def region_rows_for_file(path: Path, contrast_name: str, bottom_frac: float, top_frac: float) -> list[dict[str, object]]:
    with np.load(path, allow_pickle=False) as data:
        cka = data["cka"].reshape(-1).astype("float64")
        sim = data["profile_pearson"].reshape(-1).astype("float64")
        metadata = {
            "dataset": scalar(data["dataset"]),
            "seed": int(np.asarray(data["seed"]).item()),
            "target_domain": scalar(data["target_domain"]),
            "source_domain": scalar(data["source_domain"]),
            "layer": scalar(data["layer"]),
        }

    mask = np.isfinite(cka) & np.isfinite(sim)
    cka = cka[mask]
    sim = sim[mask]
    bottom_threshold = float(np.quantile(cka, bottom_frac))
    top_threshold = float(np.quantile(cka, 1.0 - top_frac))
    regions = [
        (f"Bottom {int(round(bottom_frac * 100))}%", cka <= bottom_threshold, bottom_threshold),
        (f"Top {int(round(top_frac * 100))}%", cka >= top_threshold, top_threshold),
    ]
    rows = []
    for region_name, keep, threshold in regions:
        x = cka[keep]
        y = sim[keep]
        rows.append(
            {
                **metadata,
                "contrast": contrast_name,
                "region": region_name,
                "n": int(len(x)),
                "cka_threshold": threshold,
                "cka_mean": float(np.mean(x)),
                "profile_mean": float(np.mean(y)),
                "profile_median": float(np.median(y)),
                "pearson_r": float(stats.pearsonr(x, y).statistic) if len(x) > 1 else float("nan"),
                "spearman_rho": float(stats.spearmanr(x, y).statistic) if len(x) > 1 else float("nan"),
            }
        )
    return rows


def summarize(unit_rows: pd.DataFrame, contrast_name: str, bottom_label: str, top_label: str) -> pd.DataFrame:
    summary_rows = []
    metrics = ["profile_mean", "pearson_r", "spearman_rho"]
    group_cols = ["seed", "target_domain", "source_domain", "layer"]
    for dataset, dataset_rows in unit_rows.groupby("dataset", sort=True):
        pivot = dataset_rows.pivot_table(index=group_cols, columns="region", values=metrics, aggfunc="first")
        for metric in metrics:
            aligned = pd.concat(
                [pivot[(metric, bottom_label)], pivot[(metric, top_label)]],
                axis=1,
                keys=["bottom", "top"],
            ).dropna()
            diff = aligned["top"] - aligned["bottom"]
            summary_rows.append(
                {
                    "contrast": contrast_name,
                    "dataset": dataset,
                    "metric": metric,
                    "units": int(len(aligned)),
                    "bottom_label": bottom_label,
                    "top_label": top_label,
                    "bottom_mean": float(aligned["bottom"].mean()),
                    "bottom_std": float(aligned["bottom"].std(ddof=1)),
                    "top_mean": float(aligned["top"].mean()),
                    "top_std": float(aligned["top"].std(ddof=1)),
                    "top_minus_bottom_mean": float(diff.mean()),
                    "top_minus_bottom_std": float(diff.std(ddof=1)),
                    "paired_t_p_top_gt_bottom": float(stats.ttest_1samp(diff.to_numpy(), 0.0, alternative="greater").pvalue),
                    "sign_top_gt_bottom": int((diff > 0).sum()),
                }
            )

    pivot = unit_rows.pivot_table(
        index=["dataset", "seed", "target_domain", "source_domain", "layer"],
        columns="region",
        values=metrics,
        aggfunc="first",
    )
    for metric in metrics:
        aligned = pd.concat(
            [pivot[(metric, bottom_label)], pivot[(metric, top_label)]],
            axis=1,
            keys=["bottom", "top"],
        ).dropna()
        diff = aligned["top"] - aligned["bottom"]
        summary_rows.append(
            {
                "contrast": contrast_name,
                "dataset": "overall",
                "metric": metric,
                "units": int(len(aligned)),
                "bottom_label": bottom_label,
                "top_label": top_label,
                "bottom_mean": float(aligned["bottom"].mean()),
                "bottom_std": float(aligned["bottom"].std(ddof=1)),
                "top_mean": float(aligned["top"].mean()),
                "top_std": float(aligned["top"].std(ddof=1)),
                "top_minus_bottom_mean": float(diff.mean()),
                "top_minus_bottom_std": float(diff.std(ddof=1)),
                "paired_t_p_top_gt_bottom": float(stats.ttest_1samp(diff.to_numpy(), 0.0, alternative="greater").pvalue),
                "sign_top_gt_bottom": int((diff > 0).sum()),
            }
        )
    return pd.DataFrame(summary_rows)


def markdown_table(summary: pd.DataFrame) -> str:
    lines = [
        "| Contrast | Dataset | Metric | Bottom region | Top region | Top - Bottom | p-value |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    dataset_order = ["domainnet", "pacs", "officehome", "overall"]
    metric_order = ["profile_mean", "pearson_r", "spearman_rho"]
    summary = summary.copy()
    summary["dataset"] = pd.Categorical(summary["dataset"], dataset_order, ordered=True)
    summary["metric"] = pd.Categorical(summary["metric"], metric_order, ordered=True)
    for _, row in summary.sort_values(["contrast", "dataset", "metric"]).iterrows():
        p = row["paired_t_p_top_gt_bottom"]
        p_text = f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"
        lines.append(
            f"| {row['contrast']} | {DATASET_NAMES[str(row['dataset'])]} | {METRIC_NAMES[str(row['metric'])].replace('$', '')} | "
            f"{row['bottom_mean']:.4f} +/- {row['bottom_std']:.4f} | "
            f"{row['top_mean']:.4f} +/- {row['top_std']:.4f} | "
            f"{row['top_minus_bottom_mean']:.4f} | {p_text} |"
        )
    return "\n".join(lines) + "\n"


def latex_table_for_contrast(summary: pd.DataFrame, contrast_name: str) -> str:
    rows = summary[summary["contrast"] == contrast_name].copy()
    dataset_order = ["domainnet", "pacs", "officehome", "overall"]
    metric_order = ["profile_mean", "pearson_r", "spearman_rho"]
    rows["dataset"] = pd.Categorical(rows["dataset"], dataset_order, ordered=True)
    rows["metric"] = pd.Categorical(rows["metric"], metric_order, ordered=True)
    rows = rows.sort_values(["dataset", "metric"])
    bottom_label = str(rows.iloc[0]["bottom_label"])
    top_label = str(rows.iloc[0]["top_label"])
    label_slug = contrast_name.lower().replace(" ", "_").replace("%", "pct")

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{",
        f"Comparison between the {bottom_label} and {top_label} CKA regions.",
        f"For each experimental unit, channel pairs are selected according to their CKA scores.",
        "Results are reported as mean $\\pm$ standard deviation across experimental units.",
        "}",
        f"\\label{{tab:cka_region_{label_slug}}}",
        "",
        "\\setlength{\\tabcolsep}{8pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "\\multirow{2}{*}{Dataset}",
        "& \\multirow{2}{*}{Metric}",
        "& \\multicolumn{2}{c}{CKA Region}",
        "& \\multicolumn{2}{c}{Statistical Comparison} \\\\",
        "\\cmidrule(lr){3-4}",
        "\\cmidrule(lr){5-6}",
        "&",
        f"& {bottom_label}",
        f"& {top_label}",
        "& Top--Bottom",
        "& $p$-value \\\\",
        "\\midrule",
        "",
    ]

    for dataset_index, dataset in enumerate(dataset_order):
        dataset_rows = rows[rows["dataset"] == dataset]
        lines.append(f"\\multirow{{3}}{{*}}{{{DATASET_NAMES[dataset]}}}")
        for metric_index, (_, row) in enumerate(dataset_rows.iterrows()):
            prefix = "&" if metric_index > 0 else "&"
            p_text = sci_latex(float(row["paired_t_p_top_gt_bottom"]))
            lines.extend(
                [
                    f"{prefix} {METRIC_NAMES[str(row['metric'])]}",
                    f"& ${row['bottom_mean']:.4f} \\pm {row['bottom_std']:.4f}$",
                    f"& ${row['top_mean']:.4f} \\pm {row['top_std']:.4f}$",
                    f"& ${row['top_minus_bottom_mean']:.4f}$",
                    f"& ${p_text}$ \\\\",
                    "",
                ]
            )
        if dataset_index < len(dataset_order) - 1:
            lines.extend(["\\midrule", ""])

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix_root", default="class_selectivity_profile_validation_full_matrices/full_matrices")
    parser.add_argument("--out_dir", default="class_selectivity_profile_validation_full_matrices/cka_region_contrasts")
    parser.add_argument(
        "--contrasts",
        default="bottom10_top10:0.10:0.10,bottom70_top30:0.70:0.30,bottom50_top50:0.50:0.50",
        help="Comma-separated name:bottom_fraction:top_fraction entries.",
    )
    args = parser.parse_args()

    matrix_root = Path(args.matrix_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    contrasts = [parse_contrast(item) for item in args.contrasts.split(",") if item.strip()]
    files = sorted(matrix_root.glob("*/*/*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found under {matrix_root}")

    all_unit_rows = []
    all_summary_rows = []
    for contrast_name, bottom_frac, top_frac in contrasts:
        unit_rows = []
        for path in files:
            unit_rows.extend(region_rows_for_file(path, contrast_name, bottom_frac, top_frac))
        unit_df = pd.DataFrame(unit_rows)
        bottom_label = f"Bottom {int(round(bottom_frac * 100))}%"
        top_label = f"Top {int(round(top_frac * 100))}%"
        summary_df = summarize(unit_df, contrast_name, bottom_label, top_label)
        all_unit_rows.append(unit_df)
        all_summary_rows.append(summary_df)

    unit_all = pd.concat(all_unit_rows, ignore_index=True)
    summary_all = pd.concat(all_summary_rows, ignore_index=True)
    unit_all.to_csv(out_dir / "cka_region_contrasts_by_unit.csv", index=False, encoding="utf-8-sig")
    summary_all.to_csv(out_dir / "cka_region_contrasts_summary.csv", index=False, encoding="utf-8-sig")

    md = markdown_table(summary_all)
    (out_dir / "cka_region_contrasts_summary.md").write_text(md, encoding="utf-8")

    tex_parts = []
    for contrast_name, _, _ in contrasts:
        tex = latex_table_for_contrast(summary_all, contrast_name)
        (out_dir / f"{contrast_name}_table.tex").write_text(tex, encoding="utf-8")
        tex_parts.append(tex)
    (out_dir / "cka_region_contrasts_tables.tex").write_text("\n".join(tex_parts), encoding="utf-8")

    print(out_dir.resolve())
    print(md)


if __name__ == "__main__":
    main()
