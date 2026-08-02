import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple


T_CRIT_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def mean(values: List[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: List[float]) -> float:
    if len(values) < 2:
        return float("nan")
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))


def t_critical_975(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in T_CRIT_975:
        return T_CRIT_975[df]
    return 1.96


def t_pdf(x: float, df: int) -> float:
    log_norm = math.lgamma((df + 1) / 2) - math.lgamma(df / 2)
    log_norm -= 0.5 * (math.log(df) + math.log(math.pi))
    return math.exp(log_norm) * (1 + (x * x) / df) ** (-(df + 1) / 2)


def simpson(f, a: float, b: float) -> float:
    c = (a + b) / 2
    return (b - a) * (f(a) + 4 * f(c) + f(b)) / 6


def adaptive_simpson(f, a: float, b: float, eps: float, whole: float, depth: int) -> float:
    c = (a + b) / 2
    left = simpson(f, a, c)
    right = simpson(f, c, b)
    if depth <= 0 or abs(left + right - whole) <= 15 * eps:
        return left + right + (left + right - whole) / 15
    return (
        adaptive_simpson(f, a, c, eps / 2, left, depth - 1)
        + adaptive_simpson(f, c, b, eps / 2, right, depth - 1)
    )


def student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    if df <= 0 or math.isnan(t_stat):
        return float("nan")
    if math.isinf(t_stat):
        return 0.0
    x = abs(t_stat)
    if x == 0:
        return 1.0
    if x > 80:
        return 0.0
    f = lambda z: t_pdf(z, df)
    integral = adaptive_simpson(f, 0.0, x, 1e-10, simpson(f, 0.0, x), 30)
    return max(0.0, min(1.0, 1.0 - 2.0 * integral))


def ci95(values: List[float]) -> Tuple[float, float]:
    if len(values) < 2:
        return (float("nan"), float("nan"))
    mu = mean(values)
    sd = sample_std(values)
    half = t_critical_975(len(values) - 1) * sd / math.sqrt(len(values))
    return mu - half, mu + half


def paired_ttest(diffs: List[float]) -> Tuple[float, Optional[float]]:
    if len(diffs) < 2:
        return float("nan"), None
    sd = sample_std(diffs)
    if sd == 0:
        return (math.inf if mean(diffs) > 0 else -math.inf), 0.0
    t_stat = mean(diffs) / (sd / math.sqrt(len(diffs)))
    try:
        from scipy import stats  # type: ignore

        p_value = float(stats.ttest_1samp(diffs, 0.0).pvalue)
    except Exception:
        p_value = student_t_two_sided_pvalue(t_stat, len(diffs) - 1)
    return float(t_stat), p_value


def exact_sign_flip_pvalue(diffs: List[float]) -> Optional[float]:
    nonzero = [abs(x) for x in diffs if abs(x) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return 1.0
    if n > 20:
        return None
    observed = abs(sum(diffs))
    total = 1 << n
    extreme = 0
    for mask in range(total):
        signed_sum = 0.0
        for i, value in enumerate(nonzero):
            signed_sum += value if ((mask >> i) & 1) else -value
        if abs(signed_sum) >= observed - 1e-12:
            extreme += 1
    return extreme / total


def cohen_dz(diffs: List[float]) -> float:
    sd = sample_std(diffs)
    if len(diffs) < 2 or sd == 0:
        return float("nan")
    return mean(diffs) / sd


def parse_float(row: Dict[str, str], key: str) -> float:
    return float(row[key])


def infer_dataset(path: str, row: Dict[str, str]) -> str:
    lowered = os.path.basename(path).lower()
    if "domainnet" in lowered:
        return "DomainNet"
    if "officehome" in lowered or "office_home" in lowered:
        return "OfficeHome"
    if "pacs" in lowered:
        return "PACS"
    return row.get("dataset", "Unknown")


def read_rows(patterns: Iterable[str], default_seed: Optional[int]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    paths: List[str] = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    for path in sorted(set(paths)):
        if os.path.basename(path).endswith("_round_metrics.csv"):
            continue
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = {"target_id", "domain", "acc_base", "acc_fused"}
            if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
                continue
            for raw in reader:
                seed_value = raw.get("seed")
                if seed_value in (None, ""):
                    if default_seed is None:
                        raise ValueError(f"{path} has no seed column; pass --default_seed for legacy single-seed CSVs")
                    seed = int(default_seed)
                else:
                    seed = int(float(seed_value))
                acc_base = parse_float(raw, "acc_base")
                acc_fused = parse_float(raw, "acc_fused")
                rows.append({
                    "dataset": infer_dataset(path, raw),
                    "method": raw.get("method") or "CRIP",
                    "seed": seed,
                    "target_id": int(float(raw["target_id"])),
                    "domain": raw["domain"],
                    "split": raw.get("split", ""),
                    "acc_base": acc_base,
                    "acc_fused": acc_fused,
                    "delta": parse_float(raw, "delta") if raw.get("delta") else acc_fused - acc_base,
                    "source_file": path,
                })
    return rows


def parse_seed_filter(text: Optional[str]) -> Optional[set]:
    if not text:
        return None
    return {int(item.strip()) for item in text.split(",") if item.strip()}


def summarize_group(name: str, rows: List[Dict[str, object]]) -> Dict[str, object]:
    base = [float(r["acc_base"]) for r in rows]
    fused = [float(r["acc_fused"]) for r in rows]
    deltas = [float(r["delta"]) for r in rows]
    delta_ci = ci95(deltas)
    t_stat, p_value = paired_ttest(deltas)
    sign_p = exact_sign_flip_pvalue(deltas)
    seeds = sorted({int(r["seed"]) for r in rows})
    return {
        "group": name,
        "n": len(rows),
        "seeds": ",".join(str(s) for s in seeds),
        "base_mean": mean(base),
        "base_std": sample_std(base),
        "fused_mean": mean(fused),
        "fused_std": sample_std(fused),
        "delta_mean": mean(deltas),
        "delta_std": sample_std(deltas),
        "delta_ci95_low": delta_ci[0],
        "delta_ci95_high": delta_ci[1],
        "paired_t": t_stat,
        "paired_t_p": p_value,
        "signflip_p": sign_p,
        "cohen_dz": cohen_dz(deltas),
    }


def average_by_seed(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_seed: Dict[int, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_seed[int(row["seed"])].append(row)

    averaged = []
    for seed, seed_rows in sorted(by_seed.items()):
        base = mean([float(r["acc_base"]) for r in seed_rows])
        fused = mean([float(r["acc_fused"]) for r in seed_rows])
        first = seed_rows[0]
        averaged.append({
            "dataset": first["dataset"],
            "method": first["method"],
            "seed": seed,
            "target_id": -1,
            "domain": first["domain"],
            "split": first["split"],
            "acc_base": base,
            "acc_fused": fused,
            "delta": fused - base,
            "source_file": "",
        })
    return averaged


def aggregate(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    summaries: List[Dict[str, object]] = []
    by_dataset_domain: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    by_dataset_seed: Dict[Tuple[str, str, int], List[Dict[str, object]]] = defaultdict(list)

    for row in rows:
        by_dataset_domain[(str(row["dataset"]), str(row["method"]), str(row["domain"]))].append(row)
        by_dataset_seed[(str(row["dataset"]), str(row["method"]), int(row["seed"]))].append(row)

    tests_for_correction = []
    for (dataset, method, domain), group_rows in sorted(by_dataset_domain.items()):
        summary = summarize_group(f"{dataset}/{method}:{domain}", average_by_seed(group_rows))
        summaries.append(summary)
        tests_for_correction.append(summary)

    by_dataset_overall: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for (dataset, method, seed), seed_rows in sorted(by_dataset_seed.items()):
        seed_domain_rows = average_by_seed(seed_rows)
        base = mean([float(r["acc_base"]) for r in seed_domain_rows])
        fused = mean([float(r["acc_fused"]) for r in seed_domain_rows])
        by_dataset_overall[(dataset, method)].append({
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "target_id": -1,
            "domain": "OVERALL",
            "split": "",
            "acc_base": base,
            "acc_fused": fused,
            "delta": fused - base,
            "source_file": "",
        })

    for (dataset, method), group_rows in sorted(by_dataset_overall.items()):
        summary = summarize_group(f"{dataset}/{method}:OVERALL", group_rows)
        summaries.append(summary)
        tests_for_correction.append(summary)

    m = len(tests_for_correction)
    for summary in summaries:
        p = summary.get("paired_t_p")
        summary["paired_t_p_bonferroni"] = min(float(p) * m, 1.0) if p is not None else None
        sp = summary.get("signflip_p")
        summary["signflip_p_bonferroni"] = min(float(sp) * m, 1.0) if sp is not None else None
    return summaries


def fmt_float(value: object, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(x):
        return "NA"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.{digits}f}"


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = [
        "group", "n", "seeds",
        "base_mean", "base_std", "fused_mean", "fused_std",
        "delta_mean", "delta_std", "delta_ci95_low", "delta_ci95_high",
        "paired_t", "paired_t_p", "paired_t_p_bonferroni",
        "signflip_p", "signflip_p_bonferroni", "cohen_dz",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: str, rows: List[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("| Group | n | Base Acc | Method Acc | Delta | 95% CI Delta | p(t-test) | p(Bonf.) | Cohen dz |\n")
        f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            base = f"{fmt_float(row['base_mean'] * 100, 2)} +/- {fmt_float(row['base_std'] * 100, 2)}"
            fused = f"{fmt_float(row['fused_mean'] * 100, 2)} +/- {fmt_float(row['fused_std'] * 100, 2)}"
            delta = f"{fmt_float(row['delta_mean'] * 100, 2)} +/- {fmt_float(row['delta_std'] * 100, 2)}"
            ci = f"[{fmt_float(row['delta_ci95_low'] * 100, 2)}, {fmt_float(row['delta_ci95_high'] * 100, 2)}]"
            f.write(
                f"| {row['group']} | {row['n']} | {base} | {fused} | {delta} | {ci} | "
                f"{fmt_float(row['paired_t_p'], 4)} | {fmt_float(row['paired_t_p_bonferroni'], 4)} | "
                f"{fmt_float(row['cohen_dz'], 3)} |\n"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="CSV files or glob patterns from CRIP evaluation")
    ap.add_argument("--out_dir", type=str, default="./multiseed_results/statistics")
    ap.add_argument("--default_seed", type=int, default=None, help="only for legacy CSVs without a seed column")
    ap.add_argument("--seeds", type=str, default="", help="optional comma-separated seed filter, e.g. 42,123,456")
    args = ap.parse_args()

    rows = read_rows(args.inputs, default_seed=args.default_seed)
    seed_filter = parse_seed_filter(args.seeds)
    if seed_filter is not None:
        rows = [row for row in rows if int(row["seed"]) in seed_filter]
    if not rows:
        raise RuntimeError("No evaluation rows were found.")

    summaries = aggregate(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "multiseed_statistics.csv")
    md_path = os.path.join(args.out_dir, "multiseed_statistics.md")
    json_path = os.path.join(args.out_dir, "multiseed_statistics.json")
    write_csv(csv_path, summaries)
    write_markdown(md_path, summaries)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"rows": summaries}, f, indent=2, ensure_ascii=False)

    print(f"[Saved] {csv_path}")
    print(f"[Saved] {md_path}")
    print(f"[Saved] {json_path}")
    if any(row["paired_t_p"] is None for row in summaries):
        print("[Warn] paired_t_p is NA for groups with fewer than two seeds.")


if __name__ == "__main__":
    main()
