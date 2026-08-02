"""
Inference overhead benchmark for CRIP.

Measures:
  - Baseline (target model only): latency, FLOPs, peak GPU memory
  - CRIP with K source models (K = 1, ..., 5): latency, FLOPs, peak GPU memory
  - Per-component breakdown:
      (a) source feature extraction (K source forward passes)
      (b) target forward with residual injection
  - Batch latency with bs=128

Output: CSV + LaTeX tables under --out_dir.
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torch.utils.flop_counter import FlopCounterMode

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from baseline_fedpft import parse_client_domain_map
from methods.CRIP import (
    CRIPPersonalizer,
    LayerOutputCollector,
    build_crip_plans,
    get_module_by_path,
)
from model.resnet18 import get_resnet18

# ---------------------------------------------------------------------------
#  Config
# ---------------------------------------------------------------------------

DOMAIN_MAPS = {
    "domainnet": "0:clipart,1:infograph,2:painting,3:quickdraw,4:real,5:sketch",
    "pacs": "0:art_painting,1:cartoon,2:photo,3:sketch",
    "officehome": "0:Art,1:Clipart,2:Product,3:Real World",
}

NUM_CLASSES = {"domainnet": 10, "pacs": 7, "officehome": 65}

WARMUP_ITERS = 10
TIMING_ITERS_LATENCY = 100    # batch_size = 1
TIMING_ITERS_BATCH = 50       # batch_size = 128

# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def parse_csv_list(text: str) -> List[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_int_list(text: str) -> List[int]:
    return [int(x) for x in parse_csv_list(text)]


def load_models(ckpt_dir: str, client_ids: List[int], num_classes: int,
                device: torch.device) -> Dict[int, nn.Module]:
    models: Dict[int, nn.Module] = {}
    for cid in client_ids:
        m = get_resnet18(num_classes=num_classes).to(device)
        ckpt = os.path.join(ckpt_dir, f"client_{cid}.pth")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        models[cid] = m
    return models


def dummy_loader(batch_size: int, num_batches: int) -> DataLoader:
    tensors = [torch.randn(batch_size, 3, 224, 224) for _ in range(num_batches)]
    return DataLoader(TensorDataset(torch.cat(tensors, dim=0)),
                      batch_size=batch_size, shuffle=False)


@torch.no_grad()
def measure_latency(fn, warmup: int, iters: int,
                    device: torch.device) -> Tuple[float, float]:
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    timings: List[float] = []
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    for _ in range(iters):
        starter.record()
        fn()
        ender.record()
        torch.cuda.synchronize(device)
        timings.append(starter.elapsed_time(ender))
    arr = np.array(timings)
    return float(arr.mean()), float(arr.std(ddof=1))


@torch.no_grad()
def measure_peak_memory(fn, device: torch.device) -> float:
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    fn()
    torch.cuda.synchronize(device)
    return float(torch.cuda.max_memory_allocated(device)) / (1024 ** 2)


@torch.no_grad()
def measure_gflops(fn, input_tensor: torch.Tensor) -> float:
    """Measure FLOPs via PyTorch built-in FlopCounterMode.  Returns GFLOPs."""
    flop_counter = FlopCounterMode(display=False)
    with flop_counter:
        fn()
    total_flops = flop_counter.get_total_flops()
    return float(total_flops) / 1e9


# ---------------------------------------------------------------------------
#  Benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(
    dataset: str,
    seed: int,
    ckpt_dir: str,
    device: torch.device,
    batch_size_latency: int = 1,
    batch_size_batch: int = 128,
    calibrate_batches: int = 4,
    inject_layers: Optional[List[str]] = None,
    alpha: float = 0.8,
) -> List[Dict[str, object]]:

    if inject_layers is None:
        inject_layers = ["layer4.1.conv2"]

    num_classes = NUM_CLASSES[dataset]
    client_ids, domains = parse_client_domain_map(DOMAIN_MAPS[dataset])
    models = load_models(ckpt_dir, client_ids, num_classes, device)
    rows: List[Dict[str, object]] = []

    max_targets = 4
    target_pool = client_ids[:max_targets] if len(client_ids) > max_targets else client_ids

    for tid in target_pool:
        target_model = models[tid]
        src_all = {cid: m for cid, m in models.items() if cid != tid}

        # ---- calibration ----
        calib_loader = dummy_loader(batch_size_batch, calibrate_batches)
        plans = build_crip_plans(
            target_model=target_model,
            source_models=src_all,
            calibration_loader=calib_loader,
            layer_paths=inject_layers,
            device=device,
            max_calibration_batches=calibrate_batches,
            alpha=alpha,
            match_mode="top1",
            injection_mode="residual",
            align_mean_std=False,
        )

        # ---- test tensors ----
        x1 = torch.randn(batch_size_latency, 3, 224, 224, device=device)
        x128 = torch.randn(batch_size_batch, 3, 224, 224, device=device)

        # ---- baseline ----
        def baseline_fwd_1():
            target_model(x1)

        def baseline_fwd_128():
            target_model(x128)

        mem_base = measure_peak_memory(lambda: target_model(x128), device)
        lat1_mean, lat1_std = measure_latency(baseline_fwd_1, WARMUP_ITERS,
                                               TIMING_ITERS_LATENCY, device)
        lat128_mean, lat128_std = measure_latency(baseline_fwd_128, WARMUP_ITERS // 2,
                                                   TIMING_ITERS_BATCH, device)
        gflops_base = measure_gflops(baseline_fwd_1, x1)

        rows.append({
            "dataset": dataset, "seed": seed, "target_client": tid,
            "method": "Baseline", "K": 0,
            "latency_ms_mean": lat1_mean, "latency_ms_std": lat1_std,
            "batch_latency_bs128_ms_mean": lat128_mean,
            "batch_latency_bs128_ms_std": lat128_std,
            "gflops": gflops_base,
            "peak_memory_mb": mem_base,
            "feat_extract_ms_mean": float("nan"), "feat_extract_ms_std": float("nan"),
            "inject_ms_mean": float("nan"), "inject_ms_std": float("nan"),
        })

        # ---- CRIP with varying K ----
        src_ids_sorted = sorted(src_all.keys())
        ks = [k for k in [1, 2, 3, 4, 5] if k <= len(src_ids_sorted)]

        for K in ks:
            src_subset = {sid: src_all[sid] for sid in src_ids_sorted[:K]}
            crip_model = CRIPPersonalizer(
                target_model=target_model,
                source_models=src_subset,
                plans={k: v for k, v in plans.items()},
                device=device,
            )

            def crip_fwd_1():
                crip_model(x1)

            def crip_fwd_128():
                crip_model(x128)

            # --- FLOPs (sum over K source + 1 target forward passes) ---
            # FlopCounterMode counts everything inside the context.
            gflops_crip = measure_gflops(crip_fwd_1, x1)

            # --- Peak memory ---
            mem_crip = measure_peak_memory(lambda: crip_model(x128), device)

            # --- Total latency ---
            lat1_mean, lat1_std = measure_latency(crip_fwd_1, WARMUP_ITERS,
                                                   TIMING_ITERS_LATENCY, device)
            lat128_mean, lat128_std = measure_latency(crip_fwd_128, WARMUP_ITERS // 2,
                                                       TIMING_ITERS_BATCH, device)

            # --- Per-component breakdown ---
            layer_paths = list(plans.keys())
            src_outputs_container: Dict = {}

            def feat_extract_only():
                nonlocal src_outputs_container
                out: Dict[str, Dict[int, torch.Tensor]] = {p: {} for p in layer_paths}
                collectors = []
                for sid in src_ids_sorted[:K]:
                    collector = LayerOutputCollector(src_subset[sid], layer_paths)
                    collector.install()
                    collectors.append((sid, collector))
                for sid, collector in collectors:
                    collector.clear()
                    _ = src_subset[sid](x1)
                    for p in layer_paths:
                        if p in collector.outputs:
                            out[p][sid] = collector.outputs[p].detach()
                for _, collector in collectors:
                    collector.remove()
                src_outputs_container = out

            feat_mean, feat_std = measure_latency(feat_extract_only, WARMUP_ITERS,
                                                   TIMING_ITERS_LATENCY, device)

            feat_extract_only()  # populate cache
            src_cache = src_outputs_container

            def inject_only():
                patches = []
                try:
                    for layer_path, plan in plans.items():
                        module = get_module_by_path(target_model, layer_path)
                        orig = module.forward
                        patches.append((module, orig))
                        layer_src = src_cache.get(layer_path, {})

                        def make_patched(orig_fwd, lp, src_out):
                            def patched_forward(*args, **kwargs):
                                tgt_out = orig_fwd(*args, **kwargs)
                                if not torch.is_tensor(tgt_out) or tgt_out.dim() < 2:
                                    return tgt_out
                                return crip_model._apply_plan(tgt_out, lp, src_out)
                            return patched_forward

                        module.forward = make_patched(orig, plan, layer_src)
                    _ = target_model(x1)
                finally:
                    for module, orig in reversed(patches):
                        module.forward = orig

            inject_mean, inject_std = measure_latency(inject_only, WARMUP_ITERS,
                                                       TIMING_ITERS_LATENCY, device)

            rows.append({
                "dataset": dataset, "seed": seed, "target_client": tid,
                "method": "CRIP", "K": K,
                "latency_ms_mean": lat1_mean, "latency_ms_std": lat1_std,
                "batch_latency_bs128_ms_mean": lat128_mean,
                "batch_latency_bs128_ms_std": lat128_std,
                "gflops": gflops_crip,
                "peak_memory_mb": mem_crip,
                "feat_extract_ms_mean": feat_mean, "feat_extract_ms_std": feat_std,
                "inject_ms_mean": inject_mean, "inject_ms_std": inject_std,
            })

            print(
                f"[Bench] {dataset} seed={seed} target={tid} K={K} "
                f"total={lat1_mean:.1f}±{lat1_std:.1f}ms "
                f"feat={feat_mean:.1f}±{feat_std:.1f}ms "
                f"inject={inject_mean:.1f}±{inject_std:.1f}ms "
                f"gflops={gflops_crip:.2f} "
                f"mem={mem_crip:.0f}MB "
                f"overhead={lat1_mean / max(rows[-K]['latency_ms_mean'], 1e-6):.1f}x"
            )

    return rows


# ---------------------------------------------------------------------------
#  Aggregation & output
# ---------------------------------------------------------------------------

METRICS = ["latency_ms_mean", "batch_latency_bs128_ms_mean", "gflops",
           "peak_memory_mb", "feat_extract_ms_mean", "inject_ms_mean"]


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def aggregate_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str, int], List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        groups[(str(r["dataset"]), str(r["method"]), int(r["K"]))].append(r)

    out: List[Dict[str, object]] = []
    for (ds, method, K), group in sorted(groups.items()):
        item: Dict[str, object] = {"dataset": ds, "method": method,
                                   "K": K, "n_units": len(group)}
        for metric in METRICS:
            vals = np.array([float(r[metric]) for r in group
                             if not np.isnan(float(r[metric]))])
            if len(vals):
                item[f"mean_{metric}"] = float(vals.mean())
                item[f"std_{metric}"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            else:
                item[f"mean_{metric}"] = float("nan")
                item[f"std_{metric}"] = float("nan")
        out.append(item)
    return out


def _fmt(rows, key_mean, key_std, decimals=1):
    """Format mean ± std for LaTeX. Omits std when it is zero (deterministic quantities)."""
    m = float(rows.get(key_mean, float("nan")))
    s = float(rows.get(key_std, float("nan")))
    if np.isnan(m):
        return "---"
    if s < 1e-9:
        return f"${m:.{decimals}f}$"
    return f"${m:.{decimals}f} \\pm {s:.{decimals}f}$"


def latex_main_table(rows: List[Dict[str, object]]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Inference overhead of CRIP compared to the single-model "
        "baseline (mean $\\pm$ std over targets and seeds).  "
        "Latency is measured with batch size 1 using GPU event timing; "
        "FLOPs are counted over the full forward pass.}",
        "\\label{tab:inference_overhead}",
        "\\begin{tabular}{llrrrc}",
        "\\toprule",
        "Dataset & Method & Latency (ms) & FLOPs (G) & Peak Mem. (MB) & Overhead \\\\",
        "\\midrule",
    ]
    baseline_lat: Dict[str, float] = {}
    for r in rows:
        if r["method"] == "Baseline":
            baseline_lat[str(r["dataset"])] = float(r["mean_latency_ms_mean"])

    for r in rows:
        ds = str(r["dataset"])
        method, K = str(r["method"]), int(r["K"])
        label = f"{method} ($K$={K})" if method == "CRIP" else method
        lat = _fmt(r, "mean_latency_ms_mean", "std_latency_ms_mean")
        flops = _fmt(r, "mean_gflops", "std_gflops", decimals=2)
        mem_val = float(r.get("mean_peak_memory_mb", float("nan")))
        mem = f"${mem_val:.0f}$" if not np.isnan(mem_val) else "---"
        base = baseline_lat.get(ds, 1.0)
        oh = float(r["mean_latency_ms_mean"]) / max(base, 1e-6) if base > 0 else 0
        oh_str = f"${oh:.1f}\\times$"
        lines.append(f"    {ds} & {label} & {lat} & {flops} & {mem} & {oh_str} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def latex_breakdown_table(rows: List[Dict[str, object]]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Per-component latency breakdown of CRIP inference "
        "(batch size 1, ms).  ``Feat.~Extract'' is the cumulative time "
        "of $K$ source-model forward passes; ``Inject'' is the target "
        "forward pass with residual injection.  ``FLOPs'' measured over "
        "the full CRIP forward pass (source + target).}",
        "\\label{tab:inference_breakdown}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Dataset & $K$ & Feat. Extract (ms) & Inject (ms) & FLOPs (G) \\\\",
        "\\midrule",
    ]
    for r in rows:
        if str(r["method"]) != "CRIP":
            continue
        ds, K = str(r["dataset"]), int(r["K"])
        feat = _fmt(r, "mean_feat_extract_ms_mean", "std_feat_extract_ms_mean")
        inj = _fmt(r, "mean_inject_ms_mean", "std_inject_ms_mean")
        flops = _fmt(r, "mean_gflops", "std_gflops", decimals=2)
        lines.append(f"    {ds} & {K} & {feat} & {inj} & {flops} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="CRIP inference overhead benchmark.")
    ap.add_argument("--datasets", type=str, default="pacs,officehome")
    ap.add_argument("--seeds", type=str, default="42")
    ap.add_argument("--ckpt_root", type=str, default="./multiseed_results/checkpoints")
    ap.add_argument("--out_dir", type=str, default="./inference_overhead_results")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size_latency", type=int, default=1)
    ap.add_argument("--batch_size_batch", type=int, default=128)
    ap.add_argument("--inject_layers", type=str, default="layer4.1.conv2")
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--calibrate_batches", type=int, default=4)
    args = ap.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inject_layers = [x.strip() for x in args.inject_layers.split(",") if x.strip()]
    all_rows: List[Dict[str, object]] = []

    for ds in parse_csv_list(args.datasets):
        for seed in parse_int_list(args.seeds):
            ckpt_dir = os.path.join(args.ckpt_root, ds, f"seed_{seed}")
            if not os.path.isdir(ckpt_dir):
                print(f"[Skip] missing checkpoint dir: {ckpt_dir}")
                continue
            print(f"\n{'='*60}\n[Bench] dataset={ds} seed={seed}\n{'='*60}")
            rows = run_benchmark(
                dataset=ds, seed=seed, ckpt_dir=ckpt_dir, device=device,
                batch_size_latency=args.batch_size_latency,
                batch_size_batch=args.batch_size_batch,
                calibrate_batches=args.calibrate_batches,
                inject_layers=inject_layers, alpha=args.alpha,
            )
            all_rows.extend(rows)

    write_csv(out_dir / "inference_overhead_raw.csv", all_rows)

    agg = aggregate_rows(all_rows)
    write_csv(out_dir / "inference_overhead_aggregate.csv", agg)

    (out_dir / "inference_overhead_table.tex").write_text(
        latex_main_table(agg), encoding="utf-8")
    (out_dir / "inference_breakdown_table.tex").write_text(
        latex_breakdown_table(agg), encoding="utf-8")

    meta = {k: str(v) for k, v in vars(args).items()}
    with (out_dir / "inference_overhead_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[Saved] {out_dir / 'inference_overhead_raw.csv'}")
    print(f"[Saved] {out_dir / 'inference_overhead_aggregate.csv'}")
    print(f"[Saved] {out_dir / 'inference_overhead_table.tex'}")
    print(f"[Saved] {out_dir / 'inference_breakdown_table.tex'}")


if __name__ == "__main__":
    main()
