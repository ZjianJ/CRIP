import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from baseline_fedpft import build_data, get_xy, parse_client_domain_map
from model.resnet18 import get_resnet18
from utils.reproducibility import set_global_seed


DOMAIN_MAPS = {
    "domainnet": "0:clipart,1:infograph,2:painting,3:quickdraw,4:real,5:sketch",
    "pacs": "0:art_painting,1:cartoon,2:photo,3:sketch",
    "officehome": "0:Art,1:Clipart,2:Product,3:Real World",
}

NUM_CLASSES = {
    "domainnet": 10,
    "pacs": 7,
    "officehome": 65,
}


@dataclass
class PairSummary:
    dataset: str
    seed: int
    target_domain: str
    source_domain: str
    layer: str
    num_channel_pairs: int
    num_samples: int
    num_valid_classes: int
    spearman_rho: float
    spearman_p: float
    pearson_r: float
    pearson_p: float
    spearman_ci_low: float
    spearman_ci_high: float
    top1_d_sem_mean: float
    random_d_sem_mean: float
    bottom1_d_sem_mean: float
    top_vs_random_p: float
    top_vs_bottom_p: float


def parse_csv_list(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_int_list(text: str) -> List[int]:
    return [int(item) for item in parse_csv_list(text)]


def make_dataset_args(args: argparse.Namespace, dataset: str, seed: int) -> argparse.Namespace:
    ns = argparse.Namespace(**vars(args))
    ns.dataset = dataset
    ns.seed = seed
    ns.num_classes = NUM_CLASSES[dataset]
    ns.client_domain_map = DOMAIN_MAPS[dataset]
    if dataset == "domainnet":
        ns.split = args.domainnet_split
    elif dataset == "pacs":
        ns.split = args.pacs_split
    else:
        ns.split = args.officehome_split
    return ns


def get_module_by_path(model: nn.Module, path: str) -> nn.Module:
    modules = dict(model.named_modules())
    if path not in modules:
        raise KeyError(f"Layer {path!r} not found. Available examples: {list(modules)[:10]}")
    return modules[path]


def load_client_models(ckpt_dir: str, client_ids: Sequence[int], num_classes: int, device: torch.device) -> Dict[int, nn.Module]:
    models = {}
    for client_id in client_ids:
        ckpt_path = os.path.join(ckpt_dir, f"client_{client_id}.pth")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(ckpt_path)
        model = get_resnet18(num_classes=num_classes, in_channels=3).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()
        models[int(client_id)] = model
    return models


@torch.no_grad()
def collect_inputs_and_labels(loader: Iterable, max_samples: int) -> Tuple[List[torch.Tensor], torch.Tensor]:
    batches: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    seen = 0
    for batch in loader:
        x, y = get_xy(batch)
        remain = int(max_samples) - seen
        if remain <= 0:
            break
        take = min(int(x.shape[0]), remain)
        batches.append(x[:take].detach().cpu())
        labels.append(y[:take].detach().cpu().long())
        seen += take
    if not batches:
        raise RuntimeError("Calibration loader produced no samples.")
    return batches, torch.cat(labels, dim=0)


@torch.no_grad()
def collect_layer_features(
    model: nn.Module,
    cached_inputs: Sequence[torch.Tensor],
    layer: str,
    device: torch.device,
    spatial_size: int,
) -> torch.Tensor:
    outputs: List[torch.Tensor] = []
    module = get_module_by_path(model, layer)

    def hook(_module, _inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        outputs.append(output.detach().cpu().float())

    handle = module.register_forward_hook(hook)
    try:
        for x_cpu in cached_inputs:
            _ = model(x_cpu.to(device, non_blocking=True))
    finally:
        handle.remove()
    feats = torch.cat(outputs, dim=0)
    if feats.dim() != 4:
        raise ValueError(f"Expected conv features [N,C,H,W], got {tuple(feats.shape)} from {layer}")
    if spatial_size > 0:
        feats = F.adaptive_avg_pool2d(feats, (spatial_size, spatial_size))
    return feats.contiguous()


def channel_gram_flat(feats: torch.Tensor, device: torch.device) -> torch.Tensor:
    if feats.dim() != 4:
        raise ValueError(f"Expected [N,C,H,W], got {tuple(feats.shape)}")
    n, c, h, w = feats.shape
    x = feats.permute(1, 0, 2, 3).contiguous().view(c, n, h * w).to(device=device, dtype=torch.float32)
    x = x - x.mean(dim=1, keepdim=True)
    gram = torch.bmm(x, x.transpose(1, 2))
    return gram.view(c, n * n)


def cka_similarity_matrix(
    feats_t: torch.Tensor,
    feats_s: torch.Tensor,
    device: torch.device,
    block_rows: int,
    block_cols: int,
) -> torch.Tensor:
    kt = channel_gram_flat(feats_t, device)
    ks = channel_gram_flat(feats_s, device)
    ct, _ = kt.shape
    cs, _ = ks.shape
    nt = (kt * kt).sum(dim=1).clamp_min(1e-12).sqrt().cpu()
    ns = (ks * ks).sum(dim=1).clamp_min(1e-12).sqrt().cpu()
    out = torch.empty((ct, cs), dtype=torch.float32)
    for i0 in range(0, ct, block_rows):
        i1 = min(ct, i0 + block_rows)
        row_blocks = []
        kt_blk = kt[i0:i1]
        for j0 in range(0, cs, block_cols):
            j1 = min(cs, j0 + block_cols)
            row_blocks.append((kt_blk @ ks[j0:j1].t()).cpu())
        hsic = torch.cat(row_blocks, dim=1)
        denom = (nt[i0:i1].unsqueeze(1) * ns.unsqueeze(0)).clamp_min(1e-12)
        out[i0:i1] = hsic / denom
    return out


def normalized_class_prototypes(
    feats: torch.Tensor,
    labels: torch.Tensor,
    min_samples_per_class: int,
    eps: float,
) -> Tuple[torch.Tensor, List[int]]:
    n, c, h, w = feats.shape
    flat = feats.view(n, c, h * w)
    protos = []
    valid_classes = []
    for label in sorted(int(x) for x in labels.unique().tolist()):
        idx = (labels == label).nonzero(as_tuple=False).view(-1)
        if int(idx.numel()) < min_samples_per_class:
            continue
        proto = flat[idx].mean(dim=0)
        proto = proto / proto.norm(dim=1, keepdim=True).clamp_min(eps)
        protos.append(proto)
        valid_classes.append(label)
    if not protos:
        raise RuntimeError("No valid classes for semantic prototypes.")
    return torch.stack(protos, dim=0).float(), valid_classes


def semantic_discrepancy_matrix(
    feats_t: torch.Tensor,
    feats_s: torch.Tensor,
    labels: torch.Tensor,
    min_samples_per_class: int,
    eps: float,
) -> Tuple[torch.Tensor, int]:
    proto_t, valid_t = normalized_class_prototypes(feats_t, labels, min_samples_per_class, eps)
    proto_s, valid_s = normalized_class_prototypes(feats_s, labels, min_samples_per_class, eps)
    valid = sorted(set(valid_t).intersection(valid_s))
    if not valid:
        raise RuntimeError("No overlapping valid classes for semantic prototypes.")
    idx_t = [valid_t.index(y) for y in valid]
    idx_s = [valid_s.index(y) for y in valid]
    proto_t = proto_t[idx_t]
    proto_s = proto_s[idx_s]

    dist = None
    for y in range(len(valid)):
        a = proto_t[y]
        b = proto_s[y]
        d = (
            a.pow(2).sum(dim=1, keepdim=True)
            + b.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * (a @ b.t())
        )
        dist = d if dist is None else dist + d
    return (dist / float(len(valid))).clamp_min(0.0).float(), len(valid)


def bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    seed: int,
    sample_size: int,
) -> Tuple[float, float]:
    if n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    if sample_size > 0 and len(x) > sample_size:
        base_idx = rng.choice(len(x), size=int(sample_size), replace=False)
        x = x[base_idx]
        y = y[base_idx]
    vals = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rho = stats.spearmanr(x[idx], y[idx]).statistic
        if np.isfinite(rho):
            vals.append(float(rho))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summarize_pair(
    dataset: str,
    seed: int,
    target_domain: str,
    source_domain: str,
    layer: str,
    cka: torch.Tensor,
    d_sem: torch.Tensor,
    num_samples: int,
    num_valid_classes: int,
    bootstrap: int,
    bootstrap_sample_size: int,
    rng_seed: int,
) -> PairSummary:
    x = cka.flatten().numpy().astype("float64")
    d = d_sem.flatten().numpy().astype("float64")
    y = -d
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    spearman = stats.spearmanr(x, y)
    pearson = stats.pearsonr(x, y)
    ci_low, ci_high = bootstrap_spearman_ci(x, y, bootstrap, rng_seed, bootstrap_sample_size)

    top_idx = cka.argmax(dim=1)
    bottom_idx = cka.argmin(dim=1)
    channels = torch.arange(cka.shape[0])
    top_d = d_sem[channels, top_idx].numpy()
    bottom_d = d_sem[channels, bottom_idx].numpy()
    rng = np.random.default_rng(rng_seed + 17)
    random_idx = rng.integers(0, cka.shape[1], size=cka.shape[0])
    random_d = d_sem[channels, torch.from_numpy(random_idx)].numpy()
    top_vs_random = stats.wilcoxon(top_d, random_d, alternative="less")
    top_vs_bottom = stats.wilcoxon(top_d, bottom_d, alternative="less")

    return PairSummary(
        dataset=dataset,
        seed=int(seed),
        target_domain=target_domain,
        source_domain=source_domain,
        layer=layer,
        num_channel_pairs=int(len(x)),
        num_samples=int(num_samples),
        num_valid_classes=int(num_valid_classes),
        spearman_rho=float(spearman.statistic),
        spearman_p=float(spearman.pvalue),
        pearson_r=float(pearson.statistic),
        pearson_p=float(pearson.pvalue),
        spearman_ci_low=ci_low,
        spearman_ci_high=ci_high,
        top1_d_sem_mean=float(np.mean(top_d)),
        random_d_sem_mean=float(np.mean(random_d)),
        bottom1_d_sem_mean=float(np.mean(bottom_d)),
        top_vs_random_p=float(top_vs_random.pvalue),
        top_vs_bottom_p=float(top_vs_bottom.pvalue),
    )


def sample_channel_pairs(
    dataset: str,
    seed: int,
    target_domain: str,
    source_domain: str,
    layer: str,
    cka: torch.Tensor,
    d_sem: torch.Tensor,
    max_pairs: int,
    rng_seed: int,
) -> List[Dict[str, object]]:
    total = int(cka.numel())
    if max_pairs <= 0:
        return []
    rng = np.random.default_rng(rng_seed)
    take = min(int(max_pairs), total)
    flat_idx = rng.choice(total, size=take, replace=False)
    rows = []
    cs = cka.shape[1]
    for idx in flat_idx:
        ti = int(idx // cs)
        sj = int(idx % cs)
        rows.append({
            "dataset": dataset,
            "seed": int(seed),
            "target_domain": target_domain,
            "source_domain": source_domain,
            "layer": layer,
            "target_channel": ti,
            "source_channel": sj,
            "cka": float(cka[ti, sj].item()),
            "d_sem": float(d_sem[ti, sj].item()),
            "neg_d_sem": float(-d_sem[ti, sj].item()),
        })
    return rows


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_markdown(summary_rows: List[Dict[str, object]]) -> str:
    lines = [
        "| Group | n | Spearman rho | Pearson r | rho 95% CI | Top Dsem | Random Dsem | Bottom Dsem |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in summary_rows:
        grouped.setdefault(f"{row['dataset']}/{row['layer']}", []).append(row)
    for group, rows in sorted(grouped.items()):
        rho = np.array([float(r["spearman_rho"]) for r in rows])
        pear = np.array([float(r["pearson_r"]) for r in rows])
        ci_low = np.array([float(r["spearman_ci_low"]) for r in rows])
        ci_high = np.array([float(r["spearman_ci_high"]) for r in rows])
        top = np.array([float(r["top1_d_sem_mean"]) for r in rows])
        rand = np.array([float(r["random_d_sem_mean"]) for r in rows])
        bottom = np.array([float(r["bottom1_d_sem_mean"]) for r in rows])
        lines.append(
            f"| {group} | {len(rows)} | {rho.mean():.4f} +/- {rho.std(ddof=1):.4f} | "
            f"{pear.mean():.4f} +/- {pear.std(ddof=1):.4f} | "
            f"[{ci_low.mean():.4f}, {ci_high.mean():.4f}] | "
            f"{top.mean():.4f} | {rand.mean():.4f} | {bottom.mean():.4f} |"
        )
    rho_all = np.array([float(r["spearman_rho"]) for r in summary_rows])
    pear_all = np.array([float(r["pearson_r"]) for r in summary_rows])
    ttest = stats.ttest_1samp(rho_all, popmean=0.0, alternative="greater")
    sign = stats.binomtest(int((rho_all > 0).sum()), len(rho_all), 0.5, alternative="greater")
    lines.extend([
        "",
        f"Overall Spearman rho: {rho_all.mean():.4f} +/- {rho_all.std(ddof=1):.4f}",
        f"Overall Pearson r: {pear_all.mean():.4f} +/- {pear_all.std(ddof=1):.4f}",
        f"One-sample t-test rho > 0: p={float(ttest.pvalue):.6g}",
        f"Sign test rho > 0: {int((rho_all > 0).sum())}/{len(rho_all)}, p={float(sign.pvalue):.6g}",
    ])
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> None:
    set_global_seed(args.seed_base)
    device = torch.device(args.device)
    cka_device = torch.device(args.cka_device if args.cka_device else args.device)
    datasets = parse_csv_list(args.datasets)
    seeds = parse_int_list(args.seeds)
    layers = parse_csv_list(args.layers)
    all_summary: List[Dict[str, object]] = []
    all_samples: List[Dict[str, object]] = []

    for dataset in datasets:
        for seed in seeds:
            ds_args = make_dataset_args(args, dataset, seed)
            client_ids, domains = parse_client_domain_map(ds_args.client_domain_map)
            domains, train_loaders, _, _ = build_data(ds_args)
            ckpt_dir = os.path.join(args.output_root, "checkpoints", dataset, f"seed_{seed}")
            models = load_client_models(ckpt_dir, client_ids, ds_args.num_classes, device)
            print(f"[Assumption] dataset={dataset} seed={seed} domains={domains}")

            for target_idx, target_domain in enumerate(domains):
                cached_inputs, labels = collect_inputs_and_labels(train_loaders[target_idx], args.max_samples)
                target_id = client_ids[target_idx]
                for layer in layers:
                    feats_by_client: Dict[int, torch.Tensor] = {}
                    for client_id in client_ids:
                        feats_by_client[client_id] = collect_layer_features(
                            models[client_id],
                            cached_inputs,
                            layer,
                            device=device,
                            spatial_size=args.spatial_size,
                        )
                    target_feats = feats_by_client[target_id]
                    for source_idx, source_domain in enumerate(domains):
                        if source_idx == target_idx:
                            continue
                        source_id = client_ids[source_idx]
                        source_feats = feats_by_client[source_id]
                        cka = cka_similarity_matrix(
                            target_feats,
                            source_feats,
                            device=cka_device,
                            block_rows=args.block_rows,
                            block_cols=args.block_cols,
                        )
                        d_sem, num_valid_classes = semantic_discrepancy_matrix(
                            target_feats,
                            source_feats,
                            labels,
                            min_samples_per_class=args.min_samples_per_class,
                            eps=args.eps,
                        )
                        summary = summarize_pair(
                            dataset,
                            seed,
                            target_domain,
                            source_domain,
                            layer,
                            cka,
                            d_sem,
                            num_samples=int(labels.numel()),
                            num_valid_classes=num_valid_classes,
                            bootstrap=args.bootstrap,
                            bootstrap_sample_size=args.bootstrap_sample_size,
                            rng_seed=args.seed_base + seed + target_idx * 100 + source_idx,
                        )
                        row = summary.__dict__
                        all_summary.append(row)
                        print(
                            f"[Assumption] {dataset} seed={seed} {target_domain}->{source_domain} "
                            f"{layer}: rho={summary.spearman_rho:.4f} r={summary.pearson_r:.4f} "
                            f"top={summary.top1_d_sem_mean:.4f} random={summary.random_d_sem_mean:.4f}"
                        )
                        all_samples.extend(sample_channel_pairs(
                            dataset,
                            seed,
                            target_domain,
                            source_domain,
                            layer,
                            cka,
                            d_sem,
                            max_pairs=args.sample_pairs_per_unit,
                            rng_seed=args.seed_base + seed + target_idx * 100 + source_idx,
                        ))
                del feats_by_client

    os.makedirs(args.out_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, "summary_by_pair.csv"), all_summary)
    write_csv(os.path.join(args.out_dir, "channel_pairs_sampled.csv"), all_samples)
    with open(os.path.join(args.out_dir, "summary_overall.md"), "w", encoding="utf-8") as f:
        f.write(aggregate_markdown(all_summary))
    with open(os.path.join(args.out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    print(f"[Saved] {os.path.join(args.out_dir, 'summary_by_pair.csv')}")
    print(f"[Saved] {os.path.join(args.out_dir, 'channel_pairs_sampled.csv')}")
    print(f"[Saved] {os.path.join(args.out_dir, 'summary_overall.md')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=str, default="domainnet,pacs,officehome")
    ap.add_argument("--seeds", type=str, default="42,123,456")
    ap.add_argument("--layers", type=str, default="layer4.1.conv2")
    ap.add_argument("--output_root", type=str, default="./multiseed_results")
    ap.add_argument("--out_dir", type=str, default="./assumption_validation")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cka_device", type=str, default="")
    ap.add_argument("--domainnet_root", type=str, default="D:/code/DomainNet")
    ap.add_argument("--pacs_root", type=str, default="D:/code/PACS/Train val splits and h5py files pre-read")
    ap.add_argument("--domainnet_split", type=str, default="test")
    ap.add_argument("--pacs_split", type=str, default="test")
    ap.add_argument("--officehome_split", type=str, default="val")
    ap.add_argument("--k_shot", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=256)
    ap.add_argument("--spatial_size", type=int, default=4)
    ap.add_argument("--min_samples_per_class", type=int, default=1)
    ap.add_argument("--block_rows", type=int, default=64)
    ap.add_argument("--block_cols", type=int, default=64)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--bootstrap_sample_size", type=int, default=20000)
    ap.add_argument("--sample_pairs_per_unit", type=int, default=2000)
    ap.add_argument("--seed_base", type=int, default=20260702)
    ap.add_argument("--eps", type=float, default=1e-6)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
