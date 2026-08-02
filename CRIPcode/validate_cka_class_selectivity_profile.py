import argparse
import csv
import json
import os
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader, Subset

from baseline_fedpft import (
    get_xy,
    image_transform,
    limit_k_shot_per_class,
    parse_client_domain_map,
    plain_image_transform,
    tensor_image_transform,
)
from data.DomainNet_Dataset import DomainNetDataset
from data.OfficeHome_HF_Dataset import OfficeHomeDomainDataset
from data.PACS_HDF5_Dataset import PACSH5DomainDataset
from model.resnet18 import get_resnet18
from utils.reproducibility import seed_worker, set_global_seed
from validate_cka_semantic_assumption import cka_similarity_matrix, collect_layer_features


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


def parse_csv_list(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_int_list(text: str) -> List[int]:
    return [int(item) for item in parse_csv_list(text)]


def make_loader(dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )


def split_for_dataset(args: argparse.Namespace, dataset: str) -> str:
    if args.heldout_source == "train_minus_kshot":
        return "train"
    if dataset == "domainnet":
        return args.domainnet_split
    if dataset == "pacs":
        return args.pacs_split
    if dataset == "officehome":
        return args.officehome_split
    raise ValueError(dataset)


def build_domain_dataset(args: argparse.Namespace, dataset: str, domain: str):
    split = split_for_dataset(args, dataset)
    if dataset == "domainnet":
        return DomainNetDataset(
            root=args.domainnet_root,
            domains=[domain],
            split=split,
            transform=plain_image_transform(),
            num_classes=NUM_CLASSES[dataset],
        )
    if dataset == "pacs":
        return PACSH5DomainDataset(
            args.pacs_root,
            [domain],
            split=split,
            transform=tensor_image_transform(),
            label_offset=-1,
        )
    if dataset == "officehome":
        return OfficeHomeDomainDataset([domain], split=split, transform=image_transform())
    raise ValueError(dataset)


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


def dataset_labels(dataset) -> Dict[int, List[int]]:
    by_class: Dict[int, List[int]] = defaultdict(list)
    for idx in range(len(dataset)):
        _, y = get_xy(dataset[idx])
        by_class[int(y)].append(int(idx))
    return by_class


def heldout_pool_indices(dataset, k_shot: int, seed: int, client_pos: int) -> List[int]:
    all_indices = list(range(len(dataset)))
    if k_shot <= 0:
        return all_indices
    train_indices = set(limit_k_shot_per_class(dataset, all_indices, k_shot, seed + client_pos))
    return [idx for idx in all_indices if idx not in train_indices]


def split_cka_profile_indices(
    dataset,
    cka_per_class: int,
    profile_per_class: int,
    min_profile_per_class: int,
    seed: int,
) -> Tuple[List[int], List[int], List[Dict[str, object]]]:
    rng = np.random.default_rng(seed)
    cka_indices: List[int] = []
    profile_indices: List[int] = []
    rows: List[Dict[str, object]] = []
    for label, idxs in sorted(dataset_labels(dataset).items()):
        idxs = [int(i) for i in idxs]
        rng.shuffle(idxs)
        n_avail = len(idxs)
        if n_avail < min_profile_per_class:
            rows.append({
                "class_label": int(label),
                "available": int(n_avail),
                "cka_count": 0,
                "profile_count": 0,
                "used": False,
                "reason": "insufficient_profile_samples",
            })
            continue
        cka_count = min(int(cka_per_class), max(0, n_avail - int(min_profile_per_class)))
        profile_count = min(int(profile_per_class), n_avail - cka_count)
        if profile_count < min_profile_per_class:
            rows.append({
                "class_label": int(label),
                "available": int(n_avail),
                "cka_count": int(cka_count),
                "profile_count": int(profile_count),
                "used": False,
                "reason": "profile_below_min_after_split",
            })
            continue
        cka_indices.extend(idxs[:cka_count])
        profile_indices.extend(idxs[cka_count: cka_count + profile_count])
        rows.append({
            "class_label": int(label),
            "available": int(n_avail),
            "cka_count": int(cka_count),
            "profile_count": int(profile_count),
            "used": True,
            "reason": "",
        })
    rng.shuffle(cka_indices)
    rng.shuffle(profile_indices)
    if not cka_indices:
        raise RuntimeError("CKA split is empty; lower --min_profile_per_class or use a larger held-out split.")
    if not profile_indices:
        raise RuntimeError("Profile split is empty; lower --min_profile_per_class or use a larger held-out split.")
    return cka_indices, profile_indices, rows


@torch.no_grad()
def collect_inputs_and_labels(dataset, indices: Sequence[int], batch_size: int, num_workers: int) -> Tuple[List[torch.Tensor], torch.Tensor]:
    loader = make_loader(Subset(dataset, list(indices)), batch_size=batch_size, num_workers=num_workers)
    inputs: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    for batch in loader:
        x, y = get_xy(batch)
        inputs.append(x.detach().cpu())
        labels.append(y.detach().cpu().long())
    return inputs, torch.cat(labels, dim=0)


def class_selectivity_profiles(
    feats: torch.Tensor,
    labels: torch.Tensor,
    valid_classes: Sequence[int],
) -> torch.Tensor:
    if feats.dim() != 4:
        raise ValueError(f"Expected [N,C,H,W], got {tuple(feats.shape)}")
    activations = feats.float().mean(dim=(2, 3))
    profiles = []
    for label in valid_classes:
        idx = (labels == int(label)).nonzero(as_tuple=False).view(-1)
        if int(idx.numel()) == 0:
            raise RuntimeError(f"Class {label} missing in profile labels.")
        profiles.append(activations[idx].mean(dim=0))
    return torch.stack(profiles, dim=1).contiguous()


def pearson_matrix(profile_t: torch.Tensor, profile_s: torch.Tensor, eps: float) -> torch.Tensor:
    x = profile_t.float()
    y = profile_s.float()
    x = x - x.mean(dim=1, keepdim=True)
    y = y - y.mean(dim=1, keepdim=True)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(eps)
    y = y / y.norm(dim=1, keepdim=True).clamp_min(eps)
    return (x @ y.t()).clamp(-1.0, 1.0).cpu()


def rank_profiles(profile: torch.Tensor) -> torch.Tensor:
    ranks = stats.rankdata(profile.detach().cpu().numpy(), axis=1, method="average")
    return torch.from_numpy(ranks).float()


def profile_similarity_matrices(profile_t: torch.Tensor, profile_s: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    pearson = pearson_matrix(profile_t, profile_s, eps)
    spearman = pearson_matrix(rank_profiles(profile_t), rank_profiles(profile_s), eps)
    return pearson, spearman


def bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    seed: int,
    sample_size: int,
    mode: str,
) -> Tuple[float, float]:
    if n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    if sample_size > 0 and len(x) > sample_size:
        idx = rng.choice(len(x), size=int(sample_size), replace=False)
        x = x[idx]
        y = y[idx]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), size=len(x))
        if mode == "spearman":
            val = stats.spearmanr(x[idx], y[idx]).statistic
        else:
            val = stats.pearsonr(x[idx], y[idx]).statistic
        if np.isfinite(val):
            vals.append(float(val))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def safe_wilcoxon(x: np.ndarray, y: np.ndarray, alternative: str) -> float:
    diff = x - y
    if np.allclose(diff, 0):
        return 1.0
    try:
        return float(stats.wilcoxon(x, y, alternative=alternative).pvalue)
    except ValueError:
        return float("nan")


def summarize_similarity(
    cka: torch.Tensor,
    sim: torch.Tensor,
    random_repeats: int,
    seed: int,
) -> Dict[str, float]:
    x = cka.flatten().numpy().astype("float64")
    y = sim.flatten().numpy().astype("float64")
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    spearman = stats.spearmanr(x, y)
    pearson = stats.pearsonr(x, y)

    top_idx = cka.argmax(dim=1)
    bottom_idx = cka.argmin(dim=1)
    channels = torch.arange(cka.shape[0])
    top_s = sim[channels, top_idx].numpy().astype("float64")
    bottom_s = sim[channels, bottom_idx].numpy().astype("float64")
    rng = np.random.default_rng(seed)
    random_idx = rng.integers(0, cka.shape[1], size=(cka.shape[0], int(random_repeats)))
    channel_idx = np.arange(cka.shape[0])[:, None]
    random_s = sim.numpy()[channel_idx, random_idx].mean(axis=1).astype("float64")

    return {
        "outer_spearman_rho": float(spearman.statistic),
        "outer_spearman_p": float(spearman.pvalue),
        "outer_pearson_r": float(pearson.statistic),
        "outer_pearson_p": float(pearson.pvalue),
        "top_profile_mean": float(np.mean(top_s)),
        "random_profile_mean": float(np.mean(random_s)),
        "bottom_profile_mean": float(np.mean(bottom_s)),
        "top_minus_random_mean": float(np.mean(top_s - random_s)),
        "top_minus_bottom_mean": float(np.mean(top_s - bottom_s)),
        "random_minus_bottom_mean": float(np.mean(random_s - bottom_s)),
        "top_vs_random_p": safe_wilcoxon(top_s, random_s, alternative="greater"),
        "top_vs_bottom_p": safe_wilcoxon(top_s, bottom_s, alternative="greater"),
        "random_vs_bottom_p": safe_wilcoxon(random_s, bottom_s, alternative="greater"),
    }


def sample_pairs(
    dataset: str,
    seed: int,
    target_domain: str,
    source_domain: str,
    layer: str,
    cka: torch.Tensor,
    pearson_sim: torch.Tensor,
    spearman_sim: torch.Tensor,
    max_pairs: int,
    rng_seed: int,
) -> List[Dict[str, object]]:
    if max_pairs <= 0:
        return []
    rng = np.random.default_rng(rng_seed)
    total = int(cka.numel())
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
            "profile_pearson": float(pearson_sim[ti, sj].item()),
            "profile_spearman": float(spearman_sim[ti, sj].item()),
        })
    return rows


def safe_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def save_full_matrices(
    out_dir: str,
    dataset: str,
    seed: int,
    target_domain: str,
    source_domain: str,
    layer: str,
    cka: torch.Tensor,
    pearson_sim: torch.Tensor,
    spearman_sim: torch.Tensor,
) -> str:
    matrix_dir = os.path.join(out_dir, "full_matrices", dataset, f"seed_{seed}")
    os.makedirs(matrix_dir, exist_ok=True)
    filename = (
        f"{safe_slug(dataset)}_seed{seed}_"
        f"target_{safe_slug(target_domain)}_"
        f"source_{safe_slug(source_domain)}_"
        f"{safe_slug(layer)}.npz"
    )
    path = os.path.join(matrix_dir, filename)
    np.savez_compressed(
        path,
        cka=cka.detach().cpu().numpy().astype("float32"),
        profile_pearson=pearson_sim.detach().cpu().numpy().astype("float32"),
        profile_spearman=spearman_sim.detach().cpu().numpy().astype("float32"),
        dataset=np.array(dataset),
        seed=np.array(seed),
        target_domain=np.array(target_domain),
        source_domain=np.array(source_domain),
        layer=np.array(layer),
    )
    return path


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_markdown(rows: List[Dict[str, object]]) -> str:
    lines = [
        "| Group | n | Pearson outer r | Spearman outer rho | Top Pearson | Random Pearson | Bottom Pearson | Top-Random | Top-Bottom |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_dataset: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    for dataset, group in sorted(by_dataset.items()):
        pr = np.array([float(r["pearson_outer_pearson_r"]) for r in group])
        sr = np.array([float(r["pearson_outer_spearman_rho"]) for r in group])
        top = np.array([float(r["pearson_top_profile_mean"]) for r in group])
        rand = np.array([float(r["pearson_random_profile_mean"]) for r in group])
        bottom = np.array([float(r["pearson_bottom_profile_mean"]) for r in group])
        lines.append(
            f"| {dataset} | {len(group)} | {pr.mean():.4f} +/- {pr.std(ddof=1):.4f} | "
            f"{sr.mean():.4f} +/- {sr.std(ddof=1):.4f} | "
            f"{top.mean():.4f} | {rand.mean():.4f} | {bottom.mean():.4f} | "
            f"{(top-rand).mean():.4f} | {(top-bottom).mean():.4f} |"
        )
    all_pr = np.array([float(r["pearson_outer_pearson_r"]) for r in rows])
    all_sr = np.array([float(r["pearson_outer_spearman_rho"]) for r in rows])
    all_top = np.array([float(r["pearson_top_profile_mean"]) for r in rows])
    all_rand = np.array([float(r["pearson_random_profile_mean"]) for r in rows])
    all_bottom = np.array([float(r["pearson_bottom_profile_mean"]) for r in rows])
    lines.extend([
        "",
        f"Overall Pearson-profile outer r: {all_pr.mean():.4f} +/- {all_pr.std(ddof=1):.4f}",
        f"Overall Pearson-profile outer Spearman rho: {all_sr.mean():.4f} +/- {all_sr.std(ddof=1):.4f}",
        f"Overall Top/Random/Bottom Pearson profile similarity: {all_top.mean():.4f} / {all_rand.mean():.4f} / {all_bottom.mean():.4f}",
        f"One-sample t-test Top-Random > 0: p={stats.ttest_1samp(all_top - all_rand, 0.0, alternative='greater').pvalue:.6g}",
        f"One-sample t-test Top-Bottom > 0: p={stats.ttest_1samp(all_top - all_bottom, 0.0, alternative='greater').pvalue:.6g}",
        f"Sign test Top-Random > 0: {int((all_top > all_rand).sum())}/{len(rows)}, p={stats.binomtest(int((all_top > all_rand).sum()), len(rows), 0.5, alternative='greater').pvalue:.6g}",
        f"Sign test Top-Bottom > 0: {int((all_top > all_bottom).sum())}/{len(rows)}, p={stats.binomtest(int((all_top > all_bottom).sum()), len(rows), 0.5, alternative='greater').pvalue:.6g}",
    ])
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> None:
    set_global_seed(args.seed_base)
    device = torch.device(args.device)
    cka_device = torch.device(args.cka_device if args.cka_device else args.device)
    datasets = parse_csv_list(args.datasets)
    seeds = parse_int_list(args.seeds)
    layers = parse_csv_list(args.layers)
    summary_rows: List[Dict[str, object]] = []
    count_rows: List[Dict[str, object]] = []
    sampled_rows: List[Dict[str, object]] = []

    for dataset in datasets:
        client_ids, domains = parse_client_domain_map(DOMAIN_MAPS[dataset])
        for seed in seeds:
            ckpt_dir = os.path.join(args.output_root, "checkpoints", dataset, f"seed_{seed}")
            models = load_client_models(ckpt_dir, client_ids, NUM_CLASSES[dataset], device)
            print(f"[ProfileAssumption] dataset={dataset} seed={seed} domains={domains}")
            for target_pos, target_domain in enumerate(domains):
                target_dataset = build_domain_dataset(args, dataset, target_domain)
                if args.heldout_source == "train_minus_kshot":
                    candidate_indices = heldout_pool_indices(target_dataset, args.k_shot, seed, target_pos)
                    sampling_dataset = Subset(target_dataset, candidate_indices)
                else:
                    sampling_dataset = target_dataset
                cka_idx, profile_idx, split_rows = split_cka_profile_indices(
                    sampling_dataset,
                    cka_per_class=args.cka_per_class,
                    profile_per_class=args.profile_per_class,
                    min_profile_per_class=args.min_profile_per_class,
                    seed=args.seed_base + seed * 13 + target_pos,
                )
                for row in split_rows:
                    row.update({
                        "dataset": dataset,
                        "seed": int(seed),
                        "target_domain": target_domain,
                    })
                    count_rows.append(row)

                cka_inputs, cka_labels = collect_inputs_and_labels(sampling_dataset, cka_idx, args.batch_size, args.num_workers)
                profile_inputs, profile_labels = collect_inputs_and_labels(sampling_dataset, profile_idx, args.batch_size, args.num_workers)
                valid_profile_classes = sorted(int(r["class_label"]) for r in split_rows if r["used"])
                target_id = client_ids[target_pos]

                for layer in layers:
                    feats_cka: Dict[int, torch.Tensor] = {}
                    feats_profile: Dict[int, torch.Tensor] = {}
                    for client_id in client_ids:
                        feats_cka[client_id] = collect_layer_features(
                            models[client_id],
                            cka_inputs,
                            layer,
                            device=device,
                            spatial_size=args.cka_spatial_size,
                        )
                        feats_profile[client_id] = collect_layer_features(
                            models[client_id],
                            profile_inputs,
                            layer,
                            device=device,
                            spatial_size=args.profile_spatial_size,
                        )
                    target_cka = feats_cka[target_id]
                    target_profile = class_selectivity_profiles(feats_profile[target_id], profile_labels, valid_profile_classes)

                    for source_pos, source_domain in enumerate(domains):
                        if source_pos == target_pos:
                            continue
                        source_id = client_ids[source_pos]
                        cka = cka_similarity_matrix(
                            target_cka,
                            feats_cka[source_id],
                            device=cka_device,
                            block_rows=args.block_rows,
                            block_cols=args.block_cols,
                        )
                        source_profile = class_selectivity_profiles(feats_profile[source_id], profile_labels, valid_profile_classes)
                        pearson_sim, spearman_sim = profile_similarity_matrices(target_profile, source_profile, eps=args.eps)

                        pearson_stats = summarize_similarity(
                            cka,
                            pearson_sim,
                            random_repeats=args.random_repeats,
                            seed=args.seed_base + seed * 1000 + target_pos * 100 + source_pos,
                        )
                        spearman_stats = summarize_similarity(
                            cka,
                            spearman_sim,
                            random_repeats=args.random_repeats,
                            seed=args.seed_base + seed * 1000 + target_pos * 100 + source_pos + 17,
                        )
                        row = {
                            "dataset": dataset,
                            "seed": int(seed),
                            "target_domain": target_domain,
                            "source_domain": source_domain,
                            "layer": layer,
                            "cka_samples": int(cka_labels.numel()),
                            "profile_samples": int(profile_labels.numel()),
                            "valid_profile_classes": int(len(valid_profile_classes)),
                            "num_channel_pairs": int(cka.numel()),
                        }
                        for key, value in pearson_stats.items():
                            row[f"pearson_{key}"] = value
                        for key, value in spearman_stats.items():
                            row[f"spearman_{key}"] = value
                        if args.save_full_matrices:
                            row["full_matrix_path"] = save_full_matrices(
                                args.out_dir,
                                dataset,
                                seed,
                                target_domain,
                                source_domain,
                                layer,
                                cka,
                                pearson_sim,
                                spearman_sim,
                            )
                        if args.bootstrap > 0:
                            x = cka.flatten().numpy().astype("float64")
                            y = pearson_sim.flatten().numpy().astype("float64")
                            ci = bootstrap_ci(
                                x,
                                y,
                                n_boot=args.bootstrap,
                                seed=args.seed_base + seed * 1000 + target_pos * 100 + source_pos,
                                sample_size=args.bootstrap_sample_size,
                                mode="spearman",
                            )
                            row["pearson_outer_spearman_ci_low"] = ci[0]
                            row["pearson_outer_spearman_ci_high"] = ci[1]
                        summary_rows.append(row)
                        sampled_rows.extend(sample_pairs(
                            dataset,
                            seed,
                            target_domain,
                            source_domain,
                            layer,
                            cka,
                            pearson_sim,
                            spearman_sim,
                            max_pairs=args.sample_pairs_per_unit,
                            rng_seed=args.seed_base + seed * 1000 + target_pos * 100 + source_pos,
                        ))
                        print(
                            f"[ProfileAssumption] {dataset} seed={seed} {target_domain}->{source_domain} "
                            f"{layer}: outer_r={row['pearson_outer_pearson_r']:.4f} "
                            f"outer_rho={row['pearson_outer_spearman_rho']:.4f} "
                            f"top/rand/bottom={row['pearson_top_profile_mean']:.4f}/"
                            f"{row['pearson_random_profile_mean']:.4f}/{row['pearson_bottom_profile_mean']:.4f}"
                        )
                    del feats_cka, feats_profile

    os.makedirs(args.out_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, "summary_by_pair.csv"), summary_rows)
    write_csv(os.path.join(args.out_dir, "class_split_counts.csv"), count_rows)
    write_csv(os.path.join(args.out_dir, "channel_pairs_sampled.csv"), sampled_rows)
    with open(os.path.join(args.out_dir, "summary_overall.md"), "w", encoding="utf-8") as f:
        f.write(aggregate_markdown(summary_rows))
    with open(os.path.join(args.out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    print(f"[Saved] {os.path.join(args.out_dir, 'summary_by_pair.csv')}")
    print(f"[Saved] {os.path.join(args.out_dir, 'class_split_counts.csv')}")
    print(f"[Saved] {os.path.join(args.out_dir, 'channel_pairs_sampled.csv')}")
    print(f"[Saved] {os.path.join(args.out_dir, 'summary_overall.md')}")
    if args.save_full_matrices:
        print(f"[Saved] {os.path.join(args.out_dir, 'full_matrices')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=str, default="domainnet,pacs,officehome")
    ap.add_argument("--seeds", type=str, default="42,123,456")
    ap.add_argument("--layers", type=str, default="layer4.1.conv2")
    ap.add_argument("--output_root", type=str, default="./multiseed_results")
    ap.add_argument("--out_dir", type=str, default="./class_selectivity_profile_validation")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cka_device", type=str, default="")
    ap.add_argument("--domainnet_root", type=str, default="D:/code/DomainNet")
    ap.add_argument("--pacs_root", type=str, default="D:/code/PACS/Train val splits and h5py files pre-read")
    ap.add_argument("--domainnet_split", type=str, default="test")
    ap.add_argument("--pacs_split", type=str, default="test")
    ap.add_argument("--officehome_split", type=str, default="val")
    ap.add_argument("--heldout_source", type=str, default="train_minus_kshot", choices=["train_minus_kshot", "eval_split"])
    ap.add_argument("--k_shot", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--cka_per_class", type=int, default=4)
    ap.add_argument("--profile_per_class", type=int, default=8)
    ap.add_argument("--min_profile_per_class", type=int, default=4)
    ap.add_argument("--cka_spatial_size", type=int, default=4)
    ap.add_argument("--profile_spatial_size", type=int, default=1)
    ap.add_argument("--block_rows", type=int, default=64)
    ap.add_argument("--block_cols", type=int, default=64)
    ap.add_argument("--random_repeats", type=int, default=100)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--bootstrap_sample_size", type=int, default=20000)
    ap.add_argument("--sample_pairs_per_unit", type=int, default=1000)
    ap.add_argument("--save_full_matrices", action="store_true")
    ap.add_argument("--seed_base", type=int, default=20260707)
    ap.add_argument("--eps", type=float, default=1e-8)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
