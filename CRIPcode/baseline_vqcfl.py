import argparse
import copy
import csv
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from baseline_fedpft import build_data, eval_checkpoint, get_xy, parse_client_domain_map
from model.resnet18 import get_resnet18
from utils.reproducibility import set_global_seed


class VectorQuantizer(nn.Module):
    """VQNet core: maps continuous features to discrete dictionary vectors."""

    def __init__(self, num_codewords: int, feature_dim: int, beta: float = 0.25):
        super().__init__()
        self.num_codewords = int(num_codewords)
        self.feature_dim = int(feature_dim)
        self.beta = float(beta)
        self.codebook = nn.Embedding(self.num_codewords, self.feature_dim)
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.02)

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        z = features.float()
        codebook = self.codebook.weight.float()
        distances = (
            z.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * z @ codebook.t()
            + codebook.pow(2).sum(dim=1).unsqueeze(0)
        )
        indices = distances.argmin(dim=1)
        quantized = self.codebook(indices)
        recon_loss = F.mse_loss(z, quantized)
        quant_loss = F.mse_loss(z, quantized.detach())
        dictionary_loss = F.mse_loss(z.detach(), quantized)
        quantized_st = z + (quantized - z).detach()
        return quantized_st, indices, {
            "recon": recon_loss,
            "quant": quant_loss,
            "dictionary": dictionary_loss,
        }


class ResNet18VQModel(nn.Module):
    def __init__(self, num_classes: int, num_codewords: int, vq_beta: float, pretrained: bool, feature_fusion: str = "mean"):
        super().__init__()
        if feature_fusion not in {"mean", "sum", "quantized"}:
            raise ValueError(f"Unsupported feature_fusion={feature_fusion}")
        self.feature_fusion = feature_fusion
        base = get_resnet18(num_classes=num_classes, in_channels=3, pretrained=pretrained)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.gap = base.gap
        self.quantizer = VectorQuantizer(num_codewords=num_codewords, feature_dim=512, beta=vq_beta)
        self.fc = base.fc

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.gap(x)
        return torch.flatten(x, 1)

    def fuse_features(self, z: torch.Tensor, z_q: torch.Tensor, use_quantized: bool) -> torch.Tensor:
        if not use_quantized:
            return z
        if self.feature_fusion == "sum":
            return z + z_q
        if self.feature_fusion == "quantized":
            return z_q
        return 0.5 * (z + z_q)

    def forward(self, x: torch.Tensor, use_quantized: bool = True) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        z = self.features(x)
        z_q, indices, vq_losses = self.quantizer(z)
        logits = self.fc(self.fuse_features(z, z_q, use_quantized))
        return logits, indices, vq_losses

    def load_resnet_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        own = self.state_dict()
        compatible = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
        own.update(compatible)
        self.load_state_dict(own)


def codebook_tensor(model: ResNet18VQModel) -> torch.Tensor:
    return model.quantizer.codebook.weight.detach()


def build_shared_initial_models(
    num_clients: int,
    num_classes: int,
    num_codewords: int,
    vq_beta: float,
    feature_fusion: str,
    device: torch.device,
) -> List[ResNet18VQModel]:
    base_model = ResNet18VQModel(num_classes, num_codewords, vq_beta, pretrained=True, feature_fusion=feature_fusion).to(device)
    base_state = copy.deepcopy(base_model.state_dict())
    models = []
    for _ in range(num_clients):
        model = ResNet18VQModel(num_classes, num_codewords, vq_beta, pretrained=False, feature_fusion=feature_fusion).to(device)
        model.load_state_dict(copy.deepcopy(base_state))
        models.append(model)
    return models


def load_client_model(
    ckpt_dir: str,
    client_id: int,
    num_classes: int,
    num_codewords: int,
    vq_beta: float,
    feature_fusion: str,
    device: torch.device,
) -> ResNet18VQModel:
    model = ResNet18VQModel(num_classes, num_codewords, vq_beta, pretrained=True, feature_fusion=feature_fusion)
    ckpt_path = os.path.join(ckpt_dir, f"client_{client_id}.pth")
    if os.path.exists(ckpt_path):
        model.load_resnet_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        print(f"[Warn] checkpoint missing for client {client_id}: {ckpt_path}; using shared ImageNet init.")
    return model.to(device)


def anchor_loss(model: ResNet18VQModel, global_anchors: Optional[torch.Tensor], delta: float) -> torch.Tensor:
    if global_anchors is None:
        return torch.zeros((), device=codebook_tensor(model).device)
    squared = (model.quantizer.codebook.weight - global_anchors.to(model.quantizer.codebook.weight.device)).pow(2).sum(dim=1)
    return torch.relu(squared - float(delta)).sum()


def train_local(
    base_model: ResNet18VQModel,
    loader: DataLoader,
    device: torch.device,
    seed: int,
    local_epochs: int,
    lr: float,
    lr_decay: float,
    round_idx: int,
    weight_decay: float,
    vq_loss_weight: float,
    vq_loss_decay: float,
    quant_loss_gamma: float,
    dictionary_loss_zeta: float,
    anchor_loss_weight: float,
    anchor_loss_decay: float,
    anchor_delta: float,
    global_anchors: Optional[torch.Tensor],
    train_head_only: bool,
) -> ResNet18VQModel:
    set_global_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    model.train()
    if train_head_only:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.") or name.startswith("quantizer.")

    params = [p for p in model.parameters() if p.requires_grad]
    round_lr = lr * (lr_decay ** round_idx)
    round_vq_weight = vq_loss_weight * (vq_loss_decay ** (round_idx / 2.0))
    round_anchor_weight = anchor_loss_weight * (anchor_loss_decay ** (round_idx / 2.0))
    opt = torch.optim.SGD(params, lr=round_lr, momentum=0.9, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    for _ in range(local_epochs):
        for batch in loader:
            x, y = get_xy(batch)
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits, _, vq_losses = model(x, use_quantized=True)
            vq_loss = (
                vq_losses["recon"]
                + quant_loss_gamma * vq_losses["quant"]
                + dictionary_loss_zeta * vq_losses["dictionary"]
            )
            loss = criterion(logits, y) + round_vq_weight * vq_loss
            if round_anchor_weight > 0:
                loss = loss + round_anchor_weight * anchor_loss(model, global_anchors, anchor_delta)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def code_usage_histogram(
    model: ResNet18VQModel,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
) -> np.ndarray:
    model.eval().to(device)
    counts = torch.zeros(model.quantizer.num_codewords, dtype=torch.float64)
    for batch_idx, batch in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        x, _ = get_xy(batch)
        _, indices, _ = model(x.to(device), use_quantized=True)
        counts += torch.bincount(indices.cpu(), minlength=model.quantizer.num_codewords).double()
    counts /= max(float(counts.sum()), 1.0)
    return counts.numpy()


def codebook_cosine_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    left_n = F.normalize(left.float().cpu(), dim=1)
    right_n = F.normalize(right.float().cpu(), dim=1)
    return float(1.0 - (left_n * right_n).sum(dim=1).mean().item())


def pairwise_codebook_distances(models: List[ResNet18VQModel]) -> np.ndarray:
    n = len(models)
    distances = np.zeros((n, n), dtype=np.float64)
    codebooks = [codebook_tensor(model) for model in models]
    for i in range(n):
        for j in range(i + 1, n):
            d = codebook_cosine_distance(codebooks[i], codebooks[j])
            distances[i, j] = distances[j, i] = d
    return distances


def average_linkage_distance(left: List[int], right: List[int], distances: np.ndarray) -> float:
    vals = [distances[i, j] for i in left for j in right]
    return float(np.mean(vals))


def cluster_clients_upgma(models: List[ResNet18VQModel], num_clusters: int) -> np.ndarray:
    n = len(models)
    target = min(max(int(num_clusters), 1), n)
    clusters: List[List[int]] = [[i] for i in range(n)]
    distances = pairwise_codebook_distances(models)
    while len(clusters) > target:
        best_i, best_j, best_d = 0, 1, float("inf")
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = average_linkage_distance(clusters[i], clusters[j], distances)
                if d < best_d:
                    best_i, best_j, best_d = i, j, d
        merged = clusters[best_i] + clusters[best_j]
        clusters = [c for idx, c in enumerate(clusters) if idx not in {best_i, best_j}]
        clusters.append(sorted(merged))

    assignments = np.zeros(n, dtype=np.int64)
    for cid, members in enumerate(sorted(clusters, key=lambda xs: min(xs))):
        for idx in members:
            assignments[idx] = cid
    return assignments


def average_state_dicts(models: List[ResNet18VQModel], weights: List[float]) -> Dict[str, torch.Tensor]:
    total = float(sum(weights))
    norm_weights = [w / total for w in weights]
    states = [m.state_dict() for m in models]
    avg = {}
    for key in states[0].keys():
        value = states[0][key]
        if torch.is_floating_point(value):
            merged = torch.zeros_like(value)
            for state, weight in zip(states, norm_weights):
                merged += state[key].to(merged.device) * weight
            avg[key] = merged
        else:
            avg[key] = value.clone()
    return avg


def instantiate_from_state(
    state: Dict[str, torch.Tensor],
    num_classes: int,
    num_codewords: int,
    vq_beta: float,
    feature_fusion: str,
    device: torch.device,
) -> ResNet18VQModel:
    model = ResNet18VQModel(num_classes, num_codewords, vq_beta, pretrained=False, feature_fusion=feature_fusion).to(device)
    model.load_state_dict(state)
    return model


def weighted_global_anchors(
    local_models: List[ResNet18VQModel],
    previous: Optional[torch.Tensor],
    momentum: float,
) -> torch.Tensor:
    anchors = None
    weight = 1.0 / max(len(local_models), 1)
    for model in local_models:
        cb = codebook_tensor(model).cpu()
        anchors = cb * weight if anchors is None else anchors + cb * weight
    if previous is not None:
        anchors = momentum * previous.cpu() + (1.0 - momentum) * anchors
    return anchors


def apply_global_anchor_alignment(
    cluster_models: Dict[int, ResNet18VQModel],
    global_anchors: torch.Tensor,
    alpha: float,
) -> None:
    if alpha <= 0:
        return
    for model in cluster_models.values():
        cb = model.quantizer.codebook.weight.data
        model.quantizer.codebook.weight.data = (1.0 - alpha) * cb + alpha * global_anchors.to(cb.device)


def flattened_classifier(model: ResNet18VQModel) -> torch.Tensor:
    return torch.cat([model.fc.weight.detach().cpu().reshape(-1), model.fc.bias.detach().cpu().reshape(-1)])


def personalized_classifier_adjustment(
    cluster_models: Dict[int, ResNet18VQModel],
    normalize_weights: bool,
) -> None:
    if len(cluster_models) <= 1:
        return
    cluster_ids = sorted(cluster_models)
    reps = torch.stack([F.normalize(flattened_classifier(cluster_models[cid]), dim=0) for cid in cluster_ids], dim=0)
    weights = reps @ reps.t()
    if normalize_weights:
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        weights = weights / denom
    fc_weights = torch.stack([cluster_models[cid].fc.weight.detach().cpu() for cid in cluster_ids], dim=0)
    fc_biases = torch.stack([cluster_models[cid].fc.bias.detach().cpu() for cid in cluster_ids], dim=0)
    mixed_w = torch.einsum("ij,jab->iab", weights, fc_weights)
    mixed_b = torch.einsum("ij,jb->ib", weights, fc_biases)

    for i, cid in enumerate(cluster_ids):
        model = cluster_models[cid]
        model.fc.weight.data = mixed_w[i].to(model.fc.weight.device)
        model.fc.bias.data = mixed_b[i].to(model.fc.bias.device)


@torch.no_grad()
def eval_model(model: ResNet18VQModel, loader: DataLoader, device: torch.device) -> float:
    model.eval().to(device)
    correct, total = 0, 0
    for batch in loader:
        x, y = get_xy(batch)
        logits, _, _ = model(x.to(device), use_quantized=True)
        pred = logits.argmax(dim=1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def eval_round_metrics(
    round_id: int,
    cluster_models: Dict[int, ResNet18VQModel],
    client_cluster: np.ndarray,
    domains: List[str],
    test_loaders: List[DataLoader],
    device: torch.device,
) -> List[Dict[str, object]]:
    rows = []
    for idx, (domain, loader) in enumerate(zip(domains, test_loaders)):
        cluster_id = int(client_cluster[idx])
        acc = eval_model(cluster_models[cluster_id], loader, device)
        rows.append({
            "round": int(round_id),
            "domain": domain,
            "cluster_id": cluster_id,
            "acc": float(acc),
        })
    overall = float(sum(float(row["acc"]) for row in rows) / max(len(rows), 1))
    rows.append({
        "round": int(round_id),
        "domain": "OVERALL",
        "cluster_id": -1,
        "acc": overall,
    })
    return rows


def run_vqcfl(args: argparse.Namespace) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    set_global_seed(args.seed)
    device = torch.device(args.device)
    client_ids, _ = parse_client_domain_map(args.client_domain_map)
    domains, train_loaders, test_loaders, base_loaders = build_data(args)
    sample_counts = [len(loader.dataset) for loader in train_loaders]

    if args.init_from_ckpt:
        initial_models = [
            load_client_model(args.ckpt_dir, client_id, args.num_classes, args.num_codewords, args.vq_beta, args.feature_fusion, device)
            for client_id in client_ids
        ]
    else:
        initial_models = build_shared_initial_models(
            len(client_ids), args.num_classes, args.num_codewords, args.vq_beta, args.feature_fusion, device
        )

    cluster_models: Dict[int, ResNet18VQModel] = {0: copy.deepcopy(initial_models[0]).to(device)}
    client_cluster = np.zeros(len(client_ids), dtype=np.int64)
    global_anchors = codebook_tensor(cluster_models[0]).detach().cpu().clone()
    round_history = []
    round_metrics: List[Dict[str, object]] = []

    for round_idx in range(args.rounds):
        local_models: List[ResNet18VQModel] = []
        for idx, loader in enumerate(train_loaders):
            cluster_id = int(client_cluster[idx])
            base_model = cluster_models.get(cluster_id, cluster_models[0])
            local_model = train_local(
                base_model,
                loader,
                device=device,
                seed=args.seed + round_idx * 1000 + idx,
                local_epochs=args.local_epochs,
                lr=args.local_lr,
                lr_decay=args.lr_decay,
                round_idx=round_idx,
                weight_decay=args.weight_decay,
                vq_loss_weight=args.vq_loss_weight,
                vq_loss_decay=args.vq_loss_decay,
                quant_loss_gamma=args.quant_loss_gamma,
                dictionary_loss_zeta=args.dictionary_loss_zeta,
                anchor_loss_weight=args.anchor_loss_weight,
                anchor_loss_decay=args.anchor_loss_decay,
                anchor_delta=args.anchor_delta,
                global_anchors=global_anchors,
                train_head_only=args.train_head_only,
            )
            local_models.append(local_model)

        if round_idx == 0 or (round_idx + 1) % args.cluster_interval == 0:
            client_cluster = cluster_clients_upgma(local_models, args.num_clusters)
        global_anchors = weighted_global_anchors(
            local_models,
            previous=global_anchors,
            momentum=args.anchor_momentum,
        )

        next_cluster_models: Dict[int, ResNet18VQModel] = {}
        for cluster_id in sorted(set(int(x) for x in client_cluster)):
            members = [idx for idx, c in enumerate(client_cluster) if int(c) == cluster_id]
            state = average_state_dicts([local_models[idx] for idx in members], [sample_counts[idx] for idx in members])
            next_cluster_models[cluster_id] = instantiate_from_state(
                state,
                num_classes=args.num_classes,
                num_codewords=args.num_codewords,
                vq_beta=args.vq_beta,
                feature_fusion=args.feature_fusion,
                device=device,
            )

        apply_global_anchor_alignment(next_cluster_models, global_anchors, args.anchor_align_alpha)
        personalized_classifier_adjustment(
            next_cluster_models,
            normalize_weights=args.normalize_classifier_weights,
        )
        cluster_models = next_cluster_models

        clusters = {
            str(cid): [domains[i] for i, c in enumerate(client_cluster) if int(c) == cid]
            for cid in sorted(set(client_cluster))
        }
        round_history.append({"round": round_idx + 1, "clusters": clusters})
        print(f"[VQCFL] round={round_idx + 1}/{args.rounds} clusters={clusters}")
        if args.eval_interval > 0 and ((round_idx + 1) % args.eval_interval == 0 or (round_idx + 1) == args.rounds):
            metrics = eval_round_metrics(round_idx + 1, cluster_models, client_cluster, domains, test_loaders, device)
            round_metrics.extend(metrics)
            overall = [row for row in metrics if row["domain"] == "OVERALL"][0]
            print(f"[VQCFL][Eval] round={round_idx + 1} overall={float(overall['acc']):.4f}")

    results = []
    for idx, (target_id, domain, loader, base_loader) in enumerate(zip(client_ids, domains, test_loaders, base_loaders)):
        cluster_id = int(client_cluster[idx])
        acc_vqcfl = eval_model(cluster_models[cluster_id], loader, device)
        acc_base = eval_checkpoint(args.ckpt_dir, target_id, args.num_classes, base_loader, device)
        if acc_base is None:
            acc_base = 0.0
        results.append({
            "method": "VQCFL",
            "seed": int(args.seed),
            "target_id": int(target_id),
            "domain": domain,
            "split": args.split,
            "match_mode": "vqcfl",
            "topk": 0,
            "alpha": float(args.anchor_align_alpha),
            "align_mean_std": False,
            "inject_layers": "",
            "planned_bn_layers": 0,
            "acc_base": float(acc_base),
            "acc_fused": float(acc_vqcfl),
            "delta": float(acc_vqcfl - acc_base),
            "rounds": int(args.rounds),
            "local_epochs": int(args.local_epochs),
            "num_clusters": int(args.num_clusters),
            "num_codewords": int(args.num_codewords),
            "cluster_id": cluster_id,
        })
        print(f"[VQCFL] domain={domain} cluster={cluster_id} base={acc_base:.4f} vqcfl={acc_vqcfl:.4f} delta={acc_vqcfl-acc_base:+.4f}")

    meta = {
        "dataset": args.dataset,
        "method": "VQCFL",
        "seed": int(args.seed),
        "ckpt_dir": args.ckpt_dir,
        "init_from_ckpt": bool(args.init_from_ckpt),
        "rounds": int(args.rounds),
        "local_epochs": int(args.local_epochs),
        "num_clusters": int(args.num_clusters),
        "num_codewords": int(args.num_codewords),
        "feature_fusion": args.feature_fusion,
        "cluster_interval": int(args.cluster_interval),
        "vq_beta": float(args.vq_beta),
        "vq_loss_weight": float(args.vq_loss_weight),
        "vq_loss_decay": float(args.vq_loss_decay),
        "quant_loss_gamma": float(args.quant_loss_gamma),
        "dictionary_loss_zeta": float(args.dictionary_loss_zeta),
        "anchor_loss_weight": float(args.anchor_loss_weight),
        "anchor_loss_decay": float(args.anchor_loss_decay),
        "anchor_delta": float(args.anchor_delta),
        "anchor_momentum": float(args.anchor_momentum),
        "anchor_align_alpha": float(args.anchor_align_alpha),
        "normalize_classifier_weights": bool(args.normalize_classifier_weights),
        "round_history": round_history,
        "round_metrics": round_metrics,
    }
    return results, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["domainnet", "pacs", "officehome"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--domainnet_root", type=str, default="D:/code/DomainNet")
    ap.add_argument("--pacs_root", type=str, default="D:/code/PACS/Train val splits and h5py files pre-read")
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--client_domain_map", type=str, required=True)
    ap.add_argument("--ckpt_dir", type=str, default="")
    ap.add_argument("--k_shot", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--local_lr", type=float, default=1e-3)
    ap.add_argument("--lr_decay", type=float, default=0.99)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_clusters", type=int, default=2)
    ap.add_argument("--num_codewords", type=int, default=16)
    ap.add_argument("--feature_fusion", type=str, default="mean", choices=["mean", "sum", "quantized"])
    ap.add_argument("--cluster_interval", type=int, default=5)
    ap.add_argument("--vq_beta", type=float, default=0.25)
    ap.add_argument("--vq_loss_weight", type=float, default=1.0)
    ap.add_argument("--vq_loss_decay", type=float, default=0.99)
    ap.add_argument("--quant_loss_gamma", type=float, default=1.0)
    ap.add_argument("--dictionary_loss_zeta", type=float, default=1.0)
    ap.add_argument("--anchor_loss_weight", type=float, default=0.1)
    ap.add_argument("--anchor_loss_decay", type=float, default=0.99)
    ap.add_argument("--anchor_delta", type=float, default=0.1)
    ap.add_argument("--anchor_momentum", type=float, default=0.0)
    ap.add_argument("--anchor_align_alpha", type=float, default=1.0)
    ap.add_argument("--normalize_classifier_weights", action="store_true")
    ap.add_argument("--eval_interval", type=int, default=0, help="evaluate and log test accuracy every N rounds; 0 disables per-round eval")
    ap.add_argument("--train_head_only", action="store_true")
    ap.add_argument("--init_from_ckpt", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--out_dir", type=str, default="./vqcfl_results")
    ap.add_argument("--out_name", type=str, default="vqcfl_results")
    args = ap.parse_args()

    results, meta = run_vqcfl(args)
    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, f"{args.out_name}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({**meta, "results": results}, f, indent=2, ensure_ascii=False)
    out_csv = os.path.join(args.out_dir, f"{args.out_name}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    if meta.get("round_metrics"):
        round_csv = os.path.join(args.out_dir, f"{args.out_name}_round_metrics.csv")
        with open(round_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["round", "domain", "cluster_id", "acc"])
            writer.writeheader()
            writer.writerows(meta["round_metrics"])
        print(f"[Saved] {round_csv}")
    print(f"[Saved] {out_json}")
    print(f"[Saved] {out_csv}")


if __name__ == "__main__":
    main()
