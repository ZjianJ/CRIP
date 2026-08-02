import argparse
import copy
import csv
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from baseline_fedpft import build_data, eval_checkpoint, get_xy, parse_client_domain_map
from model.resnet18 import get_resnet18
from utils.reproducibility import set_global_seed


class ResNet18Encoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        base = get_resnet18(num_classes=1000, in_channels=3, pretrained=pretrained)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.gap = base.gap
        self.feature_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

    def load_resnet_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        own = self.state_dict()
        compatible = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
        own.update(compatible)
        self.load_state_dict(own)


class FDRLModel(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        self.shared = ResNet18Encoder(pretrained=pretrained)
        self.private = ResNet18Encoder(pretrained=pretrained)
        self.classifier = nn.Linear(self.shared.feature_dim + self.private.feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shared_features = self.shared(x)
        private_features = self.private(x)
        logits = self.classifier(torch.cat([shared_features, private_features], dim=1))
        return logits, shared_features, private_features

    def load_resnet_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.shared.load_resnet_state_dict(state_dict)
        self.private.load_resnet_state_dict(state_dict)
        if "fc.weight" in state_dict and "fc.bias" in state_dict:
            old_w = state_dict["fc.weight"]
            old_b = state_dict["fc.bias"]
            if old_w.shape[0] == self.classifier.weight.shape[0] and old_w.shape[1] == self.shared.feature_dim:
                with torch.no_grad():
                    self.classifier.weight[:, : self.shared.feature_dim].copy_(0.5 * old_w)
                    self.classifier.weight[:, self.shared.feature_dim :].copy_(0.5 * old_w)
                    self.classifier.bias.copy_(old_b)


def build_initial_client_models(
    num_clients: int,
    num_classes: int,
    device: torch.device,
    pretrained: bool,
) -> List[FDRLModel]:
    models = []
    for _ in range(num_clients):
        models.append(FDRLModel(num_classes=num_classes, pretrained=pretrained).to(device))
    return models


def load_client_model(
    ckpt_dir: str,
    client_id: int,
    num_classes: int,
    device: torch.device,
) -> FDRLModel:
    model = FDRLModel(num_classes=num_classes, pretrained=True)
    ckpt_path = os.path.join(ckpt_dir, f"client_{client_id}.pth")
    if os.path.exists(ckpt_path):
        model.load_resnet_state_dict(torch.load(ckpt_path, map_location="cpu"))
    else:
        print(f"[Warn] checkpoint missing for client {client_id}: {ckpt_path}; using shared ImageNet init.")
    return model.to(device)


def shared_state(model: FDRLModel) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.shared.state_dict().items()}


def load_shared_state(model: FDRLModel, state: Dict[str, torch.Tensor], device: torch.device) -> None:
    model.shared.load_state_dict({k: v.to(device) for k, v in state.items()})


def weighted_average_shared_states(
    models: List[FDRLModel],
    weights: List[int],
    selected_indices: Optional[List[int]] = None,
    weighting: str = "uniform",
) -> Dict[str, torch.Tensor]:
    if selected_indices is None:
        selected_indices = list(range(len(models)))
    if not selected_indices:
        raise ValueError("selected_indices must not be empty")
    if weighting not in {"uniform", "samples"}:
        raise ValueError(f"Unsupported weighting={weighting}")
    selected_weights = [1 for _ in selected_indices] if weighting == "uniform" else [weights[i] for i in selected_indices]
    total = float(sum(selected_weights))
    avg: Dict[str, torch.Tensor] = {}
    for idx, weight in zip(selected_indices, selected_weights):
        model = models[idx]
        state = shared_state(model)
        ratio = float(weight) / max(total, 1.0)
        for key, value in state.items():
            if not torch.is_floating_point(value):
                if key not in avg:
                    avg[key] = value.clone()
                continue
            if key not in avg:
                avg[key] = value * ratio
            else:
                avg[key] += value * ratio
    return avg


def representation_similarity(shared_features: torch.Tensor, private_features: torch.Tensor) -> torch.Tensor:
    return (shared_features * private_features).sum(dim=1).abs().mean()


def model_similarity(shared: nn.Module, private: nn.Module, sigma: float) -> torch.Tensor:
    sims = []
    sigma = max(float(sigma), 1e-12)
    for (_, p_shared), (_, p_private) in zip(shared.named_parameters(), private.named_parameters()):
        if p_shared.shape != p_private.shape:
            continue
        mean_sq = (p_shared - p_private).pow(2).mean()
        sims.append(torch.exp(-mean_sq / (2.0 * sigma * sigma)))
    if not sims:
        return torch.zeros((), device=next(shared.parameters()).device)
    return torch.stack(sims).mean()


def choose_clients(num_clients: int, participation_rate: float, seed: int) -> List[int]:
    if participation_rate >= 1.0:
        return list(range(num_clients))
    count = max(1, int(math.ceil(float(participation_rate) * num_clients)))
    count = min(count, num_clients)
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(num_clients, generator=generator)[:count].tolist()


def train_local(
    model: FDRLModel,
    loader: DataLoader,
    device: torch.device,
    seed: int,
    local_epochs: int,
    lr: float,
    lr_decay: float,
    round_idx: int,
    weight_decay: float,
    alpha_model: float,
    beta_rep: float,
    model_sigma: float,
    train_classifier_only: bool,
) -> None:
    set_global_seed(seed)
    model.to(device)
    model.train()
    for param in model.parameters():
        param.requires_grad = True
    if train_classifier_only:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("classifier.")

    params = [p for p in model.parameters() if p.requires_grad]
    round_lr = lr * (lr_decay ** round_idx)
    optimizer = torch.optim.SGD(params, lr=round_lr, momentum=0.9, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    for _ in range(local_epochs):
        for batch in loader:
            x, y = get_xy(batch)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, shared_features, private_features = model(x)
            loss_cls = criterion(logits, y)
            loss_model = model_similarity(model.shared, model.private, model_sigma)
            loss_rep = representation_similarity(shared_features, private_features)
            loss = loss_cls + float(alpha_model) * loss_model + float(beta_rep) * loss_rep
            loss.backward()
            optimizer.step()


@torch.no_grad()
def eval_model(model: FDRLModel, loader: DataLoader, device: torch.device) -> float:
    model.eval().to(device)
    correct, total = 0, 0
    for batch in loader:
        x, y = get_xy(batch)
        pred = model(x.to(device))[0].argmax(dim=1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def eval_round_metrics(
    round_id: int,
    models: List[FDRLModel],
    domains: List[str],
    test_loaders: List[DataLoader],
    device: torch.device,
) -> List[Dict[str, object]]:
    rows = []
    for domain, model, loader in zip(domains, models, test_loaders):
        acc = eval_model(model, loader, device)
        rows.append({
            "round": int(round_id),
            "domain": domain,
            "acc": float(acc),
        })
    overall = float(sum(float(row["acc"]) for row in rows) / max(len(rows), 1))
    rows.append({
        "round": int(round_id),
        "domain": "OVERALL",
        "acc": overall,
    })
    return rows


def run_fdrl(args: argparse.Namespace) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    set_global_seed(args.seed)
    device = torch.device(args.device)
    client_ids, _ = parse_client_domain_map(args.client_domain_map)
    domains, train_loaders, test_loaders, base_loaders = build_data(args)
    sample_counts = [len(loader.dataset) for loader in train_loaders]

    if args.init_from_ckpt:
        models = [
            load_client_model(args.ckpt_dir, client_id, args.num_classes, device)
            for client_id in client_ids
        ]
        global_shared = weighted_average_shared_states(models, sample_counts, weighting=args.aggregation_weighting)
    else:
        models = build_initial_client_models(len(client_ids), args.num_classes, device, pretrained=args.pretrained)
        global_shared = shared_state(models[0])

    round_metrics: List[Dict[str, object]] = []
    round_history: List[Dict[str, object]] = []

    for round_idx in range(args.rounds):
        selected = choose_clients(len(models), args.participation_rate, args.seed + round_idx * 9973)
        for idx in selected:
            model = models[idx]
            loader = train_loaders[idx]
            load_shared_state(model, global_shared, device)
            train_local(
                model=model,
                loader=loader,
                device=device,
                seed=args.seed + round_idx * 1000 + idx,
                local_epochs=args.local_epochs,
                lr=args.local_lr,
                lr_decay=args.lr_decay,
                round_idx=round_idx,
                weight_decay=args.weight_decay,
                alpha_model=args.alpha_model,
                beta_rep=args.beta_rep,
                model_sigma=args.model_sigma,
                train_classifier_only=args.train_classifier_only,
            )

        global_shared = weighted_average_shared_states(
            models,
            sample_counts,
            selected_indices=selected,
            weighting=args.aggregation_weighting,
        )
        for model in models:
            load_shared_state(model, global_shared, device)

        selected_domains = [domains[i] for i in selected]
        round_history.append({
            "round": round_idx + 1,
            "lr": float(args.local_lr * (args.lr_decay ** round_idx)),
            "selected_clients": selected,
            "selected_domains": selected_domains,
        })
        print(f"[FDRL] round={round_idx + 1}/{args.rounds} selected={selected_domains} lr={args.local_lr * (args.lr_decay ** round_idx):.6g}")
        if args.eval_interval > 0 and ((round_idx + 1) % args.eval_interval == 0 or (round_idx + 1) == args.rounds):
            metrics = eval_round_metrics(round_idx + 1, models, domains, test_loaders, device)
            round_metrics.extend(metrics)
            overall = [row for row in metrics if row["domain"] == "OVERALL"][0]
            print(f"[FDRL][Eval] round={round_idx + 1} overall={float(overall['acc']):.4f}")

    results = []
    for target_id, domain, model, loader, base_loader in zip(client_ids, domains, models, test_loaders, base_loaders):
        acc_fdrl = eval_model(model, loader, device)
        acc_base = eval_checkpoint(args.ckpt_dir, target_id, args.num_classes, base_loader, device)
        if acc_base is None:
            acc_base = 0.0
        results.append({
            "method": "FDRL",
            "seed": int(args.seed),
            "target_id": int(target_id),
            "domain": domain,
            "split": args.split,
            "match_mode": "fdrl",
            "topk": 0,
            "alpha": float(args.alpha_model),
            "align_mean_std": False,
            "inject_layers": "",
            "planned_bn_layers": 0,
            "acc_base": float(acc_base),
            "acc_fused": float(acc_fdrl),
            "delta": float(acc_fdrl - acc_base),
            "rounds": int(args.rounds),
            "local_epochs": int(args.local_epochs),
            "alpha_model": float(args.alpha_model),
            "beta_rep": float(args.beta_rep),
            "participation_rate": float(args.participation_rate),
        })
        print(f"[FDRL] domain={domain} base={acc_base:.4f} fdrl={acc_fdrl:.4f} delta={acc_fdrl - acc_base:+.4f}")

    meta = {
        "dataset": args.dataset,
        "method": "FDRL",
        "seed": int(args.seed),
        "ckpt_dir": args.ckpt_dir,
        "init_from_ckpt": bool(args.init_from_ckpt),
        "pretrained": bool(args.pretrained),
        "rounds": int(args.rounds),
        "local_epochs": int(args.local_epochs),
        "local_lr": float(args.local_lr),
        "lr_decay": float(args.lr_decay),
        "weight_decay": float(args.weight_decay),
        "alpha_model": float(args.alpha_model),
        "beta_rep": float(args.beta_rep),
        "model_sigma": float(args.model_sigma),
        "participation_rate": float(args.participation_rate),
        "aggregation_weighting": args.aggregation_weighting,
        "train_classifier_only": bool(args.train_classifier_only),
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
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--local_epochs", type=int, default=5)
    ap.add_argument("--local_lr", type=float, default=0.1)
    ap.add_argument("--lr_decay", type=float, default=0.99)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--alpha_model", type=float, default=1.0, help="paper alpha for the model-difference similarity Sm")
    ap.add_argument("--beta_rep", type=float, default=1.0, help="paper beta for the representation-overlap similarity Sr")
    ap.add_argument("--lambda_discrim", type=float, default=None, help="legacy alias for --beta_rep")
    ap.add_argument("--model_sigma", type=float, default=1.0)
    ap.add_argument("--participation_rate", type=float, default=1.0)
    ap.add_argument("--aggregation_weighting", type=str, default="uniform", choices=["uniform", "samples"])
    ap.add_argument("--eval_interval", type=int, default=0, help="evaluate and log test accuracy every N rounds; 0 disables per-round eval")
    ap.add_argument("--train_classifier_only", action="store_true")
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--init_from_ckpt", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--out_dir", type=str, default="./fdrl_results")
    ap.add_argument("--out_name", type=str, default="fdrl_results")
    args = ap.parse_args()
    if args.lambda_discrim is not None:
        args.beta_rep = args.lambda_discrim

    results, meta = run_fdrl(args)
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
            writer = csv.DictWriter(f, fieldnames=["round", "domain", "acc"])
            writer.writeheader()
            writer.writerows(meta["round_metrics"])
        print(f"[Saved] {round_csv}")
    print(f"[Saved] {out_json}")
    print(f"[Saved] {out_csv}")


if __name__ == "__main__":
    main()
