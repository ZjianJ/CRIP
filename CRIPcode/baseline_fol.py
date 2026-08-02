import argparse
import copy
import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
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
from utils.reproducibility import make_torch_generator, seed_worker, set_global_seed


@dataclass
class Candidate:
    name: str
    source_id: int
    source_domain: str
    state_dict: Dict[str, torch.Tensor]
    val_acc: float
    cosine_to_local: float
    is_local: bool


class StructuredPruning(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        local_model: nn.Module,
        shared_layers: List[Tuple[str, str]],
        unshared_layers: List[str],
        lambda_reg: float = 0.1,
        gamma_shared: float = 0.05,
        gamma_unshared: float = 0.02,
    ):
        super().__init__()
        self.model = model
        self.local_model = local_model
        self.shared_layers = shared_layers
        self.unshared_layers = unshared_layers
        self.lambda_reg = float(lambda_reg)
        self.gamma_shared = float(gamma_shared)
        self.gamma_unshared = float(gamma_unshared)

        device = next(model.parameters()).device
        self.shared_gating_params = nn.ParameterList()
        for neighbor_name, _ in shared_layers:
            layer = get_submodule(self.model, neighbor_name)
            self.shared_gating_params.append(nn.Parameter(torch.ones(layer.weight.shape[0], device=device)))

        self.unshared_gating_params = nn.ParameterList()
        for neighbor_name in unshared_layers:
            layer = get_submodule(self.model, neighbor_name)
            self.unshared_gating_params.append(nn.Parameter(torch.ones(layer.weight.shape[0], device=device)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        criterion = nn.CrossEntropyLoss()
        outputs = self.model(inputs)
        task_loss = criterion(outputs, targets)
        alignment_loss = task_loss.new_zeros(())

        for i, (neighbor_name, local_name) in enumerate(self.shared_layers):
            gating = self.shared_gating_params[i]
            neighbor_layer = get_submodule(self.model, neighbor_name)
            local_layer = get_submodule(self.local_model, local_name)

            if isinstance(neighbor_layer, nn.Conv2d):
                gated_weight = gating.view(-1, 1, 1, 1) * neighbor_layer.weight
                alignment_loss = alignment_loss + self.lambda_reg * torch.norm(gated_weight - local_layer.weight, p=2) / local_layer.weight.numel()
            elif isinstance(neighbor_layer, nn.Linear):
                gated_weight = gating.view(-1, 1) * neighbor_layer.weight
                alignment_loss = alignment_loss + self.lambda_reg * torch.norm(gated_weight - local_layer.weight, p=2) / local_layer.weight.numel()
            elif isinstance(neighbor_layer, nn.BatchNorm2d):
                gated_weight = gating * neighbor_layer.weight
                alignment_loss = alignment_loss + self.lambda_reg * torch.norm(gated_weight - local_layer.weight, p=2) / local_layer.weight.numel()
                if neighbor_layer.bias is not None and local_layer.bias is not None:
                    gated_bias = gating * neighbor_layer.bias
                    alignment_loss = alignment_loss + self.lambda_reg * torch.norm(gated_bias - local_layer.bias, p=2) / local_layer.bias.numel()

        group_lasso_shared = task_loss.new_zeros(())
        for i, (neighbor_name, _) in enumerate(self.shared_layers):
            gating = self.shared_gating_params[i]
            layer = get_submodule(self.model, neighbor_name)
            group_lasso_shared = group_lasso_shared + self.gamma_shared * group_lasso_term(layer, gating)

        group_lasso_unshared = task_loss.new_zeros(())
        for i, neighbor_name in enumerate(self.unshared_layers):
            gating = self.unshared_gating_params[i]
            layer = get_submodule(self.model, neighbor_name)
            group_lasso_unshared = group_lasso_unshared + self.gamma_unshared * group_lasso_term(layer, gating)

        return task_loss + alignment_loss + group_lasso_shared + group_lasso_unshared

    @torch.no_grad()
    def apply_gates(self, threshold: float = 0.0) -> None:
        for i, (neighbor_name, _) in enumerate(self.shared_layers):
            apply_gate_to_layer(get_submodule(self.model, neighbor_name), self.shared_gating_params[i], threshold)
        for i, neighbor_name in enumerate(self.unshared_layers):
            apply_gate_to_layer(get_submodule(self.model, neighbor_name), self.unshared_gating_params[i], threshold)


class MetaModel(nn.Module):
    def __init__(self, num_models: int, softmax_weights: bool = True):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_models) / max(num_models, 1))
        self.softmax_weights = bool(softmax_weights)

    def normalized_weights(self) -> torch.Tensor:
        if self.softmax_weights:
            return F.softmax(self.weights, dim=0)
        return self.weights

    def forward(self, outputs: torch.Tensor) -> torch.Tensor:
        weights = self.normalized_weights().view(-1, 1, 1)
        return torch.sum(weights * outputs, dim=0)


def clone_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_plain_model(ckpt_dir: str, client_id: int, num_classes: int, device: torch.device) -> nn.Module:
    ckpt_path = os.path.join(ckpt_dir, f"client_{client_id}.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"FOL requires stage-1 local checkpoint: {ckpt_path}")
    model = get_resnet18(num_classes=num_classes, in_channels=3)
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "net" in state:
        state = state["net"]
    model.load_state_dict(state)
    return model.to(device)


def model_from_state(state: Dict[str, torch.Tensor], num_classes: int, device: torch.device) -> nn.Module:
    model = get_resnet18(num_classes=num_classes, in_channels=3)
    model.load_state_dict({k: v.cpu() for k, v in state.items()})
    return model.to(device)


def get_submodule(model: nn.Module, layer_name: str) -> nn.Module:
    current = model
    for item in layer_name.split("."):
        current = getattr(current, item)
    return current


def layer_signature(layer: nn.Module) -> Optional[Tuple[str, Tuple[int, ...]]]:
    if isinstance(layer, nn.Conv2d):
        return "conv", tuple(layer.weight.shape)
    if isinstance(layer, nn.Linear):
        return "linear", tuple(layer.weight.shape)
    if isinstance(layer, nn.BatchNorm2d):
        return "bn", tuple(layer.weight.shape)
    return None


def prunable_layers(model: nn.Module) -> Dict[str, Tuple[str, Tuple[int, ...]]]:
    layers: Dict[str, Tuple[str, Tuple[int, ...]]] = {}
    for name, layer in model.named_modules():
        signature = layer_signature(layer)
        if signature is not None:
            layers[name] = signature
    return layers


def find_shared_and_unshared_layers(local_model: nn.Module, neighbor_model: nn.Module) -> Tuple[List[Tuple[str, str]], List[str]]:
    local_layers = prunable_layers(local_model)
    neighbor_layers = prunable_layers(neighbor_model)
    matched_neighbor_layers = set()
    shared_layers: List[Tuple[str, str]] = []
    for local_name, local_signature in local_layers.items():
        for neighbor_name, neighbor_signature in neighbor_layers.items():
            if neighbor_name in matched_neighbor_layers:
                continue
            if local_signature == neighbor_signature:
                shared_layers.append((neighbor_name, local_name))
                matched_neighbor_layers.add(neighbor_name)
                break
    unshared_layers = [name for name in neighbor_layers if name not in matched_neighbor_layers]
    return shared_layers, unshared_layers


def group_lasso_term(layer: nn.Module, gating: torch.Tensor) -> torch.Tensor:
    if isinstance(layer, nn.Conv2d):
        return torch.norm(gating.view(-1, 1, 1, 1) * layer.weight, p=2, dim=(1, 2, 3)).sum()
    if isinstance(layer, nn.Linear):
        return torch.norm(gating.view(-1, 1) * layer.weight, p=2, dim=1).sum()
    if isinstance(layer, nn.BatchNorm2d):
        return torch.norm(gating * layer.weight, p=1).sum()
    return gating.new_zeros(())


@torch.no_grad()
def apply_gate_to_layer(layer: nn.Module, gating: torch.Tensor, threshold: float) -> None:
    gate = gating.detach().clamp(0, 1)
    if threshold > 0:
        gate = gate * (gate >= float(threshold)).to(gate.dtype)
    if isinstance(layer, nn.Conv2d):
        layer.weight.mul_(gate.view(-1, 1, 1, 1))
    elif isinstance(layer, nn.Linear):
        layer.weight.mul_(gate.view(-1, 1))
        if layer.bias is not None:
            layer.bias.mul_(gate)
    elif isinstance(layer, nn.BatchNorm2d):
        layer.weight.mul_(gate)
        if layer.bias is not None:
            layer.bias.mul_(gate)


@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval().to(device)
    correct, total = 0, 0
    for batch in loader:
        x, y = get_xy(batch)
        pred = model(x.to(device)).argmax(dim=1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def train_supervised(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    label: str,
) -> Dict[str, float]:
    set_global_seed(seed)
    if epochs <= 0:
        return {"best_acc": eval_model(model, loader, device), "epochs_run": 0}
    model.train().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_acc = -1.0
    best_state = clone_state_dict(model)
    patience_counter = 0
    epochs_run = 0
    for epoch in range(epochs):
        model.train()
        correct, total = 0, 0
        for batch in loader:
            x, y = get_xy(batch)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
        train_acc = correct / max(total, 1)
        epochs_run = epoch + 1
        if train_acc > best_acc:
            best_acc = train_acc
            best_state = clone_state_dict(model)
            patience_counter = 0
        else:
            patience_counter += 1
        if patience > 0 and patience_counter >= patience:
            break
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"[FOL][{label}] best_train_acc={best_acc:.4f} epochs={epochs_run}")
    return {"best_acc": float(best_acc), "epochs_run": int(epochs_run)}


def train_structured_pruning(
    pruning_model: StructuredPruning,
    loader: DataLoader,
    device: torch.device,
    seed: int,
    epochs: int,
    lr: float,
    step_size: int,
    scheduler_gamma: float,
    max_grad_norm: float,
    apply_gates: bool,
    gate_threshold: float,
) -> Dict[str, float]:
    set_global_seed(seed)
    if epochs <= 0:
        if apply_gates:
            pruning_model.apply_gates(gate_threshold)
        return {"epochs_run": 0, "last_loss": 0.0}

    optimizer = torch.optim.SGD(
        [
            {"params": pruning_model.model.parameters()},
            {"params": pruning_model.shared_gating_params, "weight_decay": 0},
            {"params": pruning_model.unshared_gating_params, "weight_decay": 0},
        ],
        lr=lr,
        momentum=0.9,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, step_size), gamma=scheduler_gamma)
    last_loss = 0.0
    for epoch in range(epochs):
        pruning_model.train()
        epoch_loss = 0.0
        batches = 0
        for batch in loader:
            x, y = get_xy(batch)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = pruning_model.loss(x, y)
            loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(pruning_model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            for gate in pruning_model.shared_gating_params:
                gate.data.clamp_(0, 1)
            for gate in pruning_model.unshared_gating_params:
                gate.data.clamp_(0, 1)
            epoch_loss += loss.item()
            batches += 1
        scheduler.step()
        last_loss = epoch_loss / max(batches, 1)
    if apply_gates:
        pruning_model.apply_gates(gate_threshold)
    return {"epochs_run": int(epochs), "last_loss": float(last_loss)}


def parameter_vector(model: nn.Module) -> torch.Tensor:
    parts = [p.detach().flatten().float().cpu() for p in model.parameters()]
    return torch.cat(parts) if parts else torch.empty(0)


def cosine_to_local(local_vector: torch.Tensor, model: nn.Module) -> float:
    other = parameter_vector(model)
    if local_vector.numel() == 0 or other.numel() == 0:
        return 0.0
    return float(F.cosine_similarity(local_vector.unsqueeze(0), other.unsqueeze(0), dim=1).item())


def select_topk(candidates: List[Candidate], top_k: int) -> List[Candidate]:
    grouped: Dict[float, List[Candidate]] = defaultdict(list)
    for candidate in candidates:
        grouped[float(candidate.val_acc)].append(candidate)
    selected: List[Candidate] = []
    for score in sorted(grouped.keys(), reverse=True):
        tied = grouped[score]
        tied_sorted = sorted(tied, key=lambda c: (-c.cosine_to_local, c.source_id, c.name))
        selected.extend(tied_sorted)
        if len(selected) >= top_k:
            break
    return selected[: min(top_k, len(selected))]


def train_meta_model(
    meta_model: MetaModel,
    teacher_models: List[nn.Module],
    train_loader: DataLoader,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    lr: float,
) -> Dict[str, object]:
    set_global_seed(seed)
    if not teacher_models:
        raise ValueError("FOL ensemble refinement needs at least one teacher model")
    for model in teacher_models:
        model.eval().to(device)
        for param in model.parameters():
            param.requires_grad_(False)
    optimizer = torch.optim.SGD(meta_model.parameters(), lr=lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    best_acc = -1.0
    best_state = clone_state_dict(meta_model)
    patience_counter = 0
    epochs_run = 0
    for epoch in range(epochs):
        meta_model.train()
        correct, total = 0, 0
        for batch in train_loader:
            x, y = get_xy(batch)
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                outputs = torch.stack([model(x) for model in teacher_models], dim=0)
            optimizer.zero_grad()
            logits = meta_model(outputs)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
        train_acc = correct / max(total, 1)
        epochs_run = epoch + 1
        if train_acc > best_acc:
            best_acc = train_acc
            best_state = clone_state_dict(meta_model)
            patience_counter = 0
        else:
            patience_counter += 1
        if patience > 0 and patience_counter >= patience:
            break
    meta_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    weights = meta_model.normalized_weights().detach().cpu().tolist()
    return {"best_acc": float(best_acc), "epochs_run": int(epochs_run), "weights": [float(w) for w in weights]}


def distillation_loss(
    student_outputs: torch.Tensor,
    teacher_outputs: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    lambda_reg: float,
    student_model: nn.Module,
    local_model: nn.Module,
) -> torch.Tensor:
    soft_teacher = F.softmax(teacher_outputs / temperature, dim=1)
    soft_student = F.log_softmax(student_outputs / temperature, dim=1)
    kd_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature ** 2)
    ce_loss = F.cross_entropy(student_outputs, labels)
    l2_reg = student_outputs.new_zeros(())
    for param_student, param_local in zip(student_model.parameters(), local_model.parameters()):
        l2_reg = l2_reg + torch.norm(param_student - param_local.detach(), p=2)
    return kd_loss + ce_loss + float(lambda_reg) * l2_reg


def train_student_model(
    student_model: nn.Module,
    teacher_models: List[nn.Module],
    meta_model: MetaModel,
    local_model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    temperature: float,
    lambda_reg: float,
) -> Dict[str, float]:
    set_global_seed(seed)
    if epochs <= 0:
        return {"best_acc": eval_model(student_model, train_loader, device), "epochs_run": 0}
    student_model.train().to(device)
    local_model.eval().to(device)
    meta_model.eval().to(device)
    for model in teacher_models:
        model.eval().to(device)
        for param in model.parameters():
            param.requires_grad_(False)
    for param in local_model.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.SGD(student_model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    best_acc = -1.0
    best_state = clone_state_dict(student_model)
    patience_counter = 0
    epochs_run = 0
    for epoch in range(epochs):
        student_model.train()
        correct, total = 0, 0
        for batch in train_loader:
            x, y = get_xy(batch)
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                teacher_outputs = torch.stack([model(x) for model in teacher_models], dim=0)
                teacher_combined_outputs = meta_model(teacher_outputs)
            student_outputs = student_model(x)
            loss = distillation_loss(
                student_outputs,
                teacher_combined_outputs,
                y,
                temperature,
                lambda_reg,
                student_model,
                local_model,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pred = student_outputs.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
        train_acc = correct / max(total, 1)
        epochs_run = epoch + 1
        if train_acc > best_acc:
            best_acc = train_acc
            best_state = clone_state_dict(student_model)
            patience_counter = 0
        else:
            patience_counter += 1
        if patience > 0 and patience_counter >= patience:
            break
    student_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return {"best_acc": float(best_acc), "epochs_run": int(epochs_run)}


def labels_for_indices(dataset, indices: Iterable[int]) -> Dict[int, List[int]]:
    by_class: Dict[int, List[int]] = defaultdict(list)
    for idx in indices:
        _, y = get_xy(dataset[int(idx)])
        by_class[int(y)].append(int(idx))
    return by_class


def split_train_val_loaders(
    base_loader: DataLoader,
    val_fraction: float,
    seed: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader]:
    dataset = base_loader.dataset
    n = len(dataset)
    if n < 2 or val_fraction <= 0:
        return make_loader(dataset, batch_size, num_workers, True, seed), make_loader(dataset, batch_size, num_workers, False, seed)

    rng = torch.Generator().manual_seed(seed)
    by_class = labels_for_indices(dataset, range(n))
    train_indices, val_indices = [], []
    for _, indices in sorted(by_class.items()):
        perm = torch.tensor(indices)[torch.randperm(len(indices), generator=rng)].tolist()
        if len(perm) <= 1:
            train_indices.extend(perm)
            continue
        val_count = max(1, int(round(len(perm) * val_fraction)))
        val_count = min(val_count, len(perm) - 1)
        val_indices.extend(perm[:val_count])
        train_indices.extend(perm[val_count:])
    if not val_indices:
        perm = torch.randperm(n, generator=rng).tolist()
        val_indices = [perm[0]]
        train_indices = perm[1:]
    return (
        make_loader(Subset(dataset, train_indices), batch_size, num_workers, True, seed + 11),
        make_loader(Subset(dataset, val_indices), batch_size, num_workers, False, seed + 17),
    )


def make_loader(dataset, batch_size: int, num_workers: int, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=make_torch_generator(seed) if shuffle else None,
    )


def build_fol_domainnet(args):
    _, domains = parse_client_domain_map(args.client_domain_map)
    full_train = DomainNetDataset(
        root=args.domainnet_root,
        domains=domains,
        split="train",
        transform=plain_image_transform(),
        num_classes=args.num_classes,
    )
    domain_indices = {d: [] for d in domains}
    for idx, (_, _, domain) in enumerate(full_train.samples):
        domain_indices[domain].append(idx)
    train_loaders = []
    for cid, domain in enumerate(domains):
        limited = limit_k_shot_per_class(full_train, domain_indices[domain], args.k_shot, args.seed + cid)
        train_loaders.append(make_loader(Subset(full_train, limited), args.batch_size, args.num_workers, False, args.seed + cid))
    test_loaders = []
    for domain in domains:
        ds = DomainNetDataset(
            root=args.domainnet_root,
            domains=[domain],
            split=args.split,
            transform=plain_image_transform(),
            num_classes=args.num_classes,
        )
        test_loaders.append(make_loader(ds, args.batch_size, args.num_workers, False, args.seed))
    return domains, train_loaders, test_loaders, test_loaders


def build_fol_pacs(args):
    _, domains = parse_client_domain_map(args.client_domain_map)
    train_loaders, test_loaders = [], []
    for cid, domain in enumerate(domains):
        train_ds = PACSH5DomainDataset(args.pacs_root, [domain], split="train", transform=tensor_image_transform(), label_offset=-1)
        limited = limit_k_shot_per_class(train_ds, range(len(train_ds)), args.k_shot, args.seed + cid)
        train_loaders.append(make_loader(Subset(train_ds, limited), args.batch_size, args.num_workers, False, args.seed + cid))
        test_ds = PACSH5DomainDataset(args.pacs_root, [domain], split=args.split, transform=tensor_image_transform(), label_offset=-1)
        test_loaders.append(make_loader(test_ds, args.batch_size, args.num_workers, False, args.seed + cid))
    return domains, train_loaders, test_loaders, test_loaders


def build_fol_officehome(args):
    _, domains = parse_client_domain_map(args.client_domain_map)
    train_loaders, test_loaders = [], []
    for cid, domain in enumerate(domains):
        train_ds = OfficeHomeDomainDataset([domain], split="train", transform=image_transform())
        limited = limit_k_shot_per_class(train_ds, range(len(train_ds)), args.k_shot, args.seed + cid)
        train_loaders.append(make_loader(Subset(train_ds, limited), args.batch_size, args.num_workers, False, args.seed + cid))
        test_ds = OfficeHomeDomainDataset([domain], split=args.split, transform=image_transform())
        test_loaders.append(make_loader(test_ds, args.batch_size, args.num_workers, False, args.seed + cid))
    return domains, train_loaders, test_loaders, test_loaders


def build_fol_data(args):
    if args.dataset == "domainnet":
        return build_fol_domainnet(args)
    if args.dataset == "pacs":
        return build_fol_pacs(args)
    if args.dataset == "officehome":
        return build_fol_officehome(args)
    raise ValueError(args.dataset)


def adapt_neighbor_model(
    neighbor_model: nn.Module,
    local_model: nn.Module,
    train_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    label: str,
) -> Dict[str, object]:
    stats: Dict[str, object] = {}
    stats["initial_ft"] = train_supervised(
        neighbor_model,
        train_loader,
        device,
        seed=seed,
        epochs=args.ft_epochs,
        patience=args.ft_patience,
        lr=args.ft_lr,
        weight_decay=args.weight_decay,
        label=f"{label}/initial_ft",
    )

    shared_layers, unshared_layers = find_shared_and_unshared_layers(local_model, neighbor_model)
    pruning_model = StructuredPruning(
        neighbor_model,
        local_model,
        shared_layers,
        unshared_layers,
        lambda_reg=args.prune_lambda_reg,
        gamma_shared=args.prune_gamma_shared,
        gamma_unshared=args.prune_gamma_unshared,
    ).to(device)
    stats["shared_layers"] = int(len(shared_layers))
    stats["unshared_layers"] = int(len(unshared_layers))
    stats["pruning"] = train_structured_pruning(
        pruning_model,
        train_loader,
        device,
        seed=seed + 101,
        epochs=args.prune_epochs,
        lr=args.prune_lr,
        step_size=args.prune_step_size,
        scheduler_gamma=args.prune_scheduler_gamma,
        max_grad_norm=args.prune_max_grad_norm,
        apply_gates=args.apply_gates,
        gate_threshold=args.gate_threshold,
    )

    stats["post_ft"] = train_supervised(
        neighbor_model,
        train_loader,
        device,
        seed=seed + 202,
        epochs=args.post_ft_epochs,
        patience=args.post_ft_patience,
        lr=args.ft_lr,
        weight_decay=args.weight_decay,
        label=f"{label}/post_ft",
    )
    return stats


def run_fol(args: argparse.Namespace) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    set_global_seed(args.seed)
    device = torch.device(args.device)
    client_ids, _ = parse_client_domain_map(args.client_domain_map)
    domains, train_loaders, test_loaders, base_loaders = build_fol_data(args)
    results: List[Dict[str, object]] = []
    target_logs: List[Dict[str, object]] = []

    for target_pos, (target_id, target_domain) in enumerate(zip(client_ids, domains)):
        print(f"[FOL] target={target_domain} stage=load_local")
        local_model = load_plain_model(args.ckpt_dir, target_id, args.num_classes, device)
        local_model.eval()
        local_state = clone_state_dict(local_model)
        local_vector = parameter_vector(local_model)
        train_loader, val_loader = split_train_val_loaders(
            train_loaders[target_pos],
            val_fraction=args.val_fraction,
            seed=args.seed + target_id * 31,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

        candidates: List[Candidate] = [
            Candidate(
                name=f"local_{target_id}",
                source_id=int(target_id),
                source_domain=target_domain,
                state_dict=local_state,
                val_acc=eval_model(local_model, val_loader, device),
                cosine_to_local=1.0,
                is_local=True,
            )
        ]
        target_log: Dict[str, object] = {
            "target_id": int(target_id),
            "target_domain": target_domain,
            "candidate_logs": [],
        }

        neighbor_positions = [idx for idx in range(len(client_ids)) if idx != target_pos]
        if args.candidate_limit > 0:
            neighbor_positions = neighbor_positions[: args.candidate_limit]

        for neighbor_rank, neighbor_pos in enumerate(neighbor_positions):
            source_id = client_ids[neighbor_pos]
            source_domain = domains[neighbor_pos]
            print(f"[FOL] target={target_domain} source={source_domain} stage=alignment")
            neighbor_model = load_plain_model(args.ckpt_dir, source_id, args.num_classes, device)
            stage_stats = adapt_neighbor_model(
                neighbor_model,
                local_model,
                train_loader,
                args,
                device,
                seed=args.seed + target_id * 1000 + neighbor_rank,
                label=f"{target_domain}<-{source_domain}",
            )
            val_acc = eval_model(neighbor_model, val_loader, device)
            cos = cosine_to_local(local_vector, neighbor_model)
            candidates.append(
                Candidate(
                    name=f"adapted_{source_id}_to_{target_id}",
                    source_id=int(source_id),
                    source_domain=source_domain,
                    state_dict=clone_state_dict(neighbor_model),
                    val_acc=float(val_acc),
                    cosine_to_local=float(cos),
                    is_local=False,
                )
            )
            stage_stats.update({
                "candidate": f"adapted_{source_id}_to_{target_id}",
                "source_id": int(source_id),
                "source_domain": source_domain,
                "val_acc": float(val_acc),
                "cosine_to_local": float(cos),
            })
            target_log["candidate_logs"].append(stage_stats)
            del neighbor_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        topk = select_topk(candidates, args.top_k)
        selected_models = [model_from_state(candidate.state_dict, args.num_classes, device) for candidate in topk]
        meta_model = MetaModel(len(selected_models), softmax_weights=args.ensemble_softmax_weights).to(device)
        ensemble_stats = train_meta_model(
            meta_model,
            selected_models,
            train_loader,
            device,
            seed=args.seed + target_id * 13 + 303,
            epochs=args.ensemble_epochs,
            patience=args.ensemble_patience,
            lr=args.ensemble_lr,
        )
        student_model = model_from_state(local_state, args.num_classes, device)
        frozen_local = model_from_state(local_state, args.num_classes, device)
        distill_stats = train_student_model(
            student_model,
            selected_models,
            meta_model,
            frozen_local,
            train_loader,
            device,
            seed=args.seed + target_id * 17 + 404,
            epochs=args.distill_epochs,
            patience=args.distill_patience,
            lr=args.distill_lr,
            weight_decay=args.weight_decay,
            temperature=args.temperature,
            lambda_reg=args.distill_lambda_reg,
        )

        acc_fol = eval_model(student_model, test_loaders[target_pos], device)
        acc_base = eval_model(local_model, base_loaders[target_pos], device)
        selected_names = [candidate.name for candidate in topk]
        selected_domains = [candidate.source_domain for candidate in topk]
        target_log.update({
            "local_val_acc": float(candidates[0].val_acc),
            "selected": [
                {
                    "name": candidate.name,
                    "source_id": int(candidate.source_id),
                    "source_domain": candidate.source_domain,
                    "val_acc": float(candidate.val_acc),
                    "cosine_to_local": float(candidate.cosine_to_local),
                    "is_local": bool(candidate.is_local),
                }
                for candidate in topk
            ],
            "ensemble": ensemble_stats,
            "distillation": distill_stats,
        })
        target_logs.append(target_log)

        results.append({
            "method": "FOL",
            "seed": int(args.seed),
            "target_id": int(target_id),
            "domain": target_domain,
            "split": args.split,
            "match_mode": "fol",
            "topk": int(len(topk)),
            "alpha": float(args.distill_lambda_reg),
            "align_mean_std": False,
            "inject_layers": "",
            "planned_bn_layers": 0,
            "acc_base": float(acc_base),
            "acc_fused": float(acc_fol),
            "delta": float(acc_fol - acc_base),
            "selected_models": ";".join(selected_names),
            "selected_domains": ";".join(selected_domains),
            "ensemble_weights": ";".join(f"{w:.8f}" for w in ensemble_stats["weights"]),
            "ft_epochs": int(args.ft_epochs),
            "prune_epochs": int(args.prune_epochs),
            "post_ft_epochs": int(args.post_ft_epochs),
            "ensemble_epochs": int(args.ensemble_epochs),
            "distill_epochs": int(args.distill_epochs),
            "temperature": float(args.temperature),
        })
        print(f"[FOL] domain={target_domain} base={acc_base:.4f} fol={acc_fol:.4f} delta={acc_fol - acc_base:+.4f} selected={selected_domains}")

        del selected_models, meta_model, student_model, frozen_local, local_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    meta = {
        "dataset": args.dataset,
        "method": "FOL",
        "seed": int(args.seed),
        "ckpt_dir": args.ckpt_dir,
        "top_k": int(args.top_k),
        "candidate_limit": int(args.candidate_limit),
        "val_fraction": float(args.val_fraction),
        "ft_epochs": int(args.ft_epochs),
        "ft_patience": int(args.ft_patience),
        "prune_epochs": int(args.prune_epochs),
        "prune_lambda_reg": float(args.prune_lambda_reg),
        "prune_gamma_shared": float(args.prune_gamma_shared),
        "prune_gamma_unshared": float(args.prune_gamma_unshared),
        "post_ft_epochs": int(args.post_ft_epochs),
        "ensemble_epochs": int(args.ensemble_epochs),
        "distill_epochs": int(args.distill_epochs),
        "temperature": float(args.temperature),
        "distill_lambda_reg": float(args.distill_lambda_reg),
        "apply_gates": bool(args.apply_gates),
        "target_logs": target_logs,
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
    ap.add_argument("--ckpt_dir", type=str, required=True)
    ap.add_argument("--k_shot", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--candidate_limit", type=int, default=0, help="0 uses all non-target client models")
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--val_fraction", type=float, default=0.2)
    ap.add_argument("--ft_epochs", type=int, default=200)
    ap.add_argument("--ft_patience", type=int, default=50)
    ap.add_argument("--ft_lr", type=float, default=0.01)
    ap.add_argument("--weight_decay", type=float, default=0.001)
    ap.add_argument("--prune_epochs", type=int, default=50)
    ap.add_argument("--prune_lr", type=float, default=0.01)
    ap.add_argument("--prune_step_size", type=int, default=20)
    ap.add_argument("--prune_scheduler_gamma", type=float, default=0.1)
    ap.add_argument("--prune_lambda_reg", type=float, default=0.1)
    ap.add_argument("--prune_gamma_shared", type=float, default=0.05)
    ap.add_argument("--prune_gamma_unshared", type=float, default=0.02)
    ap.add_argument("--prune_max_grad_norm", type=float, default=1.0)
    ap.add_argument("--apply_gates", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gate_threshold", type=float, default=0.0)
    ap.add_argument("--post_ft_epochs", type=int, default=200)
    ap.add_argument("--post_ft_patience", type=int, default=50)
    ap.add_argument("--ensemble_epochs", type=int, default=200)
    ap.add_argument("--ensemble_patience", type=int, default=20)
    ap.add_argument("--ensemble_lr", type=float, default=0.01)
    ap.add_argument("--ensemble_softmax_weights", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--distill_epochs", type=int, default=200)
    ap.add_argument("--distill_patience", type=int, default=20)
    ap.add_argument("--distill_lr", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--distill_lambda_reg", type=float, default=0.01)
    ap.add_argument("--out_dir", type=str, default="./fol_results")
    ap.add_argument("--out_name", type=str, default="fol_results")
    args = ap.parse_args()

    results, meta = run_fol(args)
    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, f"{args.out_name}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({**meta, "results": results}, f, indent=2, ensure_ascii=False)
    out_csv = os.path.join(args.out_dir, f"{args.out_name}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"[Saved] {out_json}")
    print(f"[Saved] {out_csv}")


if __name__ == "__main__":
    main()
