import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import accuracy_score, auc as sk_auc, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms

from baseline_fedpft import image_transform, limit_k_shot_per_class, parse_client_domain_map, tensor_image_transform
from data.DomainNet_Dataset import DomainNetDataset
from data.OfficeHome_HF_Dataset import OfficeHomeDomainDataset
from data.PACS_HDF5_Dataset import PACSH5DomainDataset
from model.resnet18 import get_resnet18
from utils.reproducibility import make_torch_generator, seed_worker, set_global_seed
from validate_cka_semantic_assumption import get_module_by_path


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


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_csv_list(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_int_list(text: str) -> List[int]:
    return [int(item) for item in parse_csv_list(text)]


def get_xy(batch):
    if isinstance(batch, (tuple, list)):
        return batch[0], batch[1]
    if isinstance(batch, dict):
        return batch["img"], batch["label"]
    raise TypeError(type(batch))


def make_loader(dataset, batch_size: int, num_workers: int, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        generator=make_torch_generator(seed) if shuffle else None,
        worker_init_fn=seed_worker,
    )


def train_transform_for_dataset(dataset: str):
    if dataset == "domainnet":
        return image_transform()
    if dataset == "pacs":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomRotation(10),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    if dataset == "officehome":
        return image_transform()
    raise ValueError(dataset)


def eval_transform_for_dataset(dataset: str):
    if dataset == "domainnet":
        return image_transform()
    if dataset == "pacs":
        return tensor_image_transform()
    if dataset == "officehome":
        return image_transform()
    raise ValueError(dataset)


def build_domain_dataset(args: argparse.Namespace, dataset: str, domain: str, split: str, train_aug: bool = False):
    transform = train_transform_for_dataset(dataset) if train_aug else eval_transform_for_dataset(dataset)
    if dataset == "domainnet":
        return DomainNetDataset(
            root=args.domainnet_root,
            domains=[domain],
            split=split,
            transform=transform,
            num_classes=NUM_CLASSES["domainnet"],
        )
    if dataset == "pacs":
        return PACSH5DomainDataset(
            root=args.pacs_root,
            domains=[domain],
            split=split,
            transform=transform,
            label_offset=-1,
        )
    if dataset == "officehome":
        return OfficeHomeDomainDataset([domain], split=split, transform=transform)
    raise ValueError(dataset)


def by_class_indices(dataset, indices: Iterable[int]) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = defaultdict(list)
    for idx in indices:
        y = int(dataset[int(idx)][1])
        out[y].append(int(idx))
    return out


def disjoint_k_shot_splits(
    dataset,
    all_indices: Sequence[int],
    member_indices: Sequence[int],
    per_class: int,
    seed: int,
) -> Tuple[List[int], List[int]]:
    member_set = set(int(i) for i in member_indices)
    candidates = [int(i) for i in all_indices if int(i) not in member_set]
    rng = np.random.RandomState(seed)
    proxy_in: List[int] = []
    proxy_out: List[int] = []
    for _, idxs in sorted(by_class_indices(dataset, candidates).items()):
        idxs = list(idxs)
        rng.shuffle(idxs)
        n_in = min(per_class, len(idxs))
        proxy_in.extend(idxs[:n_in])
        remaining = idxs[n_in:]
        n_out = min(per_class, len(remaining))
        proxy_out.extend(remaining[:n_out])
    rng.shuffle(proxy_in)
    rng.shuffle(proxy_out)
    return proxy_in, proxy_out


def balanced_k_shot_indices(dataset, per_class: int, seed: int) -> List[int]:
    return limit_k_shot_per_class(dataset, range(len(dataset)), per_class, seed)


def load_model(ckpt_path: str, num_classes: int, device: torch.device) -> nn.Module:
    model = get_resnet18(num_classes=num_classes, in_channels=3).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def train_shadow_model(
    dataset_name: str,
    train_dataset,
    num_classes: int,
    device: torch.device,
    seed: int,
    batch_size: int,
    num_workers: int,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    set_global_seed(seed)
    model = get_resnet18(num_classes=num_classes, in_channels=3, pretrained=True).to(device)
    loader = make_loader(train_dataset, batch_size, num_workers, shuffle=True, seed=seed + 1701)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    logs: List[Dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for batch in loader:
            x, y = get_xy(batch)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * int(y.numel())
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.numel())
        logs.append(
            {
                "epoch": float(epoch),
                "shadow_train_loss": total_loss / max(total, 1),
                "shadow_train_acc": correct / max(total, 1),
            }
        )
        print(
            f"[MIA][Shadow] dataset={dataset_name} seed={seed} epoch={epoch}/{epochs} "
            f"loss={logs[-1]['shadow_train_loss']:.4f} acc={logs[-1]['shadow_train_acc']:.4f}"
        )
    model.eval()
    return model, logs


@torch.no_grad()
def extract_gap_features(
    model: nn.Module,
    dataset,
    layer: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Tuple[np.ndarray, np.ndarray]:
    loader = make_loader(dataset, batch_size, num_workers, shuffle=False, seed=0)
    module = get_module_by_path(model, layer)
    feats: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []

    def hook(_module, _inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        if output.dim() == 4:
            output = torch.nn.functional.adaptive_avg_pool2d(output, (1, 1)).flatten(1)
        feats.append(output.detach().cpu().float())

    handle = module.register_forward_hook(hook)
    model.eval()
    try:
        for batch in loader:
            x, y = get_xy(batch)
            labels.append(y.detach().cpu().long())
            _ = model(x.to(device, non_blocking=True))
    finally:
        handle.remove()
    return torch.cat(feats, dim=0).numpy().astype("float32"), torch.cat(labels, dim=0).numpy()


class AttackMLP(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        if hidden_dim <= 0:
            self.net = nn.Linear(feature_dim, 1)
        else:
            self.net = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def fit_standardizer(x_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def train_attack_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden_dim: int,
    dropout: float,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    set_global_seed(seed)
    model = AttackMLP(x_train.shape[1], hidden_dim, dropout).to(device)
    ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=make_torch_generator(seed + 910))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    logs: List[Dict[str, float]] = []
    val_x = torch.tensor(x_val, dtype=torch.float32, device=device)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * int(yb.numel())
            total += int(yb.numel())
        with torch.no_grad():
            scores = torch.sigmoid(model(val_x)).detach().cpu().numpy()
        try:
            val_auc = float(roc_auc_score(y_val, scores))
        except ValueError:
            val_auc = float("nan")
        logs.append({"epoch": float(epoch), "attack_train_loss": total_loss / max(total, 1), "attack_val_auc": val_auc})
    model.eval()
    return model, logs


@torch.no_grad()
def predict_attack_scores(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    scores = []
    loader = DataLoader(torch.tensor(x, dtype=torch.float32), batch_size=512, shuffle=False)
    for xb in loader:
        scores.append(torch.sigmoid(model(xb.to(device))).detach().cpu().numpy())
    return np.concatenate(scores)


def attack_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    pred = (scores >= 0.5).astype("int64")
    acc = float(accuracy_score(y_true, pred))
    auc_value = float(roc_auc_score(y_true, scores))
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = fpr <= 0.01 + 1e-12
    tpr_at_1 = float(tpr[valid].max()) if np.any(valid) else 0.0
    # Standard membership advantage: max_τ [TPR(τ) − FPR(τ)] (Yeom et al.)
    advantage = float(np.max(tpr - fpr))
    return {
        "attack_acc": acc,
        "auc": auc_value,
        "tpr_at_1fpr": tpr_at_1,
        "advantage": advantage,
    }


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def unit_key(row: Dict[str, object]) -> Tuple[str, str, str, str]:
    return (str(row["dataset"]), str(row["seed"]), str(row["target_domain"]), str(row.get("method", "CRIP")))


def save_current_outputs(out_dir: Path, raw_rows: List[Dict[str, object]], log_rows: List[Dict[str, object]], args: argparse.Namespace) -> None:
    write_csv(out_dir / "mia_raw_metrics.csv", raw_rows)
    write_csv(out_dir / "mia_attack_logs.csv", log_rows)
    agg_rows = aggregate_rows(raw_rows)
    write_csv(out_dir / "mia_aggregate_metrics.csv", agg_rows)
    (out_dir / "mia_results_table.tex").write_text(latex_table(agg_rows), encoding="utf-8")
    with (out_dir / "mia_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)


def plot_score_distribution(path: Path, y_true: np.ndarray, scores: np.ndarray, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5.4, 3.6))
    plt.hist(scores[y_true == 1], bins=30, alpha=0.55, label="member", density=True)
    plt.hist(scores[y_true == 0], bins=30, alpha=0.55, label="non-member", density=True)
    plt.xlabel("Attack score")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_roc(path: Path, y_true: np.ndarray, scores: np.ndarray, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = sk_auc(fpr, tpr)
    plt.figure(figsize=(4.2, 4.0))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def aggregate_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    metrics = ["attack_acc", "auc", "tpr_at_1fpr", "advantage"]
    groups: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["dataset"]), str(row["method"]))].append(row)
    out: List[Dict[str, object]] = []
    for (dataset, method), group in sorted(groups.items()):
        item: Dict[str, object] = {"dataset": dataset, "method": method, "n_units": len(group)}
        for metric in metrics:
            vals = np.array([float(r[metric]) for r in group], dtype="float64")
            item[f"mean_{metric}"] = float(vals.mean())
            item[f"std_{metric}"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out.append(item)
    return out


def latex_table(rows: List[Dict[str, object]]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Membership inference attack results. Lower values indicate lower privacy leakage. "
        "Membership advantage defined as $\\max_\\tau[\\mathrm{TPR}(\\tau)-\\mathrm{FPR}(\\tau)]$.}",
        "\\label{tab:mia_results}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Dataset & Method & Attack Acc. $\\downarrow$ & AUC $\\downarrow$ & TPR@1\\%FPR $\\downarrow$ & Memb. Adv. $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['dataset']} & {row['method']} & "
            f"${row['mean_attack_acc']:.4f} \\pm {row['std_attack_acc']:.4f}$ & "
            f"${row['mean_auc']:.4f} \\pm {row['std_auc']:.4f}$ & "
            f"${row['mean_tpr_at_1fpr']:.4f} \\pm {row['std_tpr_at_1fpr']:.4f}$ & "
            f"${row['mean_advantage']:.4f} \\pm {row['std_advantage']:.4f}$ \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def run_unit(
    args: argparse.Namespace,
    dataset_name: str,
    seed: int,
    client_id: int,
    domain: str,
    device: torch.device,
) -> Tuple[Dict[str, object], List[Dict[str, object]], np.ndarray, np.ndarray]:
    num_classes = NUM_CLASSES[dataset_name]
    ckpt_path = Path(args.output_root) / "checkpoints" / dataset_name / f"seed_{seed}" / f"client_{client_id}.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing target checkpoint: {ckpt_path}")

    train_aug_ds = build_domain_dataset(args, dataset_name, domain, "train", train_aug=True)
    train_eval_ds = build_domain_dataset(args, dataset_name, domain, "train", train_aug=False)
    if dataset_name == "domainnet":
        nonmember_split = args.domainnet_nonmember_split
    elif dataset_name == "officehome":
        nonmember_split = args.officehome_nonmember_split
    else:
        nonmember_split = args.pacs_nonmember_split
    test_eval_ds = build_domain_dataset(args, dataset_name, domain, nonmember_split, train_aug=False)

    target_member_idx = limit_k_shot_per_class(train_eval_ds, range(len(train_eval_ds)), args.k_shot, seed + client_id)
    proxy_in_idx, proxy_out_idx = disjoint_k_shot_splits(
        train_eval_ds,
        range(len(train_eval_ds)),
        target_member_idx,
        per_class=args.proxy_k_shot,
        seed=seed + 10000 + client_id,
    )
    target_nonmember_idx = balanced_k_shot_indices(test_eval_ds, args.eval_k_shot, seed + 20000 + client_id)

    shadow_train_ds = Subset(train_aug_ds, proxy_in_idx)
    shadow_proxy_in_eval_ds = Subset(train_eval_ds, proxy_in_idx)
    shadow_proxy_out_eval_ds = Subset(train_eval_ds, proxy_out_idx)
    target_member_ds = Subset(train_eval_ds, target_member_idx)
    target_nonmember_ds = Subset(test_eval_ds, target_nonmember_idx)

    target = load_model(str(ckpt_path), num_classes, device)

    if args.no_shadow:
        # Direct attack: use the target model itself to extract proxy features.
        shadow_logs = []
        proxy_in_feat, _ = extract_gap_features(target, shadow_proxy_in_eval_ds, args.layer, device, args.batch_size, args.num_workers)
        proxy_out_feat, _ = extract_gap_features(target, shadow_proxy_out_eval_ds, args.layer, device, args.batch_size, args.num_workers)
    else:
        shadow, shadow_logs = train_shadow_model(
            dataset_name,
            shadow_train_ds,
            num_classes,
            device,
            seed=seed + 30000 + client_id,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            epochs=args.shadow_epochs,
            lr=args.shadow_lr,
            weight_decay=args.shadow_weight_decay,
        )
        proxy_in_feat, _ = extract_gap_features(shadow, shadow_proxy_in_eval_ds, args.layer, device, args.batch_size, args.num_workers)
        proxy_out_feat, _ = extract_gap_features(shadow, shadow_proxy_out_eval_ds, args.layer, device, args.batch_size, args.num_workers)

    attack_x = np.concatenate([proxy_in_feat, proxy_out_feat], axis=0)
    attack_y = np.concatenate([np.ones(len(proxy_in_feat)), np.zeros(len(proxy_out_feat))], axis=0).astype("int64")

    rng = np.random.RandomState(seed + 40000 + client_id)
    perm = rng.permutation(len(attack_y))
    attack_x = attack_x[perm]
    attack_y = attack_y[perm]
    split = max(1, int(round(len(attack_y) * (1.0 - args.attack_val_fraction))))
    x_train, y_train = attack_x[:split], attack_y[:split]
    x_val, y_val = attack_x[split:], attack_y[split:]
    if len(y_val) < 2 or len(np.unique(y_val)) < 2:
        x_val, y_val = x_train, y_train

    target_member_feat, _ = extract_gap_features(target, target_member_ds, args.layer, device, args.batch_size, args.num_workers)
    target_nonmember_feat, _ = extract_gap_features(target, target_nonmember_ds, args.layer, device, args.batch_size, args.num_workers)
    test_x = np.concatenate([target_member_feat, target_nonmember_feat], axis=0)
    test_y = np.concatenate([np.ones(len(target_member_feat)), np.zeros(len(target_nonmember_feat))], axis=0).astype("int64")

    feat_mean, feat_std = fit_standardizer(x_train)
    x_train = apply_standardizer(x_train, feat_mean, feat_std)
    x_val = apply_standardizer(x_val, feat_mean, feat_std)
    test_x = apply_standardizer(test_x, feat_mean, feat_std)

    attack_model, attack_logs = train_attack_model(
        x_train,
        y_train,
        x_val,
        y_val,
        seed=seed + 50000 + client_id,
        device=device,
        epochs=args.attack_epochs,
        batch_size=args.attack_batch_size,
        lr=args.attack_lr,
        hidden_dim=args.attack_hidden_dim,
        dropout=args.attack_dropout,
    )
    scores = predict_attack_scores(attack_model, test_x, device)
    metrics = attack_metrics(test_y, scores)
    row: Dict[str, object] = {
        "dataset": dataset_name,
        "target_domain": domain,
        "seed": int(seed),
        "client_id": int(client_id),
        "method": "CRIP (direct)" if args.no_shadow else "CRIP",
        "layer": args.layer,
        "target_member_samples": int(len(target_member_feat)),
        "target_nonmember_samples": int(len(target_nonmember_feat)),
        "proxy_in_samples": int(len(proxy_in_feat)),
        "proxy_out_samples": int(len(proxy_out_feat)),
        **metrics,
    }

    log_rows: List[Dict[str, object]] = []
    for item in shadow_logs:
        log_rows.append({"dataset": dataset_name, "target_domain": domain, "seed": seed, "client_id": client_id, **item})
    for item in attack_logs:
        log_rows.append({"dataset": dataset_name, "target_domain": domain, "seed": seed, "client_id": client_id, **item})

    return row, log_rows, test_y, scores


def main() -> None:
    ap = argparse.ArgumentParser(description="Shadow-model membership inference attack for CRIP shared feature extractors.")
    ap.add_argument("--datasets", type=str, default="pacs,officehome")
    ap.add_argument("--seeds", type=str, default="42,123,456")
    ap.add_argument("--output_root", type=str, default="./multiseed_results")
    ap.add_argument("--out_dir", type=str, default="./mia_results")
    ap.add_argument("--domainnet_root", type=str, default="D:/code/DomainNet")
    ap.add_argument("--domainnet_nonmember_split", type=str, default="test", choices=["test"])
    ap.add_argument("--pacs_root", type=str, default="D:/code/PACS/Train val splits and h5py files pre-read")
    ap.add_argument("--pacs_nonmember_split", type=str, default="test", choices=["val", "test"])
    ap.add_argument("--officehome_nonmember_split", type=str, default="test", choices=["val", "test"])
    ap.add_argument("--layer", type=str, default="layer4.1.conv2")
    ap.add_argument("--k_shot", type=int, default=16)
    ap.add_argument("--proxy_k_shot", type=int, default=16)
    ap.add_argument("--eval_k_shot", type=int, default=16)
    ap.add_argument("--shadow_epochs", type=int, default=40)
    ap.add_argument("--shadow_lr", type=float, default=0.001)
    ap.add_argument("--shadow_weight_decay", type=float, default=5e-4)
    ap.add_argument("--attack_epochs", type=int, default=200)
    ap.add_argument("--attack_lr", type=float, default=1e-3)
    ap.add_argument("--attack_hidden_dim", type=int, default=0)
    ap.add_argument("--attack_dropout", type=float, default=0.2)
    ap.add_argument("--attack_batch_size", type=int, default=128)
    ap.add_argument("--attack_val_fraction", type=float, default=0.2)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no_shadow", action="store_true", help="Use target model features for attack training instead of shadow model (direct attack baseline).")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--max_units", type=int, default=0, help="Optional smoke-test limit. 0 means run all units.")
    ap.add_argument("--resume", action="store_true", help="Skip units already present in mia_raw_metrics.csv.")
    args = ap.parse_args()

    set_global_seed(20260714, deterministic=args.deterministic)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "mia_raw_metrics.csv"
    log_path = out_dir / "mia_attack_logs.csv"
    raw_rows: List[Dict[str, object]] = read_csv_rows(raw_path) if args.resume else []
    log_rows: List[Dict[str, object]] = read_csv_rows(log_path) if args.resume else []
    done = {unit_key(row) for row in raw_rows}
    if args.resume and done:
        print(f"[MIA][Resume] loaded {len(done)} completed units from {raw_path}")

    method_label = "CRIP (direct)" if args.no_shadow else "CRIP"

    for dataset_name in parse_csv_list(args.datasets):
        client_ids, domains = parse_client_domain_map(DOMAIN_MAPS[dataset_name])
        for seed in parse_int_list(args.seeds):
            for client_id, domain in zip(client_ids, domains):
                if args.max_units > 0 and len(raw_rows) >= args.max_units:
                    break
                key = (dataset_name, str(seed), domain, method_label)
                if key in done:
                    print(f"[MIA][Skip] dataset={dataset_name} seed={seed} target_domain={domain}")
                    continue
                print(f"[MIA] dataset={dataset_name} seed={seed} target_domain={domain} mode={'direct' if args.no_shadow else 'shadow'}")
                row, logs, y_true, scores = run_unit(args, dataset_name, seed, client_id, domain, device)
                raw_rows.append(row)
                log_rows.extend(logs)
                done.add(unit_key(row))
                if args.plot:
                    prefix = out_dir / "figures" / f"{dataset_name}_seed{seed}_{domain.replace(' ', '_')}"
                    plot_score_distribution(prefix.with_name(prefix.name + "_scores.png"), y_true, scores, f"{dataset_name} {domain} seed={seed}")
                    plot_roc(prefix.with_name(prefix.name + "_roc.png"), y_true, scores, f"{dataset_name} {domain} seed={seed}")
                print(
                    f"[MIA][Result] {dataset_name} {domain} seed={seed}: "
                    f"acc={row['attack_acc']:.4f} auc={row['auc']:.4f} "
                    f"tpr@1fpr={row['tpr_at_1fpr']:.4f} adv={row['advantage']:.4f}"
                )
                save_current_outputs(out_dir, raw_rows, log_rows, args)
            if args.max_units > 0 and len(raw_rows) >= args.max_units:
                break
        if args.max_units > 0 and len(raw_rows) >= args.max_units:
            break

    save_current_outputs(out_dir, raw_rows, log_rows, args)

    print(f"[Saved] {raw_path}")
    print(f"[Saved] {out_dir / 'mia_aggregate_metrics.csv'}")
    print(f"[Saved] {out_dir / 'mia_results_table.tex'}")


if __name__ == "__main__":
    main()
