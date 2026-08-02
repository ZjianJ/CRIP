import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.mixture import GaussianMixture
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms

from data.DomainNet_Dataset import DomainNetDataset
from data.OfficeHome_HF_Dataset import OfficeHomeDomainDataset
from data.PACS_HDF5_Dataset import PACSH5DomainDataset
from model.resnet18 import get_resnet18
from utils.reproducibility import make_torch_generator, seed_worker, set_global_seed


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class GMMParams:
    label: int
    means: np.ndarray
    weights: np.ndarray
    covariances: np.ndarray
    num_samples: int


class ResNet18FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        base = get_resnet18(num_classes=1000, in_channels=3, pretrained=True)
        self.features = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
            base.gap,
            nn.Flatten(),
        )
        self.hidden_dimension = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


def parse_client_domain_map(text: str) -> Tuple[List[int], List[str]]:
    target_ids, domains = [], []
    for item in [x.strip() for x in text.split(",") if x.strip()]:
        left, right = item.split(":", 1)
        target_ids.append(int(left))
        domains.append(right)
    return target_ids, domains


def get_xy(batch):
    if isinstance(batch, (tuple, list)):
        return batch[0], batch[1]
    if isinstance(batch, dict):
        return batch["img"], batch["label"]
    raise TypeError(f"Unsupported batch type: {type(batch)}")


def limit_k_shot_per_class(dataset, indices: Iterable[int], k: int, seed: int) -> List[int]:
    rng = np.random.RandomState(seed)
    by_class: Dict[int, List[int]] = defaultdict(list)
    for idx in indices:
        y = int(dataset[idx][1])
        by_class[y].append(int(idx))

    kept = []
    for _, idxs in sorted(by_class.items()):
        rng.shuffle(idxs)
        kept.extend(idxs[: min(k, len(idxs))])
    rng.shuffle(kept)
    return kept


@torch.no_grad()
def extract_features(
    feature_extractor: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    feature_extractor.eval().to(device)
    features, labels = [], []
    for batch in loader:
        x, y = get_xy(batch)
        z = feature_extractor(x.to(device))
        features.append(z.cpu().numpy())
        labels.append(y.cpu().numpy())
    return np.concatenate(features, axis=0).astype("float64"), np.concatenate(labels)


def learn_gmms(
    features: np.ndarray,
    labels: np.ndarray,
    n_mixtures: int,
    cov_type: str,
    seed: int,
    tol: float,
    max_iter: int,
) -> List[GMMParams]:
    gmms: List[GMMParams] = []
    for label in sorted(np.unique(labels).tolist()):
        class_features = features[labels == label]
        if len(class_features) < n_mixtures:
            continue
        gmm = GaussianMixture(
            n_components=n_mixtures,
            covariance_type=cov_type,
            random_state=seed,
            tol=tol,
            max_iter=max_iter,
        )
        gmm.fit(class_features)
        gmms.append(
            GMMParams(
                label=int(label),
                means=gmm.means_.astype("float32"),
                weights=gmm.weights_.astype("float32"),
                covariances=gmm.covariances_.astype("float32"),
                num_samples=int(len(class_features)),
            )
        )
    return gmms


def sample_synthetic_features(
    gmms: List[GMMParams],
    n_mixtures: int,
    cov_type: str,
    seed: int,
    multiplier: float,
) -> TensorDataset:
    xs, ys = [], []
    for i, params in enumerate(gmms):
        gmm = GaussianMixture(
            n_components=n_mixtures,
            covariance_type=cov_type,
            random_state=seed + i,
        )
        gmm.means_ = params.means
        gmm.weights_ = params.weights
        gmm.covariances_ = params.covariances
        if cov_type == "spherical":
            gmm.precisions_cholesky_ = 1.0 / np.sqrt(gmm.covariances_)
        elif cov_type == "diag":
            gmm.precisions_cholesky_ = 1.0 / np.sqrt(gmm.covariances_)
        elif cov_type == "full":
            from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky

            gmm.precisions_cholesky_ = _compute_precision_cholesky(gmm.covariances_, cov_type)
        n = max(1, int(round(params.num_samples * multiplier)))
        syn_x, _ = gmm.sample(n)
        xs.append(torch.tensor(syn_x, dtype=torch.float32))
        ys.append(torch.full((n,), params.label, dtype=torch.long))
    return TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0))


def train_head(
    feature_dim: int,
    num_classes: int,
    synthetic_dataset: TensorDataset,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
) -> nn.Linear:
    set_global_seed(seed)
    head = nn.Linear(feature_dim, num_classes).to(device)
    loader = DataLoader(
        synthetic_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=make_torch_generator(seed + 777),
    )
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    head.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(head(x), y)
            loss.backward()
            opt.step()
    return head


@torch.no_grad()
def eval_head(
    feature_extractor: nn.Module,
    head: nn.Linear,
    loader: DataLoader,
    device: torch.device,
) -> float:
    feature_extractor.eval().to(device)
    head.eval().to(device)
    correct, total = 0, 0
    for batch in loader:
        x, y = get_xy(batch)
        logits = head(feature_extractor(x.to(device)))
        pred = logits.argmax(dim=1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


@torch.no_grad()
def eval_checkpoint(
    ckpt_dir: str,
    target_id: int,
    num_classes: int,
    loader: DataLoader,
    device: torch.device,
) -> Optional[float]:
    ckpt_path = os.path.join(ckpt_dir, f"client_{target_id}.pth")
    if not ckpt_dir or not os.path.exists(ckpt_path):
        return None
    model = get_resnet18(num_classes=num_classes, in_channels=3).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    correct, total = 0, 0
    for batch in loader:
        x, y = get_xy(batch)
        pred = model(x.to(device)).argmax(dim=1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def image_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def tensor_image_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def plain_image_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])


def build_domainnet(args):
    _, domains = parse_client_domain_map(args.client_domain_map)
    full_train = DomainNetDataset(
        root=args.domainnet_root,
        domains=domains,
        split="train",
        transform=image_transform(),
        num_classes=args.num_classes,
    )
    domain_indices = {d: [] for d in domains}
    for idx, (_, _, d) in enumerate(full_train.samples):
        domain_indices[d].append(idx)

    train_loaders = []
    for cid, domain in enumerate(domains):
        limited = limit_k_shot_per_class(full_train, domain_indices[domain], args.k_shot, args.seed + cid)
        train_loaders.append(DataLoader(
            Subset(full_train, limited),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
        ))

    test_loaders = []
    base_loaders = []
    for domain in domains:
        ds = DomainNetDataset(
            root=args.domainnet_root,
            domains=[domain],
            split=args.split,
            transform=image_transform(),
            num_classes=args.num_classes,
        )
        test_loaders.append(DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True))
        base_ds = DomainNetDataset(
            root=args.domainnet_root,
            domains=[domain],
            split=args.split,
            transform=plain_image_transform(),
            num_classes=args.num_classes,
        )
        base_loaders.append(DataLoader(base_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True))
    return domains, train_loaders, test_loaders, base_loaders


def build_pacs(args):
    _, domains = parse_client_domain_map(args.client_domain_map)
    train_loaders, test_loaders = [], []
    for cid, domain in enumerate(domains):
        train_ds = PACSH5DomainDataset(args.pacs_root, [domain], split="train", transform=tensor_image_transform(), label_offset=-1)
        limited = limit_k_shot_per_class(train_ds, range(len(train_ds)), args.k_shot, args.seed + cid)
        train_loaders.append(DataLoader(Subset(train_ds, limited), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True))
        test_ds = PACSH5DomainDataset(args.pacs_root, [domain], split=args.split, transform=tensor_image_transform(), label_offset=-1)
        test_loaders.append(DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True))
    return domains, train_loaders, test_loaders, test_loaders


def build_officehome(args):
    _, domains = parse_client_domain_map(args.client_domain_map)
    train_loaders, test_loaders = [], []
    for cid, domain in enumerate(domains):
        train_ds = OfficeHomeDomainDataset([domain], split="train", transform=image_transform())
        limited = limit_k_shot_per_class(train_ds, range(len(train_ds)), args.k_shot, args.seed + cid)
        train_loaders.append(DataLoader(Subset(train_ds, limited), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True))
        test_ds = OfficeHomeDomainDataset([domain], split=args.split, transform=image_transform())
        test_loaders.append(DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True))
    return domains, train_loaders, test_loaders, test_loaders


def build_data(args):
    if args.dataset == "domainnet":
        return build_domainnet(args)
    if args.dataset == "pacs":
        return build_pacs(args)
    if args.dataset == "officehome":
        return build_officehome(args)
    raise ValueError(args.dataset)


def main():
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
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--n_mixtures", type=int, default=1)
    ap.add_argument("--cov_type", type=str, default="spherical", choices=["spherical", "diag", "full"])
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--max_iter", type=int, default=10000)
    ap.add_argument("--server_epochs", type=int, default=50)
    ap.add_argument("--server_lr", type=float, default=1e-4)
    ap.add_argument("--server_batch_size", type=int, default=32)
    ap.add_argument("--synthetic_multiplier", type=float, default=1.0)
    ap.add_argument("--out_dir", type=str, default="./fedpft_results")
    ap.add_argument("--out_name", type=str, default="fedpft_results")
    args = ap.parse_args()

    set_global_seed(args.seed)
    device = torch.device(args.device)
    client_ids, domains = parse_client_domain_map(args.client_domain_map)
    domains, train_loaders, test_loaders, base_loaders = build_data(args)

    feature_extractor = ResNet18FeatureExtractor().to(device)
    all_gmms: List[GMMParams] = []
    for cid, loader in enumerate(train_loaders):
        features, labels = extract_features(feature_extractor, loader, device)
        all_gmms.extend(learn_gmms(
            features,
            labels,
            n_mixtures=args.n_mixtures,
            cov_type=args.cov_type,
            seed=args.seed + cid,
            tol=args.tol,
            max_iter=args.max_iter,
        ))

    if not all_gmms:
        raise RuntimeError("No GMMs were fitted; check k_shot and class coverage.")

    synthetic_dataset = sample_synthetic_features(
        all_gmms,
        n_mixtures=args.n_mixtures,
        cov_type=args.cov_type,
        seed=args.seed,
        multiplier=args.synthetic_multiplier,
    )
    head = train_head(
        feature_dim=feature_extractor.hidden_dimension,
        num_classes=args.num_classes,
        synthetic_dataset=synthetic_dataset,
        device=device,
        seed=args.seed,
        epochs=args.server_epochs,
        batch_size=args.server_batch_size,
        lr=args.server_lr,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    for target_id, domain, loader, base_loader in zip(client_ids, domains, test_loaders, base_loaders):
        acc_fedpft = eval_head(feature_extractor, head, loader, device)
        acc_base = eval_checkpoint(args.ckpt_dir, target_id, args.num_classes, base_loader, device)
        if acc_base is None:
            acc_base = 0.0
        results.append({
            "method": "FedPFT",
            "seed": int(args.seed),
            "target_id": int(target_id),
            "domain": domain,
            "split": args.split,
            "match_mode": "fedpft",
            "topk": 0,
            "alpha": 0.0,
            "align_mean_std": False,
            "inject_layers": "",
            "planned_bn_layers": 0,
            "acc_base": float(acc_base),
            "acc_fused": float(acc_fedpft),
            "delta": float(acc_fedpft - acc_base),
            "n_gmms": int(len(all_gmms)),
            "synthetic_samples": int(len(synthetic_dataset)),
        })
        print(f"[FedPFT] domain={domain} base={acc_base:.4f} fedpft={acc_fedpft:.4f} delta={acc_fedpft-acc_base:+.4f}")

    out_json = os.path.join(args.out_dir, f"{args.out_name}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": args.dataset,
            "method": "FedPFT",
            "seed": int(args.seed),
            "ckpt_dir": args.ckpt_dir,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    out_csv = os.path.join(args.out_dir, f"{args.out_name}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"[Saved] {out_json}")
    print(f"[Saved] {out_csv}")


if __name__ == "__main__":
    main()
