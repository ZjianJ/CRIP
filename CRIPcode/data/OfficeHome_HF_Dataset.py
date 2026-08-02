# data/OfficeHome_HF_Dataset.py
import os
from typing import List, Tuple, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

import matplotlib.pyplot as plt
from datasets import load_dataset


# -----------------------------
# 全局：加载一次 HF dataset
# -----------------------------
# flwrlabs/office-home: DatasetDict({ train: ... }) with columns: image (PIL), domain (str), label (int)
_DS = load_dataset("flwrlabs/office-home")
_BASE = _DS["train"]


def _safe_train_val_test_split(ds, seed=42, test_size=0.2):
    """
    由于 HF 上只有 train split，这里在每个 domain 内部做固定随机拆分：
      train: 80%
      val:   10%
      test:  10%
    尽量 stratify_by_column="label"；如果你的 datasets 版本不支持会自动降级。
    """
    try:
        tmp = ds.train_test_split(test_size=test_size, seed=seed, stratify_by_column="label")
    except TypeError:
        tmp = ds.train_test_split(test_size=test_size, seed=seed)

    ds_train = tmp["train"]
    ds_tmp = tmp["test"]

    try:
        tmp2 = ds_tmp.train_test_split(test_size=0.5, seed=seed, stratify_by_column="label")
    except TypeError:
        tmp2 = ds_tmp.train_test_split(test_size=0.5, seed=seed)

    ds_val = tmp2["train"]
    ds_test = tmp2["test"]
    return {"train": ds_train, "val": ds_val, "test": ds_test}


# 预先把每个 domain 的 split 缓存好，避免每次 __getitem__ 重新 filter/split
_DOMAIN_SPLITS: Dict[str, Dict[str, object]] = {}
_ALL_DOMAINS = sorted(list(set(_BASE["domain"])))

for d in _ALL_DOMAINS:
    dset = _BASE.filter(lambda x: x["domain"] == d)
    _DOMAIN_SPLITS[d] = _safe_train_val_test_split(dset, seed=42, test_size=0.2)


class OfficeHomeDomainDataset(Dataset):
    """
    返回格式对齐你的 trainer：
      (img_tensor, label_int, domain_str, sample_id_str)

    HF 样本字段：
      - image: PIL
      - domain: str
      - label: int (0..64)
    """

    def __init__(self, domains: List[str], split: str = "train", transform=None):
        assert split in ["train", "val", "test"]
        self.domains = domains
        self.split = split
        self.transform = transform

        # 拼接多个 domain 的 split
        self._shards: List[Tuple[str, object]] = []
        self._cum_lens: List[int] = []

        total = 0
        for d in domains:
            if d not in _DOMAIN_SPLITS:
                raise ValueError(f"Unknown domain={d}. Available: {_ALL_DOMAINS}")
            shard = _DOMAIN_SPLITS[d][split]
            self._shards.append((d, shard))
            total += len(shard)
            self._cum_lens.append(total)

        print(f"[OfficeHomeDomainDataset] Loaded {len(self)} samples "
              f"from domains={domains}, split={split}")

    def __len__(self):
        return self._cum_lens[-1] if self._cum_lens else 0

    def _locate(self, idx: int):
        # idx -> which shard + local idx
        for shard_i, cum in enumerate(self._cum_lens):
            if idx < cum:
                prev = 0 if shard_i == 0 else self._cum_lens[shard_i - 1]
                local = idx - prev
                domain, shard = self._shards[shard_i]
                return domain, shard, local
        raise IndexError(idx)

    def __getitem__(self, idx: int):
        domain, shard, local = self._locate(idx)
        row = shard[local]
        img = row["image"]  # PIL
        y = int(row["label"])

        if self.transform is not None:
            x = self.transform(img)
        else:
            # 最小兜底：转 Tensor
            from torchvision.transforms import functional as F
            x = F.to_tensor(img)

        sample_id = f"{domain}:{local}"
        return x, y, domain, sample_id


def build_officehome_client_loaders(
    domains: List[str],
    split: str,
    batch_size: int,
    transform=None,
    num_workers: int = 0,
    pin_memory: bool = True,
    shuffle_train: bool = True,
):
    """
    一域一客户端：client_i <-> domains[i]
    返回：client_loaders, full_dataset, client_indices
    """
    full_dataset = OfficeHomeDomainDataset(domains=domains, split=split, transform=transform)

    # 因为 full_dataset 本身就是按 domains 顺序拼起来的，所以 indices 可以直接切片得到
    client_indices = []
    client_loaders = []

    start = 0
    for cid, d in enumerate(domains):
        shard_len = len(_DOMAIN_SPLITS[d][split])
        idxs = list(range(start, start + shard_len))
        client_indices.append(idxs)

        subset = Subset(full_dataset, idxs)
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=(shuffle_train and split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        client_loaders.append(loader)
        print(f"[OfficeHome-HF] Client {cid}: domain={d}, samples={len(idxs)}")

        start += shard_len

    return client_loaders, full_dataset, client_indices


# -----------------------------
# 统计与可视化
# -----------------------------
def compute_partition_stats_officehome(dataset: OfficeHomeDomainDataset, client_indices: List[List[int]]):
    domains = dataset.domains[:]  # 按传入顺序
    domain_to_id = {d: k for k, d in enumerate(domains)}
    num_clients = len(client_indices)

    # domain counts: 每 client 只会有一个 domain（one-domain-per-client），这里仍给出矩阵
    domain_counts = np.zeros((num_clients, len(domains)), dtype=int)

    # class counts
    # Office-Home label 是 0..64
    class_ids = list(range(65))
    class_to_id = {c: c for c in class_ids}
    class_counts = np.zeros((num_clients, len(class_ids)), dtype=int)

    for cid, idxs in enumerate(client_indices):
        for gidx in idxs:
            _, y, d, _ = dataset[gidx]
            domain_counts[cid, domain_to_id[d]] += 1
            class_counts[cid, class_to_id[int(y)]] += 1

    return domain_counts, class_counts, domains, class_ids


def plot_domain_partition(domain_counts, domains, title, save_path):
    num_clients, num_domains = domain_counts.shape
    x = np.arange(num_clients)
    bottom = np.zeros(num_clients)

    plt.figure(figsize=(8, 5))
    for d in range(num_domains):
        plt.bar(x, domain_counts[:, d], bottom=bottom, label=domains[d])
        bottom += domain_counts[:, d]
    plt.xlabel("Client ID")
    plt.ylabel("Number of samples")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Plot] Domain partition saved to: {save_path}")


def plot_class_partition_heatmap(class_counts, class_ids, title, save_path, vmax=None):
    num_clients, num_classes = class_counts.shape
    plt.figure(figsize=(min(14, num_classes / 2 + 2), 4 + num_clients))
    plt.imshow(class_counts, aspect="auto", cmap="viridis", vmax=vmax)
    plt.colorbar(label="Number of samples")
    plt.yticks(range(num_clients), [f"Client {i}" for i in range(num_clients)])
    plt.xticks(range(num_classes), class_ids, rotation=90)
    plt.xlabel("Class ID")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Plot] Class heatmap saved to: {save_path}")


def preview_client_samples(dataset: OfficeHomeDomainDataset, client_indices: List[List[int]], cid: int, k: int = 5):
    print(f"\n[Preview] Client {cid} total={len(client_indices[cid])}")
    for t, gidx in enumerate(client_indices[cid][:k]):
        _, y, d, sid = dataset[gidx]
        print(f"  #{t}: domain={d}, label={int(y)}, sample_id={sid}")
