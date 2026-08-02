# data/PACS_HDF5_Dataset.py
import os
from typing import List, Tuple, Dict

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

import matplotlib.pyplot as plt


class PACSH5DomainDataset(Dataset):
    """
    PACS 的 HDF5 Dataset：
      文件命名: {domain}_{split}.hdf5
      split ∈ {train, val, test}
      hdf5 keys: images, labels

    返回格式对齐你的 trainer 读取习惯：
      (img_tensor, label_int, domain_str, sample_id_str)
    """

    def __init__(
        self,
        root: str,
        domains: List[str],
        split: str = "train",
        transform=None,
        label_offset: int = -1,  # labels 1..7 -> 0..6
    ):
        assert split in ["train", "val", "test"]
        self.root = root
        self.domains = domains
        self.split = split
        self.transform = transform
        self.label_offset = label_offset

        # global index -> (domain, local_index, h5_path)
        self.index: List[Tuple[str, int, str]] = []
        self._handles: Dict[str, h5py.File] = {}  # 延迟打开，适配 DataLoader worker

        for d in domains:
            h5_path = os.path.join(root, f"{d}_{split}.hdf5")
            if not os.path.exists(h5_path):
                raise FileNotFoundError(f"HDF5 not found: {h5_path}")

            with h5py.File(h5_path, "r") as f:
                if "images" not in f or "labels" not in f:
                    raise KeyError(f"{h5_path} must contain keys: images, labels")
                n = f["labels"].shape[0]

            for i in range(n):
                self.index.append((d, i, h5_path))

        print(f"[PACSH5DomainDataset] Loaded {len(self.index)} samples "
              f"from domains={domains}, split={split}")

    def __len__(self):
        return len(self.index)

    def _ensure_open(self, h5_path: str):
        # 每个进程/worker 内部独立打开句柄更安全
        if h5_path not in self._handles:
            self._handles[h5_path] = h5py.File(h5_path, "r")
        return self._handles[h5_path]

    def __getitem__(self, idx: int):
        domain, local_i, h5_path = self.index[idx]
        f = self._ensure_open(h5_path)

        x = f["images"][local_i]  # (H,W,C) e.g. (227,227,3) int16
        y_raw = int(f["labels"][local_i])
        y = y_raw + self.label_offset

        # HWC -> CHW, normalize to [0,1]
        x = torch.from_numpy(np.array(x)).permute(2, 0, 1).contiguous().float() / 255.0

        if self.transform is not None:
            x = self.transform(x)

        sample_id = f"{domain}:{local_i}"
        return x, y, domain, sample_id


def build_pacs_h5_client_loaders(
    root: str,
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
    full_dataset = PACSH5DomainDataset(
        root=root,
        domains=domains,
        split=split,
        transform=transform,
        label_offset=-1,
    )

    domain_to_global_indices = {d: [] for d in domains}
    for gidx, (d, local_i, h5_path) in enumerate(full_dataset.index):
        domain_to_global_indices[d].append(gidx)

    client_loaders = []
    client_indices = []

    for cid, d in enumerate(domains):
        idxs = domain_to_global_indices[d]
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
        print(f"[PACS-H5] Client {cid}: domain={d}, samples={len(idxs)}")

    return client_loaders, full_dataset, client_indices


# -----------------------------
# 统计与可视化（PACS-H5 专用）
# -----------------------------
def compute_partition_stats_pacs_h5(dataset: PACSH5DomainDataset, client_indices: List[List[int]]):
    """
    返回：
      domain_counts: [num_clients, num_domains]
      class_counts:  [num_clients, num_classes_used]
      domains:       List[str]
      class_ids:     List[int]
    """
    domains = sorted(list({dataset.index[i][0] for i in range(len(dataset))}))
    domain_to_id = {d: k for k, d in enumerate(domains)}
    num_clients = len(client_indices)

    domain_counts = np.zeros((num_clients, len(domains)), dtype=int)

    # domain counts
    for cid, idxs in enumerate(client_indices):
        for gidx in idxs:
            d, _, _ = dataset.index[gidx]
            domain_counts[cid, domain_to_id[d]] += 1

    # class counts（访问 label）
    class_set = set()
    labels_by_client: List[List[int]] = [[] for _ in range(num_clients)]

    for cid, idxs in enumerate(client_indices):
        for gidx in idxs:
            _, local_i, h5_path = dataset.index[gidx]
            f = dataset._ensure_open(h5_path)
            y = int(f["labels"][local_i]) + dataset.label_offset
            labels_by_client[cid].append(y)
            class_set.add(y)

    class_ids = sorted(list(class_set))
    class_to_id = {c: k for k, c in enumerate(class_ids)}
    class_counts = np.zeros((num_clients, len(class_ids)), dtype=int)

    for cid in range(num_clients):
        for y in labels_by_client[cid]:
            class_counts[cid, class_to_id[y]] += 1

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
    plt.figure(figsize=(min(12, num_classes / 2 + 2), 4 + num_clients))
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


def preview_client_samples(dataset: PACSH5DomainDataset, client_indices: List[List[int]], cid: int, k: int = 5):
    print(f"\n[Preview] Client {cid} total={len(client_indices[cid])}")
    for t, gidx in enumerate(client_indices[cid][:k]):
        d, local_i, h5_path = dataset.index[gidx]
        f = dataset._ensure_open(h5_path)
        y_raw = int(f["labels"][local_i])
        y = y_raw + dataset.label_offset
        print(f"  #{t}: domain={d}, local_i={local_i}, label_raw={y_raw}, label_used={y}, h5={os.path.basename(h5_path)}")
