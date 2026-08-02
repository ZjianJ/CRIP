# data/DomainNet_Dataset.py
from typing import List, Tuple
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_cifar10_datasets(root: str = "./data"):
    """
    返回 CIFAR-10 的 train_dataset 和 test_dataset。
    """
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010),
        ),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010),
        ),
    ])

    train_dataset = datasets.CIFAR10(
        root=root, train=True, download=True, transform=transform_train
    )
    test_dataset = datasets.CIFAR10(
        root=root, train=False, download=True, transform=transform_test
    )
    return train_dataset, test_dataset


def split_dataset_iid(
    train_dataset,
    num_clients: int,
) -> List[Subset]:
    """
    把训练集简单地按索引平均切成 num_clients 份（IID 简单版本）。

    输出：长度为 num_clients 的 Subset 列表。
    """
    num_samples = len(train_dataset)
    indices = torch.randperm(num_samples).tolist()  # 打乱索引

    # 每个 client 拿到的样本数（最后一个 client 多一点也无所谓）
    shard_size = num_samples // num_clients
    subsets = []

    for cid in range(num_clients):
        start = cid * shard_size
        if cid == num_clients - 1:
            end = num_samples
        else:
            end = (cid + 1) * shard_size

        subset_indices = indices[start:end]
        subsets.append(Subset(train_dataset, subset_indices))

    return subsets


def build_dataloaders_for_clients(
    num_clients: int,
    batch_size: int = 128,
    root: str = "./data",
) -> Tuple[List[DataLoader], DataLoader]:
    """
    对外接口：
      - 返回 num_clients 个 client 的 train_loader 列表
      - 以及一个共享的 test_loader（全局测试使用）
    """
    train_dataset, test_dataset = get_cifar10_datasets(root)

    train_subsets = split_dataset_iid(train_dataset, num_clients=num_clients)

    train_loaders = [
        DataLoader(subset, batch_size=batch_size, shuffle=True, num_workers=2)
        for subset in train_subsets
    ]

    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=2)

    return train_loaders, test_loader
