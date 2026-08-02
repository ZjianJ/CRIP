# data/DomainNet_Dataset.py
import os
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from collections import Counter
from typing import List, Dict, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------------
# 1. 基础 Dataset：读取某些域 + train/test txt
# --------------------------------------------------------
class DomainNetDataset(Dataset):
    """
    通用的 DomainNet 数据集封装。

    - 支持一次性加载多个域（domains）
    - 使用官方提供的 xxx_train.txt / xxx_test.txt
    - 格式：<relative_path> <label_id>
        例如: clipart/aircraft_carrier/clipart_001_000005.jpg 0
    """

    def __init__(
        self,
        root: str,
        domains: List[str],
        split: str = "train",  # "train" or "test"
        transform=None,
        num_classes: Optional[int] = None,
        allowed_classes: Optional[List[int]] = None,
    ):
        """
        :param root: DomainNet 根目录（你截图里那个路径，例如: "D:/code/DomainNet"）
        :param domains: 需要加载的域列表，例如 ["clipart", "real"]
        :param split: "train" 或 "test"
        :param transform: 图像变换（torchvision.transforms）
        :param num_classes: 如果不为 None，只保留标签 id < num_classes 的样本
        :param allowed_classes: 如果给定一个 class id 列表，则只保留这些类别
                                （优先级高于 num_classes）
        """
        assert split in ["train", "test"]
        self.root = root
        self.domains = domains
        self.split = split
        self.transform = transform

        # 收集所有样本元信息：[ (img_path, label, domain), ... ]
        self.samples: List[Tuple[str, int, str]] = []

        for d in domains:
            txt_name = f"{d}_{split}.txt"  # 如 "clipart_train.txt"
            txt_path = os.path.join(root, txt_name)
            if not os.path.exists(txt_path):
                raise FileNotFoundError(f"{txt_path} not found")

            with open(txt_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rel_path, label_str = line.split()
                    label = int(label_str)

                    # 类别过滤逻辑
                    if allowed_classes is not None:
                        if label not in allowed_classes:
                            continue
                    elif num_classes is not None:
                        if label >= num_classes:
                            continue

                    img_path = os.path.join(root, rel_path)  # 相对路径 → 绝对路径
                    self.samples.append((img_path, label, d))

        print(f"[DomainNetDataset] Loaded {len(self.samples)} samples "
              f"from domains={domains}, split={split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label, domain = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label, domain, img_path  # 额外返回 domain 和 path，便于调试/可视化



# --------------------------------------------------------
# 2. 不同的划分策略 （IID / non-IID）
# --------------------------------------------------------
#全局 IID 划分
def partition_global_iid(
    dataset: DomainNetDataset,
    num_clients: int,
    seed: int = 42,
) -> List[List[int]]:
    """
    全局 IID：
      - 不看 domain、不看 class，直接把所有 sample 打乱
      - 等分给各个 client
    """
    rng = np.random.RandomState(seed)
    all_indices = np.arange(len(dataset))
    rng.shuffle(all_indices)

    shard_size = len(all_indices) // num_clients
    client_indices: List[List[int]] = []
    for k in range(num_clients):
        start = k * shard_size
        end = (k + 1) * shard_size if k < num_clients - 1 else len(all_indices)
        client_indices.append(all_indices[start:end].tolist())

    for k in range(num_clients):
        print(f"[GlobalIID] Client {k}: {len(client_indices[k])} samples")

    return client_indices
#域间 non-IID 划分，类别近似 IID
def partition_domain_dirichlet(
    dataset: DomainNetDataset,
    num_clients: int,
    alpha_domain: float = 1.0,
    seed: int = 42,
    balance_n: bool = False,
) -> List[List[int]]:
    """
    域间 non-IID，类别近似 IID：

      - 按 domain 分组样本
      - 对每个 domain，使用 Dirichlet(alpha_domain) 把该域样本分给各客户端
      - 不在类别维度上额外做 Dirichlet

    alpha_domain 越小（比如 0.1），某些 client 会高度偏向某几个域；
    alpha_domain 越大（比如 10），域分布越接近 IID。
    """
    rng = np.random.RandomState(seed)

    domain_to_indices: Dict[str, List[int]] = {}
    for idx, sample in enumerate(dataset.samples):
        domain = sample[2]           # (path, label, domain)
        domain_to_indices.setdefault(domain, []).append(idx)

    domains = sorted(domain_to_indices.keys())
    print(f"[DomainDirichlet] Domains in dataset: {domains}")

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for d in domains:
        indices = domain_to_indices[d]
        rng.shuffle(indices)
        n = len(indices)

        proportions = rng.dirichlet(alpha_domain * np.ones(num_clients))
        counts = (proportions * n).astype(int)
        diff = n - counts.sum()
        counts[0] += diff

        start = 0
        for k in range(num_clients):
            cnt = counts[k]
            if cnt <= 0:
                continue
            part = indices[start:start + cnt]
            client_indices[k].extend(part)
            start += cnt

    # 可选：强制每个 client 样本数一样（截断到最小值）
    if balance_n:
        lengths = [len(idxs) for idxs in client_indices]
        min_len = min(lengths)
        print(f"[DomainDirichlet] balance_n=True -> truncate all to {min_len}")
        rng2 = np.random.RandomState(seed + 1)
        for k in range(num_clients):
            idxs = client_indices[k]
            if len(idxs) > min_len:
                chosen = rng2.choice(idxs, size=min_len, replace=False)
                client_indices[k] = chosen.tolist()

    for k in range(num_clients):
        rng.shuffle(client_indices[k])
        print(f"[DomainDirichlet] Client {k}: {len(client_indices[k])} samples")

    return client_indices
#类别non-IID划分，域间近似 IID
def partition_class_dirichlet(
    dataset: DomainNetDataset,
    num_clients: int,
    alpha_class: float = 1.0,
    seed: int = 42,
    balance_n: bool = False,
) -> List[List[int]]:
    """
    类别 non-IID，域间近似 IID：

      - 按 label 分组样本
      - 对每个 label，使用 Dirichlet(alpha_class) 把该类样本分给各客户端
      - 不在 domain 维度上额外做偏置

    alpha_class 越小（0.1），每个 client 会偏向部分类别；
    alpha_class 越大（10），类别分布越接近 IID。
    """
    rng = np.random.RandomState(seed)

    class_to_indices: Dict[int, List[int]] = {}
    for idx, sample in enumerate(dataset.samples):
        label = sample[1]  # (path, label, domain)
        class_to_indices.setdefault(label, []).append(idx)

    all_classes = sorted(class_to_indices.keys())
    print(f"[ClassDirichlet] Num classes in dataset: {len(all_classes)}")

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for c in all_classes:
        indices = class_to_indices[c]
        rng.shuffle(indices)
        n = len(indices)

        proportions = rng.dirichlet(alpha_class * np.ones(num_clients))
        counts = (proportions * n).astype(int)
        diff = n - counts.sum()
        counts[0] += diff

        start = 0
        for k in range(num_clients):
            cnt = counts[k]
            if cnt <= 0:
                continue
            part = indices[start:start + cnt]
            client_indices[k].extend(part)
            start += cnt

    if balance_n:
        lengths = [len(idxs) for idxs in client_indices]
        min_len = min(lengths)
        print(f"[ClassDirichlet] balance_n=True -> truncate all to {min_len}")
        rng2 = np.random.RandomState(seed + 1)
        for k in range(num_clients):
            idxs = client_indices[k]
            if len(idxs) > min_len:
                chosen = rng2.choice(idxs, size=min_len, replace=False)
                client_indices[k] = chosen.tolist()

    for k in range(num_clients):
        rng.shuffle(client_indices[k])
        print(f"[ClassDirichlet] Client {k}: {len(client_indices[k])} samples")

    return client_indices
#全局non-IID划分，域间和类别都非IID
def partition_domain_class_dirichlet(
    dataset: DomainNetDataset,
    num_clients: int,
    alpha_both: float = 1.0,
    seed: int = 42,
    balance_n: bool = False,
) -> List[List[int]]:
    """
    域 & 类都 non-IID：

      - 按 (domain, label) 这个二元组分组
      - 对每个组，用 Dirichlet(alpha_both) 划分到各客户端

    这样：
      - 如果 alpha_both 小，各 client 在“某些域+某些类组合”上会极度不平衡
      - alpha_both 大，整体靠近 IID
    """
    rng = np.random.RandomState(seed)

    group_to_indices: Dict[Tuple[str, int], List[int]] = {}
    for idx, sample in enumerate(dataset.samples):
        path, label, domain = sample
        key = (domain, label)
        group_to_indices.setdefault(key, []).append(idx)

    groups = sorted(group_to_indices.keys())
    print(f"[DomainClassDirichlet] Num (domain,class) groups: {len(groups)}")

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for key in groups:
        indices = group_to_indices[key]
        rng.shuffle(indices)
        n = len(indices)

        proportions = rng.dirichlet(alpha_both * np.ones(num_clients))
        counts = (proportions * n).astype(int)
        diff = n - counts.sum()
        counts[0] += diff

        start = 0
        for k in range(num_clients):
            cnt = counts[k]
            if cnt <= 0:
                continue
            part = indices[start:start + cnt]
            client_indices[k].extend(part)
            start += cnt

    if balance_n:
        lengths = [len(idxs) for idxs in client_indices]
        min_len = min(lengths)
        print(f"[DomainClassDirichlet] balance_n=True -> truncate all to {min_len}")
        rng2 = np.random.RandomState(seed + 1)
        for k in range(num_clients):
            idxs = client_indices[k]
            if len(idxs) > min_len:
                chosen = rng2.choice(idxs, size=min_len, replace=False)
                client_indices[k] = chosen.tolist()

    for k in range(num_clients):
        rng.shuffle(client_indices[k])
        print(f"[DomainClassDirichlet] Client {k}: {len(client_indices[k])} samples")

    return client_indices

#单域数据策略
def partition_single_domain_random(
    dataset: DomainNetDataset,
    num_clients: int,
    seed: int = 42,
    balance_n: bool = False,
) -> Tuple[List[List[int]], List[str]]:
    """
    每个客户端随机选择一个域，且该客户端的所有样本都来自这个域。

    规则：
      - 先按 domain 分组所有样本
      - 按客户端顺序：
          * 从当前“可用域列表”中随机选一个域分配给该客户端
          * 选中后，将该域从可用列表中暂时删除，防止下一个客户端选到同一个域
          * 如果可用列表为空，则重新用所有域重建可用列表（再随机）
      - 对于每个域，将该域的样本在分配到该域的客户端之间平均切分
      - 最终每个 client 只包含一个域的数据（但是多个 client 可以共享同一个域，只是是在“用完所有域之后”才会重复）

    注意：
      - 这里仍然保证各个 client 的样本是“互不重叠”的（同一样本不会给两个 client）
      - 如果 num_clients 特别大，某些域样本很少，有可能出现某个 client 分到 0 个样本，
        建议 num_clients 不要远大于 域的数量，或者关掉 balance_n。
    """
    rng = np.random.RandomState(seed)

    # 1. 按 domain 分组样本
    domain_to_indices: Dict[str, List[int]] = {}
    for idx, sample in enumerate(dataset.samples):
        domain = sample[2]  # (path, label, domain)
        domain_to_indices.setdefault(domain, []).append(idx)

    domains = sorted(domain_to_indices.keys())
    num_domains = len(domains)
    print(f"[SingleDomainRandom] Domains in dataset: {domains}")
    print(f"[SingleDomainRandom] Num domains = {num_domains}, num_clients = {num_clients}")

    if num_clients <= 0:
        raise ValueError("num_clients must be > 0")

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    # 2. 依次给每个 client 随机分配一个域
    client_to_domain: List[str] = []
    available_domains = domains.copy()

    for cid in range(num_clients):
        if not available_domains:
            # 所有域都被分配过一轮了，重新开始一轮
            available_domains = domains.copy()

        # 从可用列表中随机选一个域
        d_idx = rng.randint(len(available_domains))
        d = available_domains.pop(d_idx)
        client_to_domain.append(d)

    print(f"[SingleDomainRandom] client_to_domain mapping: {client_to_domain}")

    # 3. 根据 client_to_domain 构建 domain -> [client_ids]
    domain_to_clients: Dict[str, List[int]] = {d: [] for d in domains}
    for cid, d in enumerate(client_to_domain):
        domain_to_clients[d].append(cid)

    # 4. 对每个域，将它的样本平均切给分配到该域的客户端
    for d in domains:
        indices = domain_to_indices[d]
        rng.shuffle(indices)
        assigned_clients = domain_to_clients[d]

        if len(assigned_clients) == 0:
            # 理论上不会发生，但防御一下
            print(f"[SingleDomainRandom] WARNING: domain {d} has no assigned clients.")
            continue

        n = len(indices)
        m = len(assigned_clients)

        base = n // m
        rem = n % m

        start = 0
        for j, cid in enumerate(assigned_clients):
            # 前 rem 个 client 多拿 1 个样本
            take = base + (1 if j < rem else 0)
            if take <= 0:
                # 极端情况：如果样本极少而 client 很多，有可能出现 take=0
                print(f"[SingleDomainRandom] WARNING: client {cid} assigned to domain {d} "
                      f"but gets 0 samples (n={n}, m={m}).")
                continue
            part = indices[start:start + take]
            client_indices[cid].extend(part)
            start += take

    # 5. 可选：强制每个 client 样本数一样（截断到最小值）
    if balance_n:
        lengths = [len(idxs) for idxs in client_indices]
        min_len = min(lengths) if lengths else 0
        print(f"[SingleDomainRandom] balance_n=True -> truncate all to {min_len}")
        rng2 = np.random.RandomState(seed + 1)
        if min_len > 0:
            for k in range(num_clients):
                idxs = client_indices[k]
                if len(idxs) > min_len:
                    chosen = rng2.choice(idxs, size=min_len, replace=False)
                    client_indices[k] = chosen.tolist()
        else:
            print("[SingleDomainRandom] WARNING: min_len == 0, "
                  "some clients may have 0 samples, consider adjusting num_clients or data filtering.")

    # 6. 打印每个 client 的样本数以及对应 domain
    for k in range(num_clients):
        rng.shuffle(client_indices[k])
        d = client_to_domain[k]
        print(f"[SingleDomainRandom] Client {k}: domain = {d}, num_samples = {len(client_indices[k])}")

    return client_indices, client_to_domain


def partition_independent_domain_class_n(
    dataset: DomainNetDataset,
    client_domains: List[List[str]],
    n_per_class: int,
    num_classes: Optional[int] = None,
    allowed_classes: Optional[List[int]] = None,
    seed: int = 42,
    with_replacement_if_insufficient: bool = True,
) -> List[List[int]]:
    """
    每个客户端在其指定 domain 上独立随机采样：
      - 对每个类别采样 n_per_class 个样本
      - 客户端之间允许重叠（同一样本可以被多个客户端采到）
      - 若某类样本不足：
          * with_replacement_if_insufficient=True: 允许放回采样补足
          * False: 只采到有的数量（可能 < n_per_class）

    参数:
      client_domains: length = num_clients；每个元素是该 client 可用的域列表
      num_classes / allowed_classes: 跟 Dataset 的过滤一致，指明要采哪些类
    返回:
      client_indices: List[List[int]]，每个 client 的样本索引（可重叠）
    """
    rng = np.random.RandomState(seed)

    # 1) 确定要采样的类别集合
    if allowed_classes is not None:
        class_ids = list(allowed_classes)
    elif num_classes is not None:
        class_ids = list(range(num_classes))
    else:
        # dataset 里出现的所有类
        class_ids = sorted({label for _, label, _ in dataset.samples})

    # 2) 建索引池：domain -> class -> [indices...]
    # 只用 dataset.samples 里已经过滤后的样本（DomainNetDataset 已按 num_classes/allowed_classes 过滤）
    pool: Dict[str, Dict[int, List[int]]] = {}
    for idx, (_, label, domain) in enumerate(dataset.samples):
        pool.setdefault(domain, {}).setdefault(label, []).append(idx)

    # 3) 对每个 client 独立采样
    client_indices: List[List[int]] = []
    for cid, doms in enumerate(client_domains):
        chosen: List[int] = []
        for c in class_ids:
            # 汇总该 client 可用 domain 中该类的所有样本
            candidates: List[int] = []
            for d in doms:
                candidates.extend(pool.get(d, {}).get(c, []))

            if len(candidates) == 0:
                # 这个 client 在这些域里，这个类完全没有
                # 直接跳过（最终该类为 0）
                continue

            if len(candidates) >= n_per_class:
                picked = rng.choice(candidates, size=n_per_class, replace=False).tolist()
            else:
                if with_replacement_if_insufficient:
                    picked = rng.choice(candidates, size=n_per_class, replace=True).tolist()
                else:
                    picked = rng.choice(candidates, size=len(candidates), replace=False).tolist()

            chosen.extend(picked)

        rng.shuffle(chosen)
        client_indices.append(chosen)

        # 打印一个简要统计
        print(f"[IndepSample] Client {cid}: domains={doms}, total={len(chosen)} "
              f"(target approx={len(class_ids)*n_per_class})")

    return client_indices
# --------------------------------------------------------
# 3. 构造客户端 DataLoader + 统计与可视化
# --------------------------------------------------------
def build_domainnet_client_loaders(
    root: str,
    domains: List[str],
    split: str,
    num_clients: int,
    batch_size: int,
    transform=None,
    num_classes: Optional[int] = None,
    allowed_classes: Optional[List[int]] = None,
    partition_mode: str = "global_iid",
    alpha_domain: float = 1.0,
    alpha_class: float = 1.0,
    seed: int = 42,
    balance_n: bool = False,

    # 新增：独立采样需要的参数
    client_domains: Optional[List[List[str]]] = None,
    n_per_class: Optional[int] = None,
    with_replacement_if_insufficient: bool = True,
) -> Tuple[List[DataLoader], DomainNetDataset, List[List[int]], Optional[List[str]]]:
    """
    返回统一 4 项：
      client_loaders, full_dataset, client_indices, client_to_domain
    其中 client_to_domain 只有 single_domain_random 模式才有，否则为 None
    """
    full_dataset = DomainNetDataset(
        root=root,
        domains=domains,
        split=split,
        transform=transform,
        num_classes=num_classes,
        allowed_classes=allowed_classes,
    )

    client_to_domain = None  # 统一定义

    if partition_mode == "global_iid":
        client_indices = partition_global_iid(
            dataset=full_dataset,
            num_clients=num_clients,
            seed=seed,
        )

    elif partition_mode == "domain_noniid_class_iid":
        client_indices = partition_domain_dirichlet(
            dataset=full_dataset,
            num_clients=num_clients,
            alpha_domain=alpha_domain,
            seed=seed,
            balance_n=balance_n,
        )

    elif partition_mode == "domain_iid_class_noniid":
        client_indices = partition_class_dirichlet(
            dataset=full_dataset,
            num_clients=num_clients,
            alpha_class=alpha_class,
            seed=seed,
            balance_n=balance_n,
        )

    elif partition_mode == "both_noniid":
        client_indices = partition_domain_class_dirichlet(
            dataset=full_dataset,
            num_clients=num_clients,
            alpha_both=alpha_class,
            seed=seed,
            balance_n=balance_n,
        )

    elif partition_mode == "single_domain_random":
        client_indices, client_to_domain = partition_single_domain_random(
            dataset=full_dataset,
            num_clients=num_clients,
            seed=seed,
            balance_n=balance_n,
        )

    elif partition_mode == "indep_domain_class_n":
        assert client_domains is not None, "client_domains must be provided for indep_domain_class_n"
        assert n_per_class is not None and n_per_class > 0, "n_per_class must be a positive int"

        # 可选：检查 client_domains 长度
        assert len(client_domains) == num_clients, "len(client_domains) must equal num_clients"

        client_indices = partition_independent_domain_class_n(
            dataset=full_dataset,
            client_domains=client_domains,
            n_per_class=n_per_class,
            num_classes=num_classes,
            allowed_classes=allowed_classes,
            seed=seed,
            with_replacement_if_insufficient=with_replacement_if_insufficient,
        )

    else:
        raise ValueError(f"Unknown partition_mode: {partition_mode}")

    client_loaders: List[DataLoader] = []
    for k in range(num_clients):
        subset = Subset(full_dataset, client_indices[k])
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,          
            num_workers=4,
            pin_memory=True,
        )
        client_loaders.append(loader)

    return client_loaders, full_dataset, client_indices, client_to_domain



def compute_partition_stats(
    dataset: DomainNetDataset,
    client_indices: List[List[int]],
):
    """
    统计划分结果：
      - 每个 client 在每个 domain 上拿到多少样本:  domain_counts[client, domain]
      - 每个 client 在每个 class 上拿到多少样本:   class_counts[client, class_id]

    返回:
        domain_counts: [num_clients, num_domains]
        class_counts:  [num_clients, num_classes_used]
        domains:       List[str]，按列顺序对应 domain_counts 的第二维
        classes:       List[int]，按列顺序对应 class_counts 的第二维
    """
    # 1）从 samples 中收集实际出现过的 domain 和 class
    #    self.samples 里的每个元素是 (img_path, label, domain)
    domains = sorted({d for _, _, d in dataset.samples})
    domain_to_id = {d: i for i, d in enumerate(domains)}

    class_ids = sorted({label for _, label, _ in dataset.samples})
    class_to_id = {c: i for i, c in enumerate(class_ids)}

    num_clients = len(client_indices)
    num_domains = len(domains)
    num_classes_used = len(class_ids)

    domain_counts = np.zeros((num_clients, num_domains), dtype=int)
    class_counts = np.zeros((num_clients, num_classes_used), dtype=int)

    # 2）遍历每个 client 的索引，累计 domain & class 计数
    for cid, indices in enumerate(client_indices):
        for idx in indices:
            _, label, domain = dataset.samples[idx]
            d_id = domain_to_id[domain]
            c_id = class_to_id[label]

            domain_counts[cid, d_id] += 1
            class_counts[cid, c_id] += 1

    return domain_counts, class_counts, domains, class_ids

def compute_global_class_hist(
    dataset: DomainNetDataset,
    top_k: int = 10,
):
    """
    统计整个 dataset 中每个类别的样本数量，并返回排好序的结果。

    返回:
        class_counts_dict: dict[label_id -> count]
        sorted_class_counts: List[(label_id, count)]，按 count 从大到小排序
        topk: List[(label_id, count)]，取前 top_k 个
    """
    # dataset.samples 里的每个元素是 (img_path, label, domain)
    label_counter = Counter(label for _, label, _ in dataset.samples)

    # 转成普通 dict 方便查看 / 保存
    class_counts_dict = dict(label_counter)

    # 按数量从大到小排序
    sorted_class_counts = sorted(
        class_counts_dict.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    topk = sorted_class_counts[:top_k]

    print(f"[GlobalClassHist] Total classes used: {len(class_counts_dict)}")
    print(f"[GlobalClassHist] Top-{top_k} classes (label, count):")
    for label, cnt in topk:
        print(f"  Class {label}: {cnt} samples")

    return class_counts_dict, sorted_class_counts, topk
def compute_domain_class_hist(
    dataset: DomainNetDataset,
    top_k: int = 5,
):
    """
    统计每个 domain 内部的类别样本数，并输出每个域 top-K 类别。

    返回:
        domain_class_counts: Dict[domain -> Dict[label_id -> count]]
    """
    # 先按 domain 分组 (label 列表)
    domain_to_labels: Dict[str, List[int]] = {}
    for _, label, domain in dataset.samples:
        domain_to_labels.setdefault(domain, []).append(label)

    domain_class_counts: Dict[str, Dict[int, int]] = {}

    for d, labels in domain_to_labels.items():
        counter = Counter(labels)
        domain_class_counts[d] = dict(counter)

        sorted_counts = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        topk = sorted_counts[:top_k]

        print(f"\n[DomainClassHist] Domain = {d}")
        print(f"  Num classes in this domain: {len(counter)}")
        print(f"  Top-{top_k} classes (label, count):")
        for label, cnt in topk:
            print(f"    Class {label}: {cnt} samples")

    return domain_class_counts


def plot_domain_partition(
    domain_counts: np.ndarray,
    domains: List[str],
    title: str = "Domain distribution per client",
    save_path: str = "domain_partition.png",  
):
    """
    可视化每个 client 从各个域拿到的样本数（堆叠柱状图），只保存图片，不展示。
    """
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

    # 只保存，不展示
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Plot] Domain partition figure saved to: {save_path}")


def plot_class_partition_heatmap(
    class_counts: np.ndarray,
    class_ids: List[int],
    title: str = "Class distribution per client",
    vmax: float = None,
    save_path: str = "class_partition_heatmap.png",  
):
    """
    client x class 的热力图，只保存图片，不展示。
    """
    num_clients, num_classes = class_counts.shape

    plt.figure(figsize=(min(12, num_classes / 3 + 2), 4 + num_clients))

    plt.imshow(class_counts, aspect="auto", cmap="viridis", vmax=vmax)
    plt.colorbar(label="Number of samples")

    plt.yticks(range(num_clients), [f"Client {i}" for i in range(num_clients)])

    if num_classes <= 30:
        plt.xticks(range(num_classes), class_ids, rotation=90)
    else:
        step = max(1, num_classes // 20)
        indices = list(range(0, num_classes, step))
        plt.xticks(indices, [class_ids[i] for i in indices], rotation=90)
    plt.xlabel("Class ID")

    plt.title(title)
    plt.tight_layout()

    # 只保存，不展示
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Plot] Class partition heatmap saved to: {save_path}")

