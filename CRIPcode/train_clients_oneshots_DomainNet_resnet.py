# train_clients_oneshot_resnet18.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from typing import List
import argparse
import copy
import csv
import json
import torch
from torch import nn
import numpy as np
from torch.utils.data import Subset
from torchvision import transforms
from torch.utils.data import DataLoader

from utils.trainer import ClientTrainer
from data.DomainNet_Dataset import (
    build_domainnet_client_loaders,
    compute_partition_stats,
    plot_domain_partition,
    DomainNetDataset,
    plot_class_partition_heatmap,
)

# ⭐ 换成 ResNet18
from model.resnet18 import get_resnet18
from utils.reproducibility import make_torch_generator, seed_worker, set_global_seed


def create_client_models(
    num_clients: int,
    num_classes: int,
    device: torch.device,
) -> List[nn.Module]:
    """
    为每个 client 构建一个结构相同、随机初始化的模型。
    这里只负责初始化，不做训练。
    这里做法：先生成一个 base_model，拷贝其初始化参数作为共同 W0。
    """
    base_model = get_resnet18(num_classes=num_classes, in_channels=3, pretrained=True)
    base_state = copy.deepcopy(base_model.state_dict())

    models: List[nn.Module] = []
    for _ in range(num_clients):
        model = get_resnet18(num_classes=num_classes, in_channels=3)
        model.load_state_dict(copy.deepcopy(base_state))
        model.to(device)
        models.append(model)

    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--root", type=str, default="D:/code/DomainNet")
    ap.add_argument("--save_dir", type=str, default="./saved_local_models_resnet18")
    ap.add_argument("--results_dir", type=str, default="./training_logs_domainnet")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--n_per_class", type=int, default=16)
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()
    set_global_seed(args.seed, deterministic=args.deterministic)
    # ========== 配置 ==========
    device = torch.device(args.device)
    num_clients = 30
    num_classes = 10
    local_epochs = 500
    batch_size = args.batch_size

    max_epochs = args.max_epochs
    patience = args.patience
    min_delta = 1e-4
    val_ratio = 0.1  # 从每个 client 的训练集抽 10% 做 val
    seed = args.seed

    root = args.root
    domains = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]
    client_domains = [[domains[cid % len(domains)]] for cid in range(num_clients)]
    n_per_class = args.n_per_class
    # ResNet18 输入通常用 224x224，你已经这么做了
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    # ========== 1. 构建每个 client 的数据加载器 ==========
    client_loaders, full_dataset, client_indices, _ = build_domainnet_client_loaders(
        root=root,
        domains=domains,
        split="train",
        num_clients=num_clients,
        batch_size=batch_size,
        transform=transform_train,
        num_classes=num_classes,

        partition_mode="indep_domain_class_n",
        client_domains=client_domains,
        n_per_class=n_per_class,
        seed=seed,
        with_replacement_if_insufficient=True,
    )
    sizes = [len(x) for x in client_indices]
    print("min/mean/max client sizes:", min(sizes), sum(sizes)/len(sizes), max(sizes))

    # 检查每个 client 的 domain 是否真的只有一个（你现在是单域）
    for cid, idxs in enumerate(client_indices[:6]):
        ds = {full_dataset.samples[i][2] for i in idxs}
        print(cid, ds)

    rng = np.random.RandomState(seed)

    client_train_indices = []
    client_val_indices = []

    for cid in range(num_clients):
        idxs = list(client_indices[cid])
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio))
        val_idx = idxs[:n_val]
        train_idx = idxs[n_val:]
        if len(train_idx) == 0:  # 极端情况防御：全给 val 了
            train_idx = val_idx
        client_val_indices.append(val_idx)
        client_train_indices.append(train_idx)

    # 用 train_idx / val_idx 重新建 DataLoader
    from torch.utils.data import DataLoader

    client_train_loaders = []
    client_val_loaders = []
    for cid in range(num_clients):
        train_subset = Subset(full_dataset, client_train_indices[cid])
        val_subset = Subset(full_dataset, client_val_indices[cid])

        client_train_loaders.append(DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            generator=make_torch_generator(seed + 1000 + cid),
            worker_init_fn=seed_worker,
        ))
        client_val_loaders.append(DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
        ))

    # 用新的 train loader 替代原来的
    client_loaders = client_train_loaders


    # 全局测试集：包含所有指定 domains 的 test
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    test_dataset = DomainNetDataset(
        root=root,
        domains=domains,
        split="test",
        transform=transform_test,
        num_classes=num_classes,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    # ===== 统计 + 可视化 =====
    domain_counts, class_counts, domains, class_ids = compute_partition_stats(
        full_dataset, client_indices
    )
    os.makedirs("./figs", exist_ok=True)
    plot_domain_partition(
        domain_counts,
        domains,
        title="Domain distribution per client",
        save_path="./figs/domain_partition_round0_resnet18.png",
    )
    plot_class_partition_heatmap(
        class_counts,
        class_ids,
        title="Class distribution per client",
        save_path="./figs/class_partition_round0_resnet18.png",
    )

    # ========== 2. 初始化每个 client 的模型 ==========
    client_models = create_client_models(
        num_clients=num_clients,
        num_classes=num_classes,
        device=device,
    )

    # ⭐ 保存到另外一个文件夹
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # 保存训练前的共同初始化权重 W0
    init_ckpt_path = os.path.join(save_dir, "init.pth")
    torch.save(client_models[0].state_dict(), init_ckpt_path)
    print(f"[Save] Init model (W0) saved to: {init_ckpt_path}")

    # ========== 3. 为每个 client 创建 Trainer，并进行一次本地训练 ==========
    client_trainers: List[ClientTrainer] = []
    for cid in range(num_clients):
        trainer = ClientTrainer(
            model=client_models[cid],
            train_loader=client_loaders[cid],
            test_loader=test_loader,
            device=device,
            lr=0.01,  # 你也可以对 ResNet 调低点，比如 0.001（看你 trainer 里是否有 momentum/weight_decay）
        )
        client_trainers.append(trainer)

    results = []
    for cid in range(num_clients):
        print(f"\n[Oneshot Train - ResNet18] Client {cid} local training...")
        
        
        
        
        best_val = -1.0
        best_state = None
        bad_epochs = 0

        print(f"\n[Train+ES] Client {cid} (max_epochs={max_epochs}, patience={patience})")

        for epoch in range(1, max_epochs + 1):
            # 只训练 1 个 epoch
            client_trainers[cid].local_train(num_epochs=1)

            # 验证
            client_trainers[cid].test_loader = client_val_loaders[cid]
            val_acc = client_trainers[cid].evaluate()

            # --- 如果 evaluate() 不返回 acc，会是 None，这里会出问题 ---
            if val_acc is None:
                raise RuntimeError("ClientTrainer.evaluate() returned None. Please modify evaluate() to return accuracy.")

            if val_acc > best_val + min_delta:
                best_val = val_acc
                best_state = copy.deepcopy(client_models[cid].state_dict())
                bad_epochs = 0
                print(f"[ES] Client {cid} epoch={epoch}: val improved -> {best_val:.4f}")
            else:
                bad_epochs += 1
                print(f"[ES] Client {cid} epoch={epoch}: val not improved (bad={bad_epochs}/{patience})")

            if bad_epochs >= patience:
                print(f"[ES] Client {cid}: early stop at epoch={epoch}, best_val={best_val:.4f}")
                break

        epochs_trained = epoch

        # 恢复 best
        if best_state is not None:
            client_models[cid].load_state_dict(best_state)

        # 最后再用全局 test_loader 测一次
        client_trainers[cid].test_loader = test_loader
        test_acc = client_trainers[cid].evaluate()
        print(f"[Final] Client {cid} test_acc = {test_acc:.4f}")

        ckpt_path = os.path.join(save_dir, f"client_{cid}.pth")
        torch.save(client_models[cid].state_dict(), ckpt_path)
        print(f"[Save] Client {cid} model saved to: {ckpt_path}")
        results.append({
            "seed": int(seed),
            "client_id": int(cid),
            "domain": domains[cid % len(domains)],
            "best_val_acc": float(best_val),
            "test_acc": float(test_acc),
            "epochs_trained": int(epochs_trained),
            "k_shot": int(n_per_class),
            "save_dir": save_dir,
        })

    summary = {
        "dataset": "DomainNet",
        "seed": int(seed),
        "num_clients": int(num_clients),
        "num_classes": int(num_classes),
        "batch_size": int(batch_size),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "n_per_class": int(n_per_class),
        "save_dir": save_dir,
        "results": results,
    }
    out_json = os.path.join(args.results_dir, f"domainnet_train_seed{seed}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    out_csv = os.path.join(args.results_dir, f"domainnet_train_seed{seed}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"[Saved] Training summary: {out_json}")
    print(f"[Saved] Training summary: {out_csv}")

    print("\n[Done] Oneshot local training for ResNet18 finished. "
          "之后可以直接用这些 checkpoint 进行不同算法的融合实验。")


if __name__ == "__main__":
    main()
