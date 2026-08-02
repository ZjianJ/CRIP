# train_clients_oneshot_resnet18_officehome_hf_es.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from typing import List
import argparse
import copy
import csv
import json
import numpy as np
from collections import defaultdict

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from utils.trainer import ClientTrainer
from data.OfficeHome_HF_Dataset import (
    build_officehome_client_loaders,
    OfficeHomeDomainDataset,
    compute_partition_stats_officehome,
    plot_domain_partition,
    plot_class_partition_heatmap,
    preview_client_samples,
)

from model.resnet18 import get_resnet18
from utils.reproducibility import make_torch_generator, seed_worker, set_global_seed


def create_client_models(num_clients, num_classes, device):
    # 共同初始化 W0：ImageNet pretrained
    base_model = get_resnet18(num_classes=num_classes, in_channels=3, pretrained=True)
    base_state = copy.deepcopy(base_model.state_dict())

    models = []
    for _ in range(num_clients):
        model = get_resnet18(num_classes=num_classes, in_channels=3, pretrained=True)
        model.load_state_dict(copy.deepcopy(base_state))
        model.to(device)
        models.append(model)
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_dir", type=str, default="./saved_local_models_resnet18_officehome_es")
    ap.add_argument("--results_dir", type=str, default="./training_logs_officehome")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--k_shot", type=int, default=16)
    ap.add_argument("--preview_samples", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()
    set_global_seed(args.seed, deterministic=args.deterministic)

    device = torch.device(args.device)

    # -----------------------
    # Office-Home: 4 domains, 65 classes
    # domains in HF dataset card are: "Art", "Clipart", "Product", "Real World"
    # -----------------------
    domains = ["Art", "Clipart", "Product", "Real World"]
    num_clients = len(domains)
    num_classes = 65

    # few-shot 设置
    batch_size = args.batch_size

    # 最大训练轮数（epoch），early stopping 会提前停
    max_epochs = args.max_epochs
    patience = args.patience
    min_delta = 1e-4

    # -----------------------
    # transforms: HF 返回 PIL.Image，需要 ToTensor()
    # -----------------------
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomRotation(10),

        transforms.ToTensor(),  # PIL -> Tensor in [0,1]
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    transform_eval = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # -----------------------
    # 1) client train loaders (先构建全量，再做 K-shot 截断)
    # -----------------------
    client_loaders, full_train_dataset, client_indices = build_officehome_client_loaders(
        domains=domains,
        split="train",
        batch_size=batch_size,
        transform=transform_train,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    def limit_k_shot_per_class(dataset, indices, k, seed=42):
        rng = np.random.RandomState(seed)
        by_class = defaultdict(list)
        for idx in indices:
            # dataset[idx] -> (x, y, domain, sample_id)
            y = int(dataset[idx][1])
            by_class[y].append(idx)

        kept = []
        for y, idxs in by_class.items():
            rng.shuffle(idxs)
            kept.extend(idxs[:min(k, len(idxs))])
        rng.shuffle(kept)
        return kept

    K = args.k_shot
    SEED = args.seed
    client_indices_limited = []
    for cid in range(num_clients):
        limited = limit_k_shot_per_class(full_train_dataset, client_indices[cid], k=K, seed=SEED + cid)
        client_indices_limited.append(limited)
        print(f"[Limit] client {cid} {domains[cid]}: {len(client_indices[cid])} -> {len(limited)} (K={K})")

    # 重新构建 DataLoader（用 Subset）
    client_loaders = []
    for cid in range(num_clients):
        subset = Subset(full_train_dataset, client_indices_limited[cid])
        client_loaders.append(DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            generator=make_torch_generator(SEED + 1000 + cid),
            worker_init_fn=seed_worker,
        ))

    client_indices = client_indices_limited

    # -----------------------
    # 2) val/test loaders per domain
    # -----------------------
    domain_val_loaders = {}
    domain_test_loaders = {}

    for d in domains:
        val_ds = OfficeHomeDomainDataset(domains=[d], split="val", transform=transform_eval)
        test_ds = OfficeHomeDomainDataset(domains=[d], split="test", transform=transform_eval)

        domain_val_loaders[d] = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, worker_init_fn=seed_worker)
        domain_test_loaders[d] = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, worker_init_fn=seed_worker)
        print(f"[Build] {d}: val={len(val_ds)} test={len(test_ds)}")

    # （可选）全域混合 test
    global_test_dataset = OfficeHomeDomainDataset(domains=domains, split="test", transform=transform_eval)
    global_test_loader = DataLoader(global_test_dataset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, worker_init_fn=seed_worker)
    print(f"[Build] global-mix test: {len(global_test_dataset)}")

    # -----------------------
    # 3) 可视化/核对划分（train split）
    # -----------------------
    os.makedirs("./figs", exist_ok=True)
    domain_counts, class_counts, doms, class_ids = compute_partition_stats_officehome(
        full_train_dataset, client_indices
    )
    plot_domain_partition(
        domain_counts, doms,
        title="Office-Home Domain distribution per client (train split)",
        save_path="./figs/officehome_domain_partition_train.png",
    )
    plot_class_partition_heatmap(
        class_counts, class_ids,
        title="Office-Home Class distribution per client (train split)",
        save_path="./figs/officehome_class_partition_train.png",
    )
    if args.preview_samples > 0:
        for cid in range(num_clients):
            preview_client_samples(full_train_dataset, client_indices, cid, k=args.preview_samples)

    set_global_seed(args.seed, deterministic=args.deterministic)

    # -----------------------
    # 4) 初始化 client models + trainers
    # -----------------------
    client_models = create_client_models(num_clients, num_classes, device)

    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # 保存共同初始化 W0
    init_ckpt_path = os.path.join(save_dir, "init.pth")
    torch.save(client_models[0].state_dict(), init_ckpt_path)
    print(f"[Save] Init model (W0) saved to: {init_ckpt_path}")

    client_trainers: List[ClientTrainer] = []
    for cid in range(num_clients):
        trainer = ClientTrainer(
            model=client_models[cid],
            train_loader=client_loaders[cid],
            test_loader=None,
            device=device,
            lr=0.001,
        )
        client_trainers.append(trainer)

    # -----------------------
    # 5) Train + Early Stopping (per client)
    # -----------------------
    results = []

    for cid in range(num_clients):
        d = domains[cid]
        trainer = client_trainers[cid]
        val_loader = domain_val_loaders[d]
        test_loader = domain_test_loaders[d]

        best_val = -1.0
        best_state = None
        bad_epochs = 0

        print(f"\n[Train+ES] Client {cid} domain={d} (max_epochs={max_epochs}, patience={patience})")

        for epoch in range(1, max_epochs + 1):
            trainer.local_train(num_epochs=1)

            trainer.test_loader = val_loader
            val_acc = trainer.evaluate()

            if val_acc is not None and (val_acc > best_val + min_delta):
                best_val = val_acc
                best_state = copy.deepcopy(trainer.model.state_dict())
                bad_epochs = 0
                print(f"[ES] Client {cid} epoch={epoch}: val improved -> {best_val:.4f} (save best)")
            else:
                bad_epochs += 1
                print(f"[ES] Client {cid} epoch={epoch}: val not improved (bad={bad_epochs}/{patience})")

            if bad_epochs >= patience:
                print(f"[ES] Client {cid}: early stop at epoch={epoch}, best_val={best_val:.4f}")
                break

        epochs_trained = epoch

        if best_state is not None:
            trainer.model.load_state_dict(best_state)

        trainer.test_loader = test_loader
        test_local_acc = trainer.evaluate()
        print(f"[Final] Client {cid} domain={d} acc(test-local) = {test_local_acc:.4f}")

        trainer.test_loader = global_test_loader
        test_global_acc = trainer.evaluate()
        print(f"[Final] Client {cid} domain={d} acc(test-global-mix) = {test_global_acc:.4f}")

        ckpt_path = os.path.join(save_dir, f"client_{cid}.pth")
        torch.save(trainer.model.state_dict(), ckpt_path)
        print(f"[Save] Client {cid} best model saved to: {ckpt_path}")

        results.append({
            "seed": int(args.seed),
            "client_id": int(cid),
            "domain": d,
            "best_val_acc": float(best_val),
            "test_local_acc": float(test_local_acc),
            "test_global_acc": float(test_global_acc),
            "epochs_trained": int(epochs_trained),
            "k_shot": int(K),
            "save_dir": save_dir,
        })

    # -----------------------
    # 6) Summary
    # -----------------------
    print("\n===== Summary (per client) =====")
    for row in results:
        print(
            f"Client {row['client_id']} ({row['domain']}) | "
            f"best_val={row['best_val_acc']:.4f} | "
            f"test_local={row['test_local_acc']:.4f} | "
            f"test_global={row['test_global_acc']:.4f}"
        )

    avg_local = sum(r["test_local_acc"] for r in results) / len(results)
    avg_global = sum(r["test_global_acc"] for r in results) / len(results)
    print(f"\n[Avg] test_local_avg={avg_local:.4f} | test_global_mix_avg={avg_global:.4f}")

    summary = {
        "dataset": "OfficeHome",
        "seed": int(args.seed),
        "num_clients": int(num_clients),
        "num_classes": int(num_classes),
        "batch_size": int(batch_size),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "k_shot": int(K),
        "save_dir": save_dir,
        "results": results,
    }
    out_json = os.path.join(args.results_dir, f"officehome_train_seed{args.seed}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    out_csv = os.path.join(args.results_dir, f"officehome_train_seed{args.seed}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"[Saved] Training summary: {out_json}")
    print(f"[Saved] Training summary: {out_csv}")

    print("\n[Done] Training with early stopping finished.")


if __name__ == "__main__":
    main()
