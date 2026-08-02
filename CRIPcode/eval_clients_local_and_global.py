# eval_clients_local_and_global_from_test.py
import os
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from model.TWOlayerCNN import get_two_layer_cnn
from model.resnet18 import get_resnet18
from data.DomainNet_Dataset import (
    DomainNetDataset,
    partition_global_iid,
    partition_domain_dirichlet,
    partition_class_dirichlet,
    partition_domain_class_dirichlet,
    partition_single_domain_random,
)
from utils.trainer import ClientTrainer


def load_client_model(
    cid: int,
    num_classes: int,
    ckpt_dir: str,
    device: torch.device,
):
    """
    加载单个 client 的模型权重：client_{cid}.pth
    """
    # model = get_two_layer_cnn(num_classes=num_classes).to(device)
    model = get_resnet18(num_classes=num_classes).to(device)
    ckpt_path = os.path.join(ckpt_dir, f"client_{cid}.pth")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[Load] Loaded client {cid} model from {ckpt_path}")
    return model


def build_test_dataset_and_partition(
    root: str,
    domains,
    num_classes: int,
    num_clients: int,
    partition_mode: str,
    alpha_domain: float,
    alpha_class: float,
    seed: int,
    balance_n: bool,
):
    """
    构建 **全局 test 数据集**，并在这个数据集上按指定划分方式
    生成每个 client 的 test 子集索引。

    - global_test_dataset: 整个 test split
    - client_indices: List[List[int]]，每个元素是一组样本索引
    """
    # 所有评估（全局 + 本地）都用同一个 transform
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # 1. 构建完整 test 数据集
    global_test_dataset = DomainNetDataset(
        root=root,
        domains=domains,
        split="test",
        transform=transform_test,
        num_classes=num_classes,
    )

    # 2. 在 test 数据集上按训练时同样的模式做 Dirichlet 划分
    if partition_mode == "global_iid":
        client_indices = partition_global_iid(
            dataset=global_test_dataset,
            num_clients=num_clients,
            seed=seed,
        )
    elif partition_mode == "domain_noniid_class_iid":
        client_indices = partition_domain_dirichlet(
            dataset=global_test_dataset,
            num_clients=num_clients,
            alpha_domain=alpha_domain,
            seed=seed,
            balance_n=balance_n,
        )
    elif partition_mode == "domain_iid_class_noniid":
        client_indices = partition_class_dirichlet(
            dataset=global_test_dataset,
            num_clients=num_clients,
            alpha_class=alpha_class,
            seed=seed,
            balance_n=balance_n,
        )
    elif partition_mode == "both_noniid":
        client_indices = partition_domain_class_dirichlet(
            dataset=global_test_dataset,
            num_clients=num_clients,
            alpha_both=alpha_class,
            seed=seed,
            balance_n=balance_n,
        )
    elif partition_mode == "single_domain_random":
        client_indices = partition_single_domain_random(
            dataset=global_test_dataset,
            num_clients=num_clients,
            seed=seed,
            balance_n=balance_n,
        )
    else:
        raise ValueError(f"Unknown partition_mode: {partition_mode}")

    return global_test_dataset, client_indices


def main():
    # ========= 配置（注意和 train_clients_oneshot.py 保持一致） =========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_clients = 6
    num_classes = 10

    # DomainNet 根路径和域列表（按你的实际情况修改）
    root = r"D:/code/DomainNet"
    domains = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]

    # 划分方式：和训练时保持一致
    partition_mode = "single_domain_random"
    alpha_domain = 0.3
    alpha_class = 0.3      # 只在 class_noniid / both_noniid 中用，这里只是一起传
    seed = 123
    balance_n = True

    ckpt_dir = "./saved_local_models_resnet18"
    batch_size = 128

    # ========= 1. 在 test split 上做划分 =========
    global_test_dataset, client_indices = build_test_dataset_and_partition(
        root=root,
        domains=domains,
        num_classes=num_classes,
        num_clients=num_clients,
        partition_mode=partition_mode,
        alpha_domain=alpha_domain,
        alpha_class=alpha_class,
        seed=seed,
        balance_n=balance_n,
    )

    # 全局 test loader：用完整 test 数据集
    global_test_loader = DataLoader(
        global_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # 本地 test loader：用同一个 test 数据集的子集
    local_test_loaders = []
    for cid in range(num_clients):
        subset = Subset(global_test_dataset, client_indices[cid])
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        local_test_loaders.append(loader)

    # ========= 2. 逐个客户端评估：本地 test 精度 + 全局 test 精度 =========
    local_acc_list = []
    global_acc_list = []

    for cid in range(num_clients):
        print(f"\n===== Client {cid} Evaluation on TEST data =====")

        # 加载客户端模型
        model = load_client_model(
            cid=cid,
            num_classes=num_classes,
            ckpt_dir=ckpt_dir,
            device=device,
        )

        # —— (1) 本地 test 子集精度 —— #
        trainer_local = ClientTrainer(
            model=model,
            train_loader=None,
            test_loader=local_test_loaders[cid],
            device=device,
        )
        local_acc = trainer_local.evaluate()
        local_acc_list.append(local_acc)
        print(f"[Client {cid}] Local-TEST accuracy:   {local_acc:.4f}")

        # —— (2) 全局 test 精度 —— #
        trainer_global = ClientTrainer(
            model=model,
            train_loader=None,
            test_loader=global_test_loader,
            device=device,
        )
        global_acc = trainer_global.evaluate()
        global_acc_list.append(global_acc)
        print(f"[Client {cid}] Global-TEST accuracy:  {global_acc:.4f}")

    # ========= 3. 汇总结果 =========
    print("\n========== Summary over all clients (TEST split) ==========")
    for cid in range(num_clients):
        print(
            f"Client {cid}: "
            f"local_test = {local_acc_list[cid]:.4f}, "
            f"global_test = {global_acc_list[cid]:.4f}"
        )

    if local_acc_list:
        mean_local = sum(local_acc_list) / len(local_acc_list)
        mean_global = sum(global_acc_list) / len(global_acc_list)
        print("\n========== Mean Accuracy on TEST ==========")
        print(f"Mean local-TEST accuracy:   {mean_local:.4f}")
        print(f"Mean global-TEST accuracy:  {mean_global:.4f}")
    else:
        print("No clients were evaluated. Check num_clients or checkpoints directory.")


if __name__ == "__main__":
    main()
