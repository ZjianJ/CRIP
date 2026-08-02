import os
import sys
import json
from typing import Dict, List, Optional, Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.DomainNet_Dataset import build_domainnet_client_loaders
from model.resnet18 import get_resnet18


def list_all_conv_layer_names(model: nn.Module, include_downsample: bool = True) -> List[str]:
    """
    返回 model.named_modules() 中所有 nn.Conv2d 的 module name。
    include_downsample=True 会包含 downsample.0 这些 conv。
    """
    names = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            if (not include_downsample) and ("downsample" in name):
                continue
            names.append(name)
    # 保持顺序：named_modules() 本身就是前序遍历顺序
    return names


@torch.no_grad()
def dump_feature_maps_one_loader_multi_layers(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    layers_to_dump: List[str],
    spatial_size: Optional[int],
    dtype: torch.dtype = torch.float16,
    max_samples_total: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], Optional[List[int]], Optional[List[int]]]:
    """
    对一个 loader 跑一个 model，抓取 layers_to_dump 的输出并返回：
      feats_by_layer[layer] = Tensor [N,C,H,W] 或 [N,C]
      subset_indices = 该 loader 使用的 global dataset indices（若 loader.dataset 是 Subset 且 shuffle=False）
      labels = 对应样本的 label（长度 N）
    """
    model.eval().to(device)

    named_modules = dict(model.named_modules())
    for ln in layers_to_dump:
        if ln not in named_modules:
            raise ValueError(f"[LayerNotFound] {ln} not in model.named_modules()")

    feats_cache: Dict[str, torch.Tensor] = {}

    def _make_hook(layer_name: str):
        def hook_fn(_module, _inp, out):
            feats_cache[layer_name] = out
        return hook_fn

    hooks = [named_modules[ln].register_forward_hook(_make_hook(ln)) for ln in layers_to_dump]

    buf: Dict[str, List[torch.Tensor]] = {ln: [] for ln in layers_to_dump}
    used_indices: List[int] = []
    used_labels: List[int] = []
    seen = 0

    ds = loader.dataset
    subset_list = ds.indices if isinstance(ds, Subset) else None

    for bidx, batch in enumerate(loader):
        if not isinstance(batch, (list, tuple)) or len(batch) < 2:
            raise ValueError("Batch format unexpected. Expect (x, y) or (x, y, ...)")

        x = batch[0].to(device, non_blocking=True)
        y = batch[1]
        _ = model(x)

        B = x.shape[0]
        if max_samples_total is not None:
            remain = max_samples_total - seen
            if remain <= 0:
                break
            take = min(B, remain)
        else:
            take = B

        used_labels.extend([int(v) for v in y[:take].tolist()])

        # subset indices（依赖 shuffle=False）
        if subset_list is not None:
            start = bidx * loader.batch_size
            for k in range(take):
                if start + k < len(subset_list):
                    used_indices.append(int(subset_list[start + k]))

        for ln in layers_to_dump:
            if ln not in feats_cache:
                raise RuntimeError(f"[HookMissing] layer={ln} produced no output. Check forward path.")
            feat = feats_cache[ln][:take].detach()

            if feat.dim() == 4:
                if spatial_size is not None:
                    feat = F.adaptive_avg_pool2d(feat, (spatial_size, spatial_size))
            elif feat.dim() == 2:
                pass
            else:
                raise ValueError(f"Unsupported feature shape at {ln}: {tuple(feat.shape)}")

            buf[ln].append(feat.to("cpu").to(dtype))

        seen += take

    for h in hooks:
        h.remove()

    feats_by_layer: Dict[str, torch.Tensor] = {ln: torch.cat(buf[ln], dim=0) for ln in layers_to_dump if len(buf[ln]) > 0}
    subset_indices_out = used_indices if len(used_indices) > 0 else None
    labels_out = used_labels if len(used_labels) > 0 else None

    return feats_by_layer, subset_indices_out, labels_out


def load_all_client_models(
    num_clients: int,
    num_classes: int,
    ckpt_dir: str,
    device: torch.device,
) -> Dict[int, nn.Module]:
    models: Dict[int, nn.Module] = {}
    for cid in range(num_clients):
        model = get_resnet18(num_classes=num_classes).to(device)
        ckpt_path = os.path.join(ckpt_dir, f"client_{cid}.pth")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        sd = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(sd)
        model.eval()
        models[cid] = model
        print(f"[Load] model_client={cid} <- {ckpt_path}")
    return models


@torch.no_grad()
def collect_correct_indices_by_target_model(
    target_model: nn.Module,
    full_dataset,
    target_indices: List[int],
    device: torch.device,
    batch_size: int,
    max_keep: int,
) -> List[int]:
    """
    方案C：用 target 模型在 target client 的训练数据上筛选预测正确样本，
    得到固定 correct 子集（global indices），然后用同一批样本给所有模型 dump。
    """
    target_model.eval().to(device)

    subset = Subset(full_dataset, target_indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    kept_global: List[int] = []
    seen = 0

    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        y = batch[1].to(device, non_blocking=True)

        logits = target_model(x)
        pred = torch.argmax(logits, dim=1)
        correct = (pred == y).detach().to("cpu")

        B = int(correct.numel())
        for i in range(B):
            if len(kept_global) >= max_keep:
                return kept_global
            if bool(correct[i].item()):
                kept_global.append(int(target_indices[seen + i]))
        seen += B

        if len(kept_global) >= max_keep:
            break

    return kept_global


def main():
    # ========= 配置 =========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_clients = 6
    num_classes = 10

    target_client_ids = list(range(num_clients))
    model_client_ids = list(range(num_clients))

    root = r"D:/code/DomainNet"
    domains = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]
    ckpt_dir = "./saved_local_models_resnet18"

    # dump 输出根目录
    save_root = "./dumped_feature_maps_cross_resnet18_correct_onlyC_allconv"

    # probe 子集设定
    max_samples_total = 256   # 建议 128/256；全 conv 层会很大
    batch_size = 64
    spatial_size = 8          # 建议 4 或 8；越小越省空间

    transform_feature = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    client_loaders, full_dataset, client_indices = build_domainnet_client_loaders(
        root=root,
        domains=domains,
        split="train",
        num_clients=num_clients,
        batch_size=batch_size,
        transform=transform_feature,
        num_classes=num_classes,
        partition_mode="single_domain_random",
        alpha_domain=0.3,
        alpha_class=0.3,
        seed=123,
        balance_n=False,
    )

    # 加载所有模型
    models = load_all_client_models(
        num_clients=num_clients,
        num_classes=num_classes,
        ckpt_dir=ckpt_dir,
        device=device,
    )

    # 自动枚举所有 conv 层（用任意一个模型拿结构即可）
    ref_model = models[0]
    layers_to_dump = list_all_conv_layer_names(ref_model, include_downsample=True)
    print(f"\n[Layers] total_conv_layers={len(layers_to_dump)}")
    for ln in layers_to_dump:
        print(f"  - {ln}")

    os.makedirs(save_root, exist_ok=True)

    index: Dict[str, Any] = {
        "layers": layers_to_dump,
        "num_clients": num_clients,
        "num_classes": num_classes,
        "target_client_ids": target_client_ids,
        "model_client_ids": model_client_ids,
        "max_samples_total_correct": max_samples_total,
        "batch_size": batch_size,
        "spatial_size": spatial_size,
        "split": "train",
        "correct_only_mode": "C_target_model_correct_subset",
        "layout": "save_root/<layer>/target_<t>/model_<m>.pt",
    }

    # ========= 核心：对每个 target client =========
    for t in target_client_ids:
        print(f"\n[TargetData] target_client={t} (domain={domains[t] if t < len(domains) else 'N/A'})")

        target_train_indices = client_indices[t]
        target_model = models[t]

        # 先筛 target 模型正确样本子集
        correct_idx = collect_correct_indices_by_target_model(
            target_model=target_model,
            full_dataset=full_dataset,
            target_indices=target_train_indices,
            device=device,
            batch_size=batch_size,
            max_keep=max_samples_total,
        )

        print(f"  [CorrectSubset-C] kept_correct={len(correct_idx)} (cap={max_samples_total}) from target_train_size={len(target_train_indices)}")
        if len(correct_idx) == 0:
            print("  [Skip] No correct samples for this target.")
            continue

        subset_correct = Subset(full_dataset, correct_idx)
        loader_correct = DataLoader(
            subset_correct,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )

        for m in model_client_ids:
            print(f"  [ForwardDump] model_client={m} on target_correct_subset={t} ...")
            feats_by_layer, subset_indices, labels = dump_feature_maps_one_loader_multi_layers(
                model=models[m],
                loader=loader_correct,
                device=device,
                layers_to_dump=layers_to_dump,
                spatial_size=spatial_size,
                dtype=torch.float16,
                max_samples_total=max_samples_total,
            )

            for ln, feats in feats_by_layer.items():
                out_dir = os.path.join(save_root, ln, f"target_{t}")
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, f"model_{m}.pt")

                payload = {
                    "layer": ln,
                    "target_client_id": int(t),
                    "model_client_id": int(m),
                    "feats": feats,                  # [N,C,spatial,spatial]
                    "subset_indices": subset_indices,
                    "labels": labels,
                    "shape": tuple(feats.shape),
                    "dtype": str(feats.dtype),
                    "spatial_size": spatial_size,
                    "split": "train",
                    "correct_only": True,
                    "correct_only_mode": "C_target_model_correct_subset",
                    "correct_subset_target_model": int(t),
                    "correct_subset_size": int(len(correct_idx)),
                }
                torch.save(payload, out_path)

                index.setdefault(ln, {}).setdefault(f"target_{t}", {})[f"model_{m}"] = {
                    "path": out_path.replace("\\", "/"),
                    "shape": list(feats.shape),
                    "dtype": str(feats.dtype),
                    "num_samples": int(feats.shape[0]),
                    "split": "train",
                    "correct_only": True,
                    "correct_only_mode": "C_target_model_correct_subset",
                }

    index_path = os.path.join(save_root, "dump_index_cross_correctC_allconv.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] saved to: {save_root}")
    print(f"[Done] index file: {index_path}")


if __name__ == "__main__":
    main()
