# exp_fuse_basic_residual_inject_topk_pacs_h5.py
import os
import sys
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import json
import csv

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

# ---- Fix OpenMP duplicate runtime on Windows ----
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# ========== IMPORTANT: make project root importable ==========
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---- your project imports ----
from data.PACS_HDF5_Dataset import PACSH5DomainDataset
from model.resnet18 import get_resnet18
from utils.reproducibility import set_global_seed

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================
#  Layer utils
# ============================================================
def get_resnet18_conv_layers_in_order() -> List[str]:
    return [
        "conv1",
        "layer1.0.conv1", "layer1.0.conv2",
        "layer1.1.conv1", "layer1.1.conv2",
        "layer2.0.conv1", "layer2.0.conv2",
        "layer2.1.conv1", "layer2.1.conv2",
        "layer3.0.conv1", "layer3.0.conv2",
        "layer3.1.conv1", "layer3.1.conv2",
        "layer4.0.conv1", "layer4.0.conv2",
        "layer4.1.conv1", "layer4.1.conv2",
    ]


def conv_to_bn_path(conv_layer: str) -> str:
    if conv_layer == "conv1":
        return "bn1"
    if conv_layer.endswith(".conv1"):
        return conv_layer.replace(".conv1", ".bn1")
    if conv_layer.endswith(".conv2"):
        return conv_layer.replace(".conv2", ".bn2")
    raise ValueError(f"Unsupported conv layer name: {conv_layer}")


def _get_module_by_path(model: nn.Module, path: str) -> nn.Module:
    cur = model
    for name in path.split("."):
        if name.isdigit():
            cur = cur[int(name)]
        else:
            cur = getattr(cur, name)
    return cur


def _get_xy_from_batch(batch):
    # PACSH5DomainDataset returns (x,y,domain,sample_id) -> works for tuple/list
    if isinstance(batch, (list, tuple)):
        if len(batch) < 2:
            raise ValueError(f"Batch has <2 elements: len={len(batch)}")
        return batch[0], batch[1]
    if isinstance(batch, dict):
        for kx in ["x", "image", "img", "inputs"]:
            if kx in batch:
                xb = batch[kx]
                break
        else:
            raise KeyError("Cannot find input key in batch dict.")
        for ky in ["y", "label", "target", "labels"]:
            if ky in batch:
                yb = batch[ky]
                break
        else:
            raise KeyError("Cannot find label key in batch dict.")
        return xb, yb
    raise TypeError(f"Unsupported batch type: {type(batch)}")


# ============================================================
#  Hook catcher
# ============================================================
class OutputCatcher:
    def __init__(self, model: nn.Module, module_path: str):
        self.model = model
        self.module_path = module_path
        self.handle = None
        self.out: Optional[torch.Tensor] = None

    def install(self):
        m = _get_module_by_path(self.model, self.module_path)

        def hook_fn(_module, _inp, out):
            self.out = out.detach()

        self.handle = m.register_forward_hook(hook_fn)

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
        self.handle = None
        self.out = None


# ============================================================
#  CKA: channel-wise on conv maps [N,C,H,W]
# ============================================================
def channel_gram_flat(feats: torch.Tensor, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if feats.dim() != 4:
        raise ValueError(f"Expect conv feats [N,C,H,W], got {tuple(feats.shape)}")
    N, C, H, W = feats.shape
    D = H * W
    x = feats.permute(1, 0, 2, 3).contiguous().view(C, N, D).to(device=device, dtype=dtype)
    x = x - x.mean(dim=1, keepdim=True)
    K = torch.bmm(x, x.transpose(1, 2))  # [C,N,N]
    return K.view(C, N * N)              # [C, N*N]


def cka_similarity_matrix(
    feats_t: torch.Tensor,
    feats_s: torch.Tensor,
    device: torch.device,
    block_rows: int = 64,
    block_cols: int = 64,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Linear CKA between channels using Gram trick.
    Returns S [Ct, Cs] on CPU float32.
    """
    Kt = channel_gram_flat(feats_t, device=device, dtype=dtype)
    Ks = channel_gram_flat(feats_s, device=device, dtype=dtype)

    Ct, _ = Kt.shape
    Cs, _ = Ks.shape

    nt = (Kt * Kt).sum(dim=1).clamp_min(1e-12).sqrt()
    ns = (Ks * Ks).sum(dim=1).clamp_min(1e-12).sqrt()
    nt_cpu = nt.detach().to("cpu")
    ns_cpu = ns.detach().to("cpu")

    S = torch.empty((Ct, Cs), dtype=torch.float32, device="cpu")

    for i0 in range(0, Ct, block_rows):
        i1 = min(Ct, i0 + block_rows)
        Kt_blk = Kt[i0:i1]  # [br, M]
        blocks = []
        for j0 in range(0, Cs, block_cols):
            j1 = min(Cs, j0 + block_cols)
            Ks_blk = Ks[j0:j1]  # [bc, M]
            hsic = torch.matmul(Kt_blk, Ks_blk.transpose(0, 1))  # [br, bc]
            blocks.append(hsic.detach().to("cpu"))
        hsic_row = torch.cat(blocks, dim=1)
        denom = (nt_cpu[i0:i1].unsqueeze(1) * ns_cpu.unsqueeze(0)).clamp_min(1e-12)
        S[i0:i1] = (hsic_row / denom).float()

    del Kt, Ks
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return S


def compute_topk_soft_mapping(S: torch.Tensor, topk: int) -> Tuple[torch.LongTensor, torch.Tensor]:
    Ct, Cs = S.shape
    K = min(int(topk), int(Cs))
    vals, idx = torch.topk(S, k=K, dim=1)  # [Ct,K]
    v = vals - vals.max(dim=1, keepdim=True).values
    w = torch.softmax(v, dim=1).to(torch.float32)
    return idx.to(torch.long), w


def compute_top1_hard_mapping(S: torch.Tensor) -> Tuple[torch.LongTensor, torch.Tensor]:
    idx = torch.argmax(S, dim=1, keepdim=True).to(torch.long)  # [Ct,1]
    w = torch.ones_like(idx, dtype=torch.float32)
    return idx, w

def sinkhorn_ot_coupling(
    C: torch.Tensor,
    eps: float = 0.05,
    iters: int = 200,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Balanced entropic OT via Sinkhorn.
    C: [Ct, Cs] cost on CPU float32 (smaller is better)
    Returns P: [Ct, Cs] coupling on CPU float32.
    """
    if C.dim() != 2:
        raise ValueError(f"Expect C [Ct,Cs], got {tuple(C.shape)}")
    Ct, Cs = C.shape
    C = C.to(device="cpu", dtype=torch.float32)

    if a is None:
        a = torch.full((Ct,), 1.0 / Ct, dtype=torch.float32)
    else:
        a = a.to(device="cpu", dtype=torch.float32)
        a = a / a.sum().clamp_min(1e-12)

    if b is None:
        b = torch.full((Cs,), 1.0 / Cs, dtype=torch.float32)
    else:
        b = b.to(device="cpu", dtype=torch.float32)
        b = b / b.sum().clamp_min(1e-12)

    # numerical stability
    C_stable = C - C.min()
    K = torch.exp(-C_stable / float(eps)).clamp_min(1e-38)

    u = torch.ones_like(a)
    v = torch.ones_like(b)
    for _ in range(int(iters)):
        u = a / (K @ v).clamp_min(1e-12)
        v = b / (K.t() @ u).clamp_min(1e-12)

    P = (u.unsqueeze(1) * K) * v.unsqueeze(0)
    return P


def compute_ot_topk_mapping(
    S: torch.Tensor,
    topk: int,
    ot_eps: float = 0.05,
    ot_iters: int = 200,
) -> Tuple[torch.LongTensor, torch.Tensor]:
    """
    S: [Ct, Cs] similarity on CPU float32 (larger is better).
    OT cost: C = (1 - S).
    Returns idx [Ct,K], w [Ct,K] (row-normalized after topk truncation).
    """
    if S.dim() != 2:
        raise ValueError(f"Expect S [Ct,Cs], got {tuple(S.shape)}")

    C = (1.0 - S).clamp_min(0.0).to(torch.float32).cpu()
    P = sinkhorn_ot_coupling(C, eps=ot_eps, iters=ot_iters)  # [Ct,Cs] on CPU

    Ct, Cs = P.shape
    K = min(int(topk), int(Cs))
    vals, idx = torch.topk(P, k=K, dim=1)  # [Ct,K]
    w = vals / vals.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return idx.to(torch.long), w.to(torch.float32)

# ============================================================
#  Basic residual injection plan (supports top1/topk)
# ============================================================
@dataclass
class BasicPlan:
    bn_path: str
    idx_s: Dict[int, torch.LongTensor]   # sid -> [C,K] indices
    w_s: Dict[int, torch.Tensor]         # sid -> [C,K] soft weights
    pi_s: Dict[int, float]               # sid -> mixing weights across sources
    alpha: float
    align_mean_std: bool


# ============================================================
#  BN patching injector
# ============================================================
class BasicInjector:
    def __init__(self, target_model: nn.Module):
        self.target_model = target_model

    @staticmethod
    def match_mean_std(z_s: torch.Tensor, z_t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        mu_s = z_s.mean(dim=(0, 2, 3), keepdim=True)
        mu_t = z_t.mean(dim=(0, 2, 3), keepdim=True)
        std_s = z_s.var(dim=(0, 2, 3), unbiased=False, keepdim=True).add(eps).sqrt()
        std_t = z_t.var(dim=(0, 2, 3), unbiased=False, keepdim=True).add(eps).sqrt()
        return (z_s - mu_s) / std_s * std_t + mu_t

    @staticmethod
    def apply_topk_mapping(z_s: torch.Tensor, idx_ck: torch.LongTensor, w_ck: torch.Tensor) -> torch.Tensor:
        B, Cs, H, W = z_s.shape
        C, K = idx_ck.shape
        idx_flat = idx_ck.reshape(-1).to(z_s.device)
        zs_sel = torch.index_select(z_s, dim=1, index=idx_flat)  # [B, C*K, H, W]
        zs_sel = zs_sel.view(B, C, K, H, W)
        w = w_ck.to(z_s.device, dtype=z_s.dtype).view(1, C, K, 1, 1)
        return (zs_sel * w).sum(dim=2)  # [B,C,H,W]

    def forward_with_plans(
        self,
        x: torch.Tensor,
        plans_by_bn: Dict[str, BasicPlan],
        source_bn_out: Dict[str, Dict[int, torch.Tensor]],
    ) -> torch.Tensor:
        patches = []
        try:
            for bn_path, plan in plans_by_bn.items():
                bn = _get_module_by_path(self.target_model, bn_path)
                orig = bn.forward
                patches.append((bn, orig))

                src_out = source_bn_out.get(bn_path, {})

                def make_patched_forward(orig_forward, plan: BasicPlan, src_out):
                    def patched_forward(inp: torch.Tensor) -> torch.Tensor:
                        z_t = orig_forward(inp)  # [B,C,H,W]
                        if z_t.dim() != 4:
                            return z_t

                        sids = [sid for sid in plan.idx_s.keys() if sid in src_out]
                        if len(sids) == 0:
                            return z_t

                        ws = torch.tensor(
                            [float(plan.pi_s.get(sid, 0.0)) for sid in sids],
                            device=z_t.device, dtype=z_t.dtype
                        )
                        if float(ws.sum().item()) <= 1e-12:
                            ws = torch.ones(len(sids), device=z_t.device, dtype=z_t.dtype)
                        ws = ws / ws.sum()

                        z_mix = torch.zeros_like(z_t)
                        for i, sid in enumerate(sids):
                            z_s = src_out[sid]             # [B,Cs,H,W]
                            idx_ck = plan.idx_s[sid]       # [C,K]
                            w_ck = plan.w_s[sid]           # [C,K]
                            z_s_m = BasicInjector.apply_topk_mapping(z_s, idx_ck, w_ck)

                            if plan.align_mean_std:
                                z_s_m = BasicInjector.match_mean_std(z_s_m, z_t)

                            z_mix = z_mix + ws[i] * z_s_m

                        alpha = max(0.0, min(float(plan.alpha), 1.0))
                        return z_t * (1.0 - alpha) + z_mix * alpha
                    return patched_forward

                bn.forward = make_patched_forward(orig, plan, src_out)

            return self.target_model(x)
        finally:
            for bn, orig in reversed(patches):
                bn.forward = orig


# ============================================================
#  Data / eval
# ============================================================
def build_pacs_h5_loader(root: str, domain: str, split: str, batch_size: int):
    # Match the PACS client-training/evaluation preprocessing.
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ds = PACSH5DomainDataset(root=root, domains=[domain], split=split, transform=tf, label_offset=-1)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)


@torch.no_grad()
def eval_acc_plain(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for batch in loader:
        xb, yb = _get_xy_from_batch(batch)
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        pred = torch.argmax(logits, dim=1)
        correct += int((pred == yb).sum().item())
        total += int(yb.numel())
    return float(correct / max(total, 1))


@torch.no_grad()
def eval_acc_with_injection(
    target_model: nn.Module,
    source_models: Dict[int, nn.Module],
    plans_by_bn: Dict[str, BasicPlan],
    loader: DataLoader,
    device: torch.device,
) -> float:
    injector = BasicInjector(target_model)
    target_model.eval()
    for sm in source_models.values():
        sm.eval()

    needed_bn = list(plans_by_bn.keys())
    used_sids = sorted({sid for p in plans_by_bn.values() for sid in p.idx_s.keys() if sid in source_models})

    correct, total = 0, 0
    for batch in loader:
        xb, yb = _get_xy_from_batch(batch)
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        source_bn_out: Dict[str, Dict[int, torch.Tensor]] = {bn: {} for bn in needed_bn}
        catchers: Dict[Tuple[str, int], OutputCatcher] = {}

        for bn in needed_bn:
            for sid in used_sids:
                c = OutputCatcher(source_models[sid], bn)
                c.install()
                catchers[(bn, sid)] = c

        # run all sources once to fill hooks
        for sid in used_sids:
            _ = source_models[sid](xb)

        for bn in needed_bn:
            for sid in used_sids:
                out = catchers[(bn, sid)].out
                if out is not None:
                    source_bn_out[bn][sid] = out.detach()

        for c in catchers.values():
            c.remove()

        logits = injector.forward_with_plans(xb, plans_by_bn, source_bn_out)
        pred = torch.argmax(logits, dim=1)
        correct += int((pred == yb).sum().item())
        total += int(yb.numel())

    return float(correct / max(total, 1))


# ============================================================
#  Calibration: build channel maps via CKA (top1 or topk-soft)
# ============================================================
@torch.no_grad()
def build_basic_plans_via_calibration(
    target_model: nn.Module,
    source_models: Dict[int, nn.Module],
    conv_layers: List[str],
    loader: DataLoader,
    device: torch.device,
    calib_batches: int,
    alpha: float,
    align_mean_std: bool,
    block_rows: int,
    block_cols: int,
    match_mode: str,     # "top1" or "topk"
    topk: int,
    ot_eps: float,
    ot_iters: int,
) -> Dict[str, BasicPlan]:
    target_model.eval()
    for sm in source_models.values():
        sm.eval()

    plans_by_bn: Dict[str, BasicPlan] = {}

    cached_x: List[torch.Tensor] = []
    it = iter(loader)
    for _ in range(int(calib_batches)):
        try:
            batch = next(it)
        except StopIteration:
            break
        xb, _ = _get_xy_from_batch(batch)
        cached_x.append(xb.to(device, non_blocking=True))

    if len(cached_x) == 0:
        raise RuntimeError("[Calib] empty cached batches; check loader.")

    for conv_layer in conv_layers:
        bn_path = conv_to_bn_path(conv_layer)

        ct = OutputCatcher(target_model, bn_path)
        ct.install()

        cs: Dict[int, OutputCatcher] = {}
        for sid, sm in source_models.items():
            c = OutputCatcher(sm, bn_path)
            c.install()
            cs[sid] = c

        zt_list: List[torch.Tensor] = []
        zs_list: Dict[int, List[torch.Tensor]] = {sid: [] for sid in source_models.keys()}

        for xb in cached_x:
            _ = target_model(xb)
            zt = ct.out
            if zt is None:
                raise RuntimeError(f"[Hook] target missing bn out: {bn_path}")
            zt_list.append(zt.detach().to("cpu").float())

            for sid, sm in source_models.items():
                _ = sm(xb)
                zs = cs[sid].out
                if zs is None:
                    raise RuntimeError(f"[Hook] source missing bn out: bn={bn_path}, sid={sid}")
                zs_list[sid].append(zs.detach().to("cpu").float())

        ct.remove()
        for c in cs.values():
            c.remove()

        feats_t = torch.cat(zt_list, dim=0)
        if feats_t.dim() != 4:
            print(f"[Skip] {bn_path}: not conv-like output dim={feats_t.dim()}")
            continue

        idx_s: Dict[int, torch.LongTensor] = {}
        w_s: Dict[int, torch.Tensor] = {}

        for sid in source_models.keys():
            feats_s = torch.cat(zs_list[sid], dim=0)
            n = min(feats_t.shape[0], feats_s.shape[0])

            S = cka_similarity_matrix(
                feats_t=feats_t[:n],
                feats_s=feats_s[:n],
                device=device,
                block_rows=block_rows,
                block_cols=block_cols,
                dtype=torch.float32,
            )

            if match_mode == "ot":
                idx_ck, w_ck = compute_ot_topk_mapping(S, topk=topk, ot_eps=ot_eps, ot_iters=ot_iters)
            elif match_mode == "topk":
                idx_ck, w_ck = compute_topk_soft_mapping(S, topk=topk)
            else:  # top1
                idx_ck, w_ck = compute_top1_hard_mapping(S)

            idx_s[sid] = idx_ck.contiguous()
            w_s[sid] = w_ck.contiguous().float()

        # uniform pi_s (baseline)
        sids = sorted(list(source_models.keys()))
        uni = 1.0 / max(len(sids), 1)
        pi_s = {sid: uni for sid in sids}

        plan = BasicPlan(
            bn_path=bn_path,
            idx_s=idx_s,
            w_s=w_s,
            pi_s=pi_s,
            alpha=float(alpha),
            align_mean_std=bool(align_mean_std),
        )
        plans_by_bn[bn_path] = plan

        K = int(plans_by_bn[bn_path].idx_s[sids[0]].shape[1]) if len(sids) else 1
        print(f"[CalibPlan] {conv_layer:14s} -> {bn_path:14s}  "
              f"sources={sids}  mode={match_mode}  K={K}  alpha={alpha}  align={align_mean_std}")

    return plans_by_bn


# ============================================================
#  Main
# ============================================================
def parse_csv_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]

def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]

def parse_client_domain_map(s: str) -> Tuple[List[int], List[str]]:
    # "0:photo,1:sketch"
    pairs = parse_csv_list(s)
    tids, doms = [], []
    for p in pairs:
        if ":" not in p:
            raise ValueError(f"Bad pair '{p}', expected 'id:domain'")
        a, b = p.split(":", 1)
        tids.append(int(a.strip()))
        doms.append(b.strip())
    return tids, doms


def method_name(match_mode: str) -> str:
    if match_mode == "topk":
        return "CRIPk"
    if match_mode == "ot":
        return "CRIPot"
    return "CRIP"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--num_clients", type=int, default=4)
    ap.add_argument("--num_classes", type=int, default=7)

    ap.add_argument("--pacs_root", type=str,  default="D:/code/PACS/Train val splits and h5py files pre-read", help="folder containing {domain}_{split}.hdf5")
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--ckpt_dir", type=str,  default="./saved_local_models_resnet18_pacs_es", help="folder containing client_{cid}.pth")

    ap.add_argument("--target_ids", type=str, default="0,1,2,3")
    ap.add_argument("--domains", type=str, default="art_painting,cartoon,photo,sketch")
    ap.add_argument("--client_domain_map", type=str, default="",
                    help="optional overrides: '0:photo,1:sketch,...'")

    ap.add_argument("--inject_layers", type=str, default="layer4.1.conv2",
                    help="all OR comma-separated conv layer keys")

    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--align_mean_std", default=True, action="store_true", help="enable mean/std alignment")

    ap.add_argument("--calib_batches", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=128)

    ap.add_argument("--block_rows", type=int, default=64)
    ap.add_argument("--block_cols", type=int, default=64)

    ap.add_argument("--match_mode", type=str, default="topk", choices=["top1", "topk", "ot"])
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--ot_eps", type=float, default=0.0005, help="Sinkhorn OT entropic regularization")
    ap.add_argument("--ot_iters", type=int, default=500, help="Sinkhorn OT iterations")

    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0, help="seed metadata for multi-seed aggregation")

    ap.add_argument("--out_dir", type=str, default="./basic_residual_results_pacs")
    ap.add_argument("--out_name", type=str, default="results_multi_client_pacs")

    args = ap.parse_args()
    set_global_seed(args.seed)
    device = torch.device(args.device)

    # parse targets/domains
    if args.client_domain_map.strip():
        target_ids, domains_list = parse_client_domain_map(args.client_domain_map)
    else:
        target_ids = parse_int_list(args.target_ids)
        domains_list = parse_csv_list(args.domains)

    if len(target_ids) != len(domains_list):
        raise ValueError(f"--target_ids and --domains must have same length, got {len(target_ids)} vs {len(domains_list)}")

    # choose layers
    if args.inject_layers.strip().lower() == "all":
        conv_layers = get_resnet18_conv_layers_in_order()
    else:
        conv_layers = [x.strip() for x in args.inject_layers.split(",") if x.strip()]

    # load all models once
    models: Dict[int, nn.Module] = {}
    for cid in range(args.num_clients):
        m = get_resnet18(num_classes=args.num_classes, in_channels=3).to(device)
        ckpt = os.path.join(args.ckpt_dir, f"client_{cid}.pth")
        sd = torch.load(ckpt, map_location=device)
        m.load_state_dict(sd)
        m.eval()
        models[cid] = m

    os.makedirs(args.out_dir, exist_ok=True)
    results = []

    for tid, dom in zip(target_ids, domains_list):
        loader = build_pacs_h5_loader(
            root=args.pacs_root,
            domain=dom,
            split=args.split,
            batch_size=args.batch_size,
        )

        target_model = models[int(tid)]
        source_models = {cid: models[cid] for cid in range(args.num_clients) if cid != int(tid)}

        acc_base = eval_acc_plain(target_model, loader, device)

        plans_by_bn = build_basic_plans_via_calibration(
            target_model=target_model,
            source_models=source_models,
            conv_layers=conv_layers,
            loader=loader,
            device=device,
            calib_batches=args.calib_batches,
            alpha=args.alpha,
            align_mean_std=bool(args.align_mean_std),
            block_rows=args.block_rows,
            block_cols=args.block_cols,
            match_mode=args.match_mode,
            topk=args.topk,
            ot_eps=args.ot_eps,
            ot_iters=args.ot_iters,
        )

        acc_fused = eval_acc_with_injection(
            target_model=target_model,
            source_models=source_models,
            plans_by_bn=plans_by_bn,
            loader=loader,
            device=device,
        )

        row = {
            "method": method_name(args.match_mode),
            "seed": int(args.seed),
            "target_id": int(tid),
            "domain": dom,
            "split": args.split,
            "match_mode": args.match_mode,
            "topk": int(args.topk if args.match_mode in {"topk", "ot"} else 1),
            "alpha": float(args.alpha),
            "align_mean_std": bool(args.align_mean_std),
            "inject_layers": args.inject_layers,
            "planned_bn_layers": int(len(plans_by_bn)),
            "acc_base": float(acc_base),
            "acc_fused": float(acc_fused),
            "delta": float(acc_fused - acc_base),
        }
        results.append(row)

        print(f"\n[ClientDone] tid={tid} domain={dom} base={acc_base:.4f} fused={acc_fused:.4f} delta={acc_fused-acc_base:+.4f}")

    out_json = os.path.join(args.out_dir, f"{args.out_name}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": "PACS",
            "method": method_name(args.match_mode),
            "seed": int(args.seed),
            "ckpt_dir": args.ckpt_dir,
            "out_name": args.out_name,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved] {out_json}")

    out_csv = os.path.join(args.out_dir, f"{args.out_name}.csv")
    keys = list(results[0].keys()) if results else []
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"[Saved] {out_csv}")

    if results:
        mean_delta = sum(r["delta"] for r in results) / len(results)
        print(f"\n[Summary] clients={len(results)} mean_delta={mean_delta:+.4f}")


if __name__ == "__main__":
    main()
