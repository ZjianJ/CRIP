# methods/CKAFuse.py
# ------------------------------------------------------------
# CKAFuse (multi-client alignment only)
#   - build_feature_bank_for_model: build per-layer per-channel class-conditional feature bank
#   - CKAFuser: only keeps *multi-client* alignment + fusion (centroid-based)
# ------------------------------------------------------------
from typing import List, Dict, Optional,Tuple
import copy
import torch
from torch import nn
import torch.nn.functional as F
from typing import Dict, List
from .base import BaseFusion
import numpy as np
import os, json, csv, math
# ============================================================
# Feature bank: per-layer, per-channel, class-conditional mean map
# ============================================================
@torch.no_grad()
def build_feature_bank_for_model(
    model: nn.Module,
    local_loader,
    device: torch.device,
    layers_to_align: Optional[List[str]] = None,
    num_classes: int = 10,
    max_batches: Optional[int] = None,
    max_samples_per_class: Optional[int] = None,
    spatial_pooling: str = "flatten",  # "flatten" | "gap"
) -> Dict[str, List[torch.Tensor]]:
    """
    Build a feature bank for CKA channel alignment.

    Returns:
        feature_bank[layer_name] = list of length C_out
            each element is a 2D tensor X_c: [num_classes, D]
            D = H*W when spatial_pooling="flatten", else D=1 when "gap"

    Notes:
        - Uses forward hooks on layers_to_align (or all Conv2d/Linear if None).
        - For Conv2d: collects [B,C,H,W], aggregates per class (mean over samples).
        - For Linear: treats output as [B,C] and aggregates per class into [num_classes, C],
          then each "channel" has D=1 (a scalar) by default (flatten/gap are equivalent).
    """
    model.eval()
    model = model.to(device)

    # pick layers
    named_modules = dict(model.named_modules())
    if layers_to_align is None:
        layers_to_align = [
            name for name, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.Linear))
        ]
    else:
        # keep only existing
        layers_to_align = [n for n in layers_to_align if n in named_modules]

    # feature store per layer during forward
    feats_cache: Dict[str, torch.Tensor] = {}

    def _hook_factory(layer_name: str):
        def _hook(_m, _inp, out):
            # out can be Tensor or tuple; keep Tensor only
            if isinstance(out, (tuple, list)):
                out = out[0]
            feats_cache[layer_name] = out.detach()
        return _hook

    hooks = []
    for ln in layers_to_align:
        hooks.append(named_modules[ln].register_forward_hook(_hook_factory(ln)))

    # per layer accumulators
    # For conv: sum_maps: [K,C,H,W], count_cls: [K]
    # For linear: sum_vecs: [K,C], count_cls: [K]
    conv_sum: Dict[str, torch.Tensor] = {}
    lin_sum: Dict[str, torch.Tensor] = {}
    count: Dict[str, torch.Tensor] = {}

    # optional per-class sample cap
    per_cls_seen: Dict[str, torch.Tensor] = {}

    def _init_layer_acc(layer_name: str, feat: torch.Tensor):
        if layer_name in count:
            return
        K = num_classes
        if feat.dim() == 4:
            _, C, H, W = feat.shape
            conv_sum[layer_name] = torch.zeros((K, C, H, W), device=device, dtype=feat.dtype)
        elif feat.dim() == 2:
            _, C = feat.shape
            lin_sum[layer_name] = torch.zeros((K, C), device=device, dtype=feat.dtype)
        else:
            raise ValueError(f"Unsupported feature shape at {layer_name}: {feat.shape}")
        count[layer_name] = torch.zeros((K,), device=device, dtype=torch.long)
        per_cls_seen[layer_name] = torch.zeros((K,), device=device, dtype=torch.long)

    # iterate data
    for bidx, batch in enumerate(local_loader):
        if max_batches is not None and bidx >= max_batches:
            break

        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            x, y = batch[0], batch[1]
        else:
            raise ValueError("local_loader batch must be (x, y, ...)")

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long()
        feats_cache.clear()
        _ = model(x)

        for ln in layers_to_align:
            if ln not in feats_cache:
                continue
            feat = feats_cache[ln]
            _init_layer_acc(ln, feat)

            # conv features
            if feat.dim() == 4:
                # feat: [B,C,H,W]
                for cls in range(num_classes):
                    mask = (y == cls)
                    if not mask.any():
                        continue
                    idx = mask.nonzero(as_tuple=True)[0]

                    if max_samples_per_class is not None:
                        remaining = max_samples_per_class - per_cls_seen[ln][cls].item()
                        if remaining <= 0:
                            continue
                        if idx.numel() > remaining:
                            idx = idx[:remaining]

                    f_cls = feat[idx]                 # [n,C,H,W]
                    conv_sum[ln][cls] += f_cls.sum(0) # [C,H,W]
                    count[ln][cls] += f_cls.shape[0]
                    per_cls_seen[ln][cls] += f_cls.shape[0]

            # linear features
            elif feat.dim() == 2:
                # feat: [B,C]
                for cls in range(num_classes):
                    mask = (y == cls)
                    if not mask.any():
                        continue
                    idx = mask.nonzero(as_tuple=True)[0]

                    if max_samples_per_class is not None:
                        remaining = max_samples_per_class - per_cls_seen[ln][cls].item()
                        if remaining <= 0:
                            continue
                        if idx.numel() > remaining:
                            idx = idx[:remaining]

                    f_cls = feat[idx]                 # [n,C]
                    lin_sum[ln][cls] += f_cls.sum(0)  # [C]
                    count[ln][cls] += f_cls.shape[0]
                    per_cls_seen[ln][cls] += f_cls.shape[0]

    # remove hooks
    for h in hooks:
        h.remove()

    # build feature bank
    feature_bank: Dict[str, List[torch.Tensor]] = {}
    eps = 1e-12

    for ln in layers_to_align:
        if ln in conv_sum:
            sums = conv_sum[ln]  # [K,C,H,W]
            cnt = count[ln].clamp_min(0)  # [K]
            # avoid division by 0: classes with 0 samples -> keep zeros
            denom = cnt.to(sums.dtype).view(-1, 1, 1, 1).clamp_min(eps)
            avg = sums / denom  # [K,C,H,W]
            K, C, H, W = avg.shape

            per_ch: List[torch.Tensor] = []
            for c in range(C):
                maps = avg[:, c, :, :]  # [K,H,W]
                if spatial_pooling == "gap":
                    X = maps.mean(dim=(1, 2)).view(K, 1)   # [K,1]
                else:
                    X = maps.reshape(K, H * W)               # [K,H*W]
                per_ch.append(X.detach().cpu())
            feature_bank[ln] = per_ch

        elif ln in lin_sum:
            sums = lin_sum[ln]  # [K,C]
            cnt = count[ln].clamp_min(0)
            denom = cnt.to(sums.dtype).view(-1, 1).clamp_min(eps)
            avg = sums / denom  # [K,C]
            K, C = avg.shape

            per_ch: List[torch.Tensor] = []
            for c in range(C):
                X = avg[:, c].view(K, 1)  # [K,1]
                per_ch.append(X.detach().cpu())
            feature_bank[ln] = per_ch

    return feature_bank

@torch.no_grad()
def build_cross_feature_banks(
    client_models: Dict[int, nn.Module],
    client_loaders: Dict[int, object],
    device: torch.device,
    layers_to_align: Optional[List[str]] = None,
    num_classes: int = 10,
    max_batches: Optional[int] = None,
    max_samples_per_class: Optional[int] = None,
    spatial_pooling: str = "flatten",  # "flatten" | "gap"
) -> Dict[int, Dict[int, Dict[str, List[torch.Tensor]]]]:
    """
    Build CROSS feature banks:
        cross_banks[data_cid][model_cid] = feature_bank built by running model_cid on data_cid loader.

    Args:
        client_models: {model_cid: model}
        client_loaders: {data_cid: local_loader}
        device: torch.device
        layers_to_align, num_classes, max_batches, max_samples_per_class, spatial_pooling:
            same meaning as build_feature_bank_for_model.

    Returns:
        cross_banks: nested dict
            cross_banks[data_cid][model_cid][layer_name] = list(len=C_out_of_model_layer) of tensors [K,D] on CPU.
    """
    cross_banks: Dict[int, Dict[int, Dict[str, List[torch.Tensor]]]] = {}

    # To keep determinism in feature extraction for BN/Dropout etc.
    for model_cid, m in client_models.items():
        m.eval()

    for data_cid, loader in client_loaders.items():
        cross_banks[data_cid] = {}
        for model_cid, model in client_models.items():
            fb = build_feature_bank_for_model(
                model=model,
                local_loader=loader,
                device=device,
                layers_to_align=layers_to_align,
                num_classes=num_classes,
                max_batches=max_batches,
                max_samples_per_class=max_samples_per_class,
                spatial_pooling=spatial_pooling,
            )
            cross_banks[data_cid][model_cid] = fb

    return cross_banks

@torch.no_grad()
def build_feature_bank_for_model_samplemaps(
    model: nn.Module,
    local_loader,
    device: torch.device,
    layers_to_align: Optional[List[str]] = None,
    max_batches: Optional[int] = None,
    max_samples_total: int = 256,
    spatial_size: Optional[int] = 4,   # None=保持原H,W；建议2或4
    norm_mode: str = "per_sample_channel_l2",  
    eps: float = 1e-6,                             
) -> Dict[str, List[torch.Tensor]]:
    """
    Sample-level feature map bank.
    For Conv layer: store per-channel X_c [N, D] where D = spatial_size*spatial_size (or H*W if None).
    For Linear layer: store per-dim X_c [N, 1].
    """
    model.eval().to(device)

    named_modules = dict(model.named_modules())
    if layers_to_align is None:
        layers_to_align = [n for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    else:
        layers_to_align = [n for n in layers_to_align if n in named_modules]

    feats_cache: Dict[str, torch.Tensor] = {}

    def _hook_factory(ln: str):
        def _hook(_m, _inp, out):
            if isinstance(out, (tuple, list)):
                out = out[0]
            feats_cache[ln] = out.detach()
        return _hook

    hooks = [named_modules[ln].register_forward_hook(_hook_factory(ln)) for ln in layers_to_align]

    # per layer buffer: list of [n,C,D] chunks on CPU
    buf: Dict[str, List[torch.Tensor]] = {ln: [] for ln in layers_to_align}
    seen: Dict[str, int] = {ln: 0 for ln in layers_to_align}

    for bidx, batch in enumerate(local_loader):
        if max_batches is not None and bidx >= max_batches:
            break
        x, y = batch[0], batch[1]  # y unused, sample-level
        x = x.to(device, non_blocking=True)

        _ = model(x)

        for ln in layers_to_align:
            if ln not in feats_cache:
                continue
            if seen[ln] >= max_samples_total:
                continue

            feat = feats_cache[ln]  # Conv: [B,C,H,W]  Linear: [B,C]
            B = feat.shape[0]
            remain = max_samples_total - seen[ln]
            take = min(B, remain)
            f = feat[:take]


            if f.dim() == 4:
                # [n,C,H,W] -> downsample -> [n,C,s,s] -> [n,C,D]
                if spatial_size is not None:
                    f = F.adaptive_avg_pool2d(f, (spatial_size, spatial_size))
                n, C, H, W = f.shape
                f = f.reshape(n, C, H * W)  # D = H*W (after pooling)
            elif f.dim() == 2:
                # [n,C] -> [n,C,1]
                n, C = f.shape
                f = f.unsqueeze(-1)
            else:
                raise ValueError(f"Unsupported feature shape at {ln}: {f.shape}")

            # ✅ 【就在这里加：归一化】
            if norm_mode == "none":
                pass
            elif norm_mode == "per_sample_channel_zscore":
                mu = f.mean(dim=-1, keepdim=True)
                var = f.var(dim=-1, keepdim=True, unbiased=False)
                f = (f - mu) / (var + eps).sqrt()
            elif norm_mode == "per_sample_channel_l2":
                f = f / (f.norm(dim=-1, keepdim=True) + eps)
            else:
                raise ValueError(f"Unknown norm_mode: {norm_mode}")
            # ======================================================
            if bidx == 0 and ln == layers_to_align[0]:
                print("[NormCheck]", ln,
                    "mean=", float(f.mean().item()),
                    "std=", float(f.std().item()),
                    "l2mean=", float(f.norm(dim=-1).mean().item()))
            buf[ln].append(f.detach().cpu())
            seen[ln] += take

    for h in hooks:
        h.remove()

    feature_bank: Dict[str, List[torch.Tensor]] = {}
    for ln in layers_to_align:
        if len(buf[ln]) == 0:
            continue
        F_all = torch.cat(buf[ln], dim=0)  # [N,C,D]
        N, C, D = F_all.shape
        feature_bank[ln] = [F_all[:, c, :].contiguous() for c in range(C)]  # each [N,D]

    return feature_bank

@torch.no_grad()
def build_cross_feature_banks_samplemaps(
    client_models,
    client_loaders,
    device: torch.device,
    layers_to_align: Optional[List[str]] = None,
    max_batches: Optional[int] = None,
    max_samples_total: int = 256,
    spatial_size: Optional[int] = 4,
):
    cross_banks = {}

    # --- normalize models to dict ---
    if isinstance(client_models, dict):
        models_dict = client_models
    elif isinstance(client_models, (list, tuple)):
        models_dict = {i: m for i, m in enumerate(client_models)}
    else:
        raise TypeError(f"client_models must be dict or list/tuple, got {type(client_models)}")

    # --- normalize loaders to dict ---
    if isinstance(client_loaders, dict):
        loaders_dict = client_loaders
    elif isinstance(client_loaders, (list, tuple)):
        loaders_dict = {i: l for i, l in enumerate(client_loaders)}
    else:
        raise TypeError(f"client_loaders must be dict or list/tuple, got {type(client_loaders)}")

    for _, m in models_dict.items():
        m.eval()

    for data_cid, loader in loaders_dict.items():
        cross_banks[data_cid] = {}
        for model_cid, model in models_dict.items():   
            fb = build_feature_bank_for_model_samplemaps(
                model=model,
                local_loader=loader,
                device=device,
                layers_to_align=layers_to_align,
                max_batches=max_batches,
                max_samples_total=max_samples_total,
                spatial_size=spatial_size,
            )
            cross_banks[data_cid][model_cid] = fb

    return cross_banks

# ======================================================
# Linear CKA (Gram form) + matching helpers
# ============================================================
def cka_linear(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Linear CKA for X,Y: [N,D], computed via Gram matrices:
        CKA = trace(Gx Gy) / (||Gx||_F * ||Gy||_F),  Gx=XX^T, Gy=YY^T
    """
    assert X.dim() == 2 and Y.dim() == 2, f"Expect 2D tensors, got {X.shape}, {Y.shape}"
    # center columns
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    Gx = X @ X.t()
    Gy = Y @ Y.t()

    num = (Gx * Gy).sum()
    den = torch.sqrt((Gx * Gx).sum() + eps) * torch.sqrt((Gy * Gy).sum() + eps)
    return num / (den + eps)


def compute_channel_matching_from_similarity(
    S: torch.Tensor,
    sim_threshold: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Given similarity matrix S [C_A, C_B], return a matching:
        idx_A, idx_B: same length L
    Tries Hungarian (scipy), otherwise falls back to greedy.
    Optionally filters matches with S < sim_threshold.
    """
    C_A, C_B = S.shape
    S_cpu = S.detach().cpu()

    # Hungarian maximization -> minimize cost = -S
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment  # type: ignore

        cost = (-S_cpu).numpy()
        row_ind, col_ind = linear_sum_assignment(cost)
        idx_A = torch.tensor(row_ind, dtype=torch.long)
        idx_B = torch.tensor(col_ind, dtype=torch.long)
    except Exception:
        # greedy: pick best available in each row
        used_b = set()
        a_list, b_list = [], []
        for i in range(C_A):
            vals = S_cpu[i]
            # sort descending
            order = torch.argsort(vals, descending=True)
            picked = None
            for j in order.tolist():
                if j not in used_b:
                    picked = j
                    break
            if picked is None:
                continue
            used_b.add(picked)
            a_list.append(i)
            b_list.append(picked)
        idx_A = torch.tensor(a_list, dtype=torch.long)
        idx_B = torch.tensor(b_list, dtype=torch.long)

    if sim_threshold is not None:
        keep = (S_cpu[idx_A, idx_B] >= sim_threshold)
        idx_A = idx_A[keep]
        idx_B = idx_B[keep]

    return idx_A, idx_B


# ============================================================
# CKAFuser: multi-client alignment + centroid-based fusion
# ============================================================
class CKAFuser(BaseFusion):
    """
    Multi-client CKA channel alignment + centroid-based weighted parameter fusion.

    Public API:
        - fuse_multi_with_centroid(...): main function used by run_fusion_ckafuse.py
        - fuse(...): provided to satisfy BaseFusion; calls fuse_multi_with_centroid with defaults.
    """

    def __init__(
        self,
        device: torch.device,
        alpha: float = 0.5,  # ✅ 兼容 run_fusion_ckafuse.py 传参；multi-centroid里可不使用
        layers_to_align: Optional[List[str]] = None,
        sim_threshold: float = 0.0,
        use_uot: bool = False,
        # UOT params (only used when use_uot=True)
        ot_eps: float = 0.1,
        ot_rho: float = 1.0,
        ot_max_iter: int = 50,
        ot_row_mass_threshold: float = 1e-4,
        uot_topk: int = 16,

        # Analysis params
        transport_log_dir: Optional[str] = None,
        analysis_topk: int = 10,
        analysis_save_full: bool = False,
        analysis_temperature: float = 1.0,
    ):
        super().__init__(device=device)
        self.alpha = alpha  
        self.layers_to_align = layers_to_align
        self.sim_threshold = sim_threshold

        self.use_uot = use_uot
        self.ot_eps = ot_eps
        self.ot_rho = ot_rho
        self.ot_max_iter = ot_max_iter
        self.ot_row_mass_threshold = ot_row_mass_threshold
        self.uot_topk = uot_topk
        # Analysis
        self.transport_log_dir = transport_log_dir
        self.analysis_topk = analysis_topk      
        self.analysis_save_full = analysis_save_full
        self.analysis_temperature = analysis_temperature

    # ---------------- BaseFusion abstract method ----------------
    def fuse(self, client_models: List[nn.Module]) -> nn.Module:
        """
        Minimal implementation to satisfy BaseFusion.
        For multi-client fusion you should call fuse_multi_with_centroid(...) directly,
        because it needs feature banks.
        """
        if len(client_models) == 0:
            raise ValueError("client_models is empty")
        # fallback: just average state_dict (no alignment) if user calls this accidentally
        fused = copy.deepcopy(client_models[0]).to(self.device)
        with torch.no_grad():
            sd = fused.state_dict()
            sds = [m.state_dict() for m in client_models]
            for k in sd.keys():
                vals = [s[k].to(self.device) for s in sds]
                sd[k].copy_(torch.stack(vals, 0).mean(0))
        fused.load_state_dict(sd)
        return fused

    # ---------------- Internal helpers ----------------
    def _get_feature_layers(self, model: nn.Module) -> List[str]:
        if self.layers_to_align is not None:
            existing = dict(model.named_modules())
            return [n for n in self.layers_to_align if n in existing]
        return [
            name for name, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.Linear))
        ]

    def _assign_fused_layer(self, model: nn.Module, layer_name: str, fused_layer: nn.Module) -> None:
        parent_name, _, child_name = layer_name.rpartition(".")
        if parent_name == "":
            setattr(model, child_name, fused_layer)
        else:
            parent_module = dict(model.named_modules())[parent_name]
            setattr(parent_module, child_name, fused_layer)

    def _compute_channel_cka_matrix_2d(
        self,
        channel_mats_A: List[torch.Tensor],
        channel_mats_B: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        channel_mats_A: list of [N,D], len=C_A
        channel_mats_B: list of [N,D], len=C_B
        Returns S: [C_A, C_B]
        """
        C_A = len(channel_mats_A)
        C_B = len(channel_mats_B)
        if C_A == 0 or C_B == 0:
            return torch.zeros((C_A, C_B), device=self.device)

        # move to device and ensure float
        mats_A = [x.to(self.device).float() for x in channel_mats_A]
        mats_B = [x.to(self.device).float() for x in channel_mats_B]

        S = torch.zeros((C_A, C_B), device=self.device)
        for i in range(C_A):
            for j in range(C_B):
                # cka in [0,1] usually (can be slightly negative due to numerics)
                S[i, j] = cka_linear(mats_A[i], mats_B[j])
        return S

    def _get_channel_update_directions(
        self,
        init_model: nn.Module,
        client_models: Dict[int, nn.Module],
    ):
        """
        Return:
            directions[layer_name][cid][i] = normalized direction vector of channel i
        """
        directions: Dict[str, Dict[int, List[torch.Tensor]]] = {}

        init_sd = init_model.state_dict()

        for layer_name, init_layer in init_model.named_modules():
            if not isinstance(init_layer, (nn.Conv2d, nn.Linear)):
                continue

            directions[layer_name] = {}
            w0 = init_sd[f"{layer_name}.weight"]

            for cid, model in client_models.items():
                layer = dict(model.named_modules())[layer_name]
                wc = layer.weight.data

                C_out = wc.shape[0]
                dir_list = []

                for i in range(C_out):
                    delta = (wc[i] - w0[i]).reshape(-1)
                    norm = delta.norm() + 1e-12
                    dir_list.append(delta / norm)

                directions[layer_name][cid] = dir_list

        return directions

    def _channel_direction_similarity(
        self,
        d1: torch.Tensor,
        d2: torch.Tensor,
    ) -> float:
        return float(torch.dot(d1, d2))

    # ---------------- UOT alignment ----------------
    def _compute_transport_matrix_uot(self, S: torch.Tensor) -> torch.Tensor:
        """
        Unbalanced Sinkhorn OT on cost C = 1 - S.
        Returns transport matrix T [C_A, C_B].
        """
        # clamp similarity for numerical stability
        S = S.clamp(min=-1.0, max=1.0)
        tau = 0.2  # 0.1~0.5 常用
        C = 1.0 - (S / tau)

        C_A, C_B = C.shape
        if C_A == 0 or C_B == 0:
            return torch.zeros((C_A, C_B), device=self.device, dtype=C.dtype)

        eps = self.ot_eps
        rho = self.ot_rho
        max_iter = self.ot_max_iter

        # kernel
        K = torch.exp(-C / eps)  # [C_A, C_B]

        # uniform masses
        a = torch.full((C_A,), 1.0 / max(C_A, 1), device=self.device, dtype=K.dtype)
        b = torch.full((C_B,), 1.0 / max(C_B, 1), device=self.device, dtype=K.dtype)

        u = torch.ones_like(a)
        v = torch.ones_like(b)

        # tau = rho/(rho+eps)
        tau = rho / (rho + eps)

        # iterative scaling
        for _ in range(max_iter):
            Kv = K @ v + 1e-12
            u = (a / Kv).pow(tau)

            KTu = K.t() @ u + 1e-12
            v = (b / KTu).pow(tau)

        # transport
        T = (u.view(-1, 1) * K) * v.view(1, -1)
        return T

    def _uot_row_to_soft_alignment(
        self,
        row_T: torch.Tensor,
        topk: int = 0,
        eps: float = 1e-12,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Convert one row of T (length C_B) to (idxs, probs) where probs sum to 1.
        If row mass is too small, return None.
        """
        mass = row_T.sum()
        if mass.item() < self.ot_row_mass_threshold:
            return None

        probs = row_T / (mass + eps)

        if topk is not None and topk > 0 and topk < probs.numel():
            vals, idxs = torch.topk(probs, k=topk, largest=True)
            probs = vals / (vals.sum() + eps)
            return idxs, probs
        idxs = torch.arange(probs.numel(), device=probs.device)
        return idxs, probs


    # ===========================================================
    # 分析矩阵行分布并保存结果
    def _safe_mkdir(self, path: str):
        if path is None:
            return
        os.makedirs(path, exist_ok=True)

    def _analyze_and_save_row_distribution(
        self,
        M: torch.Tensor,
        save_dir: str,
        tag: str,
        mode: str,
        topk_save: int = 10,
        eps: float = 1e-12,
        temperature: float = 1.0,
        save_full: bool = False,
    ):
        """
        Analyze row-wise distribution of a matrix M [C_out, C_pool] by applying row-softmax,
        then save:
        - per-row stats CSV
        - summary JSON
        - topk mapping JSONL
        - (optional) full probs tensor .pt
        mode: e.g. "S_all_softmax" or "T_rowprob"
        """
        self._safe_mkdir(save_dir)
        M_cpu = M.detach().float().cpu()
        C_out, C_pool = M_cpu.shape
        if C_out == 0 or C_pool == 0:
            return

        # Row probability
        if mode == "T_rowprob":
            # Treat M as transport/mass; convert to conditional prob by row normalization
            row_mass = M_cpu.sum(dim=1)
            dead = row_mass < float(self.ot_row_mass_threshold)
            P = M_cpu / (row_mass.unsqueeze(1) + eps)
            P[dead] = 0.0
        else:
            # Default: softmax for similarity-like matrices
            # temperature: higher -> flatter; lower -> sharper
            P = torch.softmax(M_cpu / max(float(temperature), 1e-6), dim=1)
            row_mass = torch.ones(C_out)  # not meaningful here, keep for interface
            dead = torch.zeros(C_out, dtype=torch.bool)

        # top1 / topk
        top1_prob, top1_idx = P.max(dim=1)
        k = min(int(topk_save), C_pool)
        topk_prob, topk_idx = torch.topk(P, k=k, dim=1, largest=True)

        # entropy
        logP = torch.log(P + eps)
        entropy = -(P * logP).sum(dim=1)
        entropy[dead] = float("nan")
        uniform_entropy = math.log(C_pool)
        entropy_norm = entropy / (uniform_entropy + eps)

        # Save per-row CSV
        csv_path = os.path.join(save_dir, f"{tag}_{mode}_row_stats.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "row",
                "dead",
                "row_mass",
                "top1_idx",
                "top1_prob",
                "entropy",
                "entropy_norm",
                "topk_idxs_json",
                "topk_probs_json",
            ])
            for i in range(C_out):
                w.writerow([
                    i,
                    int(dead[i].item()),
                    float(row_mass[i].item()) if row_mass is not None else 1.0,
                    int(top1_idx[i].item()),
                    float(top1_prob[i].item()),
                    None if math.isnan(float(entropy[i])) else float(entropy[i].item()),
                    None if math.isnan(float(entropy_norm[i])) else float(entropy_norm[i].item()),
                    json.dumps(topk_idx[i].tolist(), ensure_ascii=False),
                    json.dumps(topk_prob[i].tolist(), ensure_ascii=False),
                ])

        # Save summary JSON
        top1_np = top1_prob.numpy().astype(np.float32)
        ent_np = entropy.numpy().astype(np.float32)
        entn_np = entropy_norm.numpy().astype(np.float32)
        mass_np = row_mass.numpy().astype(np.float32) if row_mass is not None else np.ones((C_out,), np.float32)

        def nanpercentile(a, q):
            a2 = a[~np.isnan(a)]
            if a2.size == 0:
                return float("nan")
            return float(np.percentile(a2, q))

        summary = {
            "tag": tag,
            "mode": mode,
            "shape": [int(C_out), int(C_pool)],
            "uniform_entropy": float(uniform_entropy),
            "dead_row_ratio": float(dead.float().mean().item()),
            "row_mass_mean": float(np.mean(mass_np)),
            "top1_prob_mean": float(np.mean(top1_np)),
            "top1_prob_median": float(np.median(top1_np)),
            "top1_prob_p90": float(nanpercentile(top1_np, 90)),
            "entropy_mean": None if np.all(np.isnan(ent_np)) else float(np.nanmean(ent_np)),
            "entropy_median": None if math.isnan(nanpercentile(ent_np, 50)) else float(nanpercentile(ent_np, 50)),
            "entropy_p90": None if math.isnan(nanpercentile(ent_np, 90)) else float(nanpercentile(ent_np, 90)),
            "entropy_norm_mean": None if np.all(np.isnan(entn_np)) else float(np.nanmean(entn_np)),
            "entropy_norm_median": None if math.isnan(nanpercentile(entn_np, 50)) else float(nanpercentile(entn_np, 50)),
            "entropy_norm_p90": None if math.isnan(nanpercentile(entn_np, 90)) else float(nanpercentile(entn_np, 90)),
        }

        json_path = os.path.join(save_dir, f"{tag}_{mode}_summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        # Save topk mapping JSONL
        map_path = os.path.join(save_dir, f"{tag}_{mode}_top{topk_save}.jsonl")
        with open(map_path, "w", encoding="utf-8") as f:
            for i in range(C_out):
                f.write(json.dumps({
                    "row": i,
                    "dead": bool(dead[i].item()),
                    "row_mass": float(row_mass[i].item()) if row_mass is not None else 1.0,
                    "topk_idx": topk_idx[i].tolist(),
                    "topk_prob": topk_prob[i].tolist(),
                }, ensure_ascii=False) + "\n")

        if save_full:
            torch.save(P, os.path.join(save_dir, f"{tag}_{mode}_P.pt"))

    def _save_alignment_and_fusion_weights(
        self,
        S_all: torch.Tensor,
        align_pool: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        pool_map: List[Tuple[int, int]],
        client_num_samples: Dict[int, int],
        target_cid: int,
        save_dir: str,
        tag: str,
        eps: float = 1e-12,
    ):
        """
        Save per-row alignment details and actual uot_only fusion weights:
        for each target channel row i:
            - pool candidates: (pool_idx -> cid, j)
            - p (uot prob)
            - sample_w (client_num_samples[cid])
            - w_item = sample_w * p
            - w_item_norm = w_item / (wt_self + sum w_item)
            - also record S_all[i, pool_idx]
        Output:
        - JSONL: one line per row i, with candidate list
        - CSV: flattened rows for easy pivot/filter
        """
        self._safe_mkdir(save_dir)
        S_cpu = S_all.detach().float().cpu()
        C_out, C_pool = S_cpu.shape

        wt_self = float(client_num_samples.get(target_cid, 1))

        # JSONL (one line per target row)
        jsonl_path = os.path.join(save_dir, f"{tag}_align_fusion.jsonl")
        # CSV (one line per candidate)
        csv_path = os.path.join(save_dir, f"{tag}_align_fusion_flat.csv")

        with open(jsonl_path, "w", encoding="utf-8") as fj, open(csv_path, "w", newline="", encoding="utf-8") as fc:
            w = csv.writer(fc)
            w.writerow([
                "row_i",
                "pool_rank",
                "pool_idx",
                "src_cid",
                "src_channel_j",
                "p_uot",
                "S_all",
                "sample_w",
                "w_item",
                "w_item_norm",
                "wt_self",
            ])

            for i in range(min(C_out, len(align_pool) + 10_000_000)):
                if i not in align_pool:
                    continue
                pool_idxs, probs = align_pool[i]
                pool_idxs = pool_idxs.detach().cpu().tolist()
                probs = probs.detach().float().cpu().tolist()

                cand = []
                w_items = []
                for r, (pool_idx, p) in enumerate(zip(pool_idxs, probs)):
                    if pool_idx < 0 or pool_idx >= len(pool_map):
                        continue
                    cid, j = pool_map[pool_idx]
                    sample_w = float(client_num_samples.get(cid, 1))
                    w_item = sample_w * float(p)
                    w_items.append(w_item)

                    s_val = float(S_cpu[i, pool_idx].item()) if (i < C_out and pool_idx < C_pool) else float("nan")

                    cand.append({
                        "rank": r,
                        "pool_idx": int(pool_idx),
                        "src_cid": int(cid),
                        "src_j": int(j),
                        "p_uot": float(p),
                        "S_all": s_val,
                        "sample_w": sample_w,
                        "w_item": w_item,
                    })

                denom = wt_self + float(sum(w_items)) + eps
                for c in cand:
                    c["w_item_norm"] = float(c["w_item"] / denom)

                fj.write(json.dumps({
                    "target_cid": int(target_cid),
                    "row_i": int(i),
                    "wt_self": wt_self,
                    "denom_total": float(denom),
                    "candidates": cand,
                }, ensure_ascii=False) + "\n")

                for c in cand:
                    w.writerow([
                        int(i),
                        int(c["rank"]),
                        int(c["pool_idx"]),
                        int(c["src_cid"]),
                        int(c["src_j"]),
                        float(c["p_uot"]),
                        float(c["S_all"]),
                        float(c["sample_w"]),
                        float(c["w_item"]),
                        float(c["w_item_norm"]),
                        float(wt_self),
                    ])

    # ============================================================


    # ============================================================
    # Main: multi-client fusion with alignment
    # ============================================================
    @torch.no_grad()
    def fuse_multi_with_centroid(
        self,
        client_models: Dict[int, nn.Module],
        client_feature_banks: Dict[int, Dict[str, List[torch.Tensor]]],
        selected_client_ids: List[int],
        base_client_id: int,
        dist_tau: float = 1.0,
        drop_ratio: float = 0.0,
    ) -> nn.Module:
        """
        Align all selected clients to a base client's channel space (per layer),
        then fuse parameters channel-wise using a centroid-distance weighting.

        Args:
            client_models: {cid: model}
            client_feature_banks: {cid: feature_bank}
            selected_client_ids: participating clients
            base_client_id: alignment reference client id
            dist_tau: temperature for exp(-dist/tau) client weighting (smaller -> pickier)
            drop_ratio: per-channel drop farthest clients by this ratio (0..1)

        Returns:
            fused_model: nn.Module
        """
        if base_client_id not in selected_client_ids:
            raise ValueError("base_client_id must be in selected_client_ids")
        if len(selected_client_ids) == 0:
            raise ValueError("selected_client_ids is empty")

        # fused model starts from base
        base_model = client_models[base_client_id]
        fused_model = copy.deepcopy(base_model).to(self.device)
        fused_model.eval()

        feature_layers = self._get_feature_layers(base_model)
        base_modules = dict(base_model.named_modules())

        # for each layer, align and fuse
        for layer_name in feature_layers:
            if layer_name not in base_modules:
                continue
            base_layer = base_modules[layer_name]
            if not isinstance(base_layer, (nn.Conv2d, nn.Linear)):
                continue
            if layer_name not in client_feature_banks.get(base_client_id, {}):
                # no bank for this layer
                continue

            channel_mats_base = client_feature_banks[base_client_id][layer_name]
            C_out = len(channel_mats_base)
            if C_out == 0:
                continue

            # precompute per-client alignments to base channels
            # align_per_client[cid][i] = (idxs, probs) in that client for base channel i
            align_per_client: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}

            for cid in selected_client_ids:
                if cid == base_client_id:
                    continue
                fb = client_feature_banks.get(cid, {})
                if layer_name not in fb:
                    continue

                mats_k = fb[layer_name]
                if len(mats_k) == 0:
                    continue

                S = self._compute_channel_cka_matrix_2d(channel_mats_base, mats_k)  # [C_out, C_k]

                if self.use_uot:
                    T = self._compute_transport_matrix_uot(S)  # [C_out, C_k]
                    per_i: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                    for i in range(C_out):
                        out = self._uot_row_to_soft_alignment(T[i], topk=self.uot_topk)
                        if out is None:
                            continue
                        idxs, probs = out
                        per_i[i] = (idxs.to(self.device), probs.to(self.device))
                    align_per_client[cid] = per_i
                else:
                    idx_A, idx_B = compute_channel_matching_from_similarity(S, sim_threshold=self.sim_threshold)
                    per_i: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                    for a, b in zip(idx_A.tolist(), idx_B.tolist()):
                        per_i[a] = (torch.tensor([b], device=self.device), torch.tensor([1.0], device=self.device))
                    align_per_client[cid] = per_i

            # fuse parameters for this layer
            if isinstance(base_layer, nn.Conv2d):
                fused_layer = copy.deepcopy(base_layer).to(self.device)
                has_bias = fused_layer.bias is not None

                for i in range(C_out):
                    # --------- build per-client aligned feature vector for this base channel i ----------
                    # z_base: [N,D]
                    z_list: List[torch.Tensor] = [channel_mats_base[i].to(self.device).float()]
                    cid_list: List[int] = [base_client_id]

                    for cid in selected_client_ids:
                        if cid == base_client_id:
                            continue
                        if cid not in align_per_client:
                            continue
                        if i not in align_per_client[cid]:
                            continue
                        idxs, probs = align_per_client[cid][i]
                        mats_k = client_feature_banks[cid][layer_name]
                        # weighted sum of features in that client
                        z = 0.0
                        for j, p in zip(idxs.tolist(), probs.tolist()):
                            z = z + float(p) * mats_k[j].to(self.device).float()
                        z_list.append(z)
                        cid_list.append(cid)

                    # if only base available, keep base params
                    if len(z_list) == 1:
                        continue

                    # centroid and client weights
                    z_stack = torch.stack(z_list, dim=0)  # [M, N, D]
                    centroid = z_stack.mean(dim=0)        # [N, D]
                    dists = torch.stack([(z - centroid).norm() for z in z_list], dim=0)  # [M]

                    M = dists.numel()
                    if drop_ratio > 0:
                        num_drop = int(M * drop_ratio)
                        num_keep = max(1, M - num_drop)
                        keep_idx = torch.topk(dists, k=num_keep, largest=False).indices
                    else:
                        keep_idx = torch.arange(M, device=self.device)

                    d_kept = dists[keep_idx]
                    w_client = torch.exp(-d_kept / max(dist_tau, 1e-12))
                    w_client = w_client / (w_client.sum() + 1e-12)

                    kept_cids = [cid_list[k.item()] for k in keep_idx]

                    # --------- parameter aggregation with same client weights ----------
                    w_i = torch.zeros_like(fused_layer.weight.data[i])
                    b_i = torch.zeros_like(fused_layer.bias.data[i]) if has_bias else None

                    for w, cid in zip(w_client.tolist(), kept_cids):
                        m = client_models[cid].to(self.device)
                        layer_k = dict(m.named_modules())[layer_name]
                        if not isinstance(layer_k, nn.Conv2d):
                            continue

                        if cid == base_client_id:
                            # base channel corresponds to itself
                            w_i += float(w) * layer_k.weight.data[i]
                            if has_bias:
                                b_i += float(w) * layer_k.bias.data[i]
                            continue

                        # aligned channel in client cid for base i
                        if cid not in align_per_client or i not in align_per_client[cid]:
                            continue
                        idxs, probs = align_per_client[cid][i]

                        # weighted mix of kernels from that client
                        w_mix = 0.0
                        b_mix = 0.0 if has_bias else None
                        for j, p in zip(idxs.tolist(), probs.tolist()):
                            w_mix = w_mix + float(p) * layer_k.weight.data[j]
                            if has_bias:
                                b_mix = b_mix + float(p) * layer_k.bias.data[j]

                        w_i += float(w) * w_mix
                        if has_bias:
                            b_i += float(w) * b_mix

                    fused_layer.weight.data[i].copy_(w_i)
                    if has_bias:
                        fused_layer.bias.data[i].copy_(b_i)

                self._assign_fused_layer(fused_model, layer_name, fused_layer)

            elif isinstance(base_layer, nn.Linear):
                fused_layer = copy.deepcopy(base_layer).to(self.device)
                has_bias = fused_layer.bias is not None
                out_features = fused_layer.weight.shape[0]

                # For Linear, treat "channels" as output neurons; feature bank provides one per output dim.
                for i in range(min(out_features, C_out)):
                    z_list: List[torch.Tensor] = [channel_mats_base[i].to(self.device).float()]
                    cid_list: List[int] = [base_client_id]

                    for cid in selected_client_ids:
                        if cid == base_client_id:
                            continue
                        if cid not in align_per_client:
                            continue
                        if i not in align_per_client[cid]:
                            continue
                        idxs, probs = align_per_client[cid][i]
                        mats_k = client_feature_banks[cid][layer_name]
                        z = 0.0
                        for j, p in zip(idxs.tolist(), probs.tolist()):
                            z = z + float(p) * mats_k[j].to(self.device).float()
                        z_list.append(z)
                        cid_list.append(cid)

                    if len(z_list) == 1:
                        continue

                    z_stack = torch.stack(z_list, dim=0)  # [M, N, D] but here D=1 typically
                    centroid = z_stack.mean(dim=0)
                    dists = torch.stack([(z - centroid).norm() for z in z_list], dim=0)

                    M = dists.numel()
                    if drop_ratio > 0:
                        num_drop = int(M * drop_ratio)
                        num_keep = max(1, M - num_drop)
                        keep_idx = torch.topk(dists, k=num_keep, largest=False).indices
                    else:
                        keep_idx = torch.arange(M, device=self.device)

                    d_kept = dists[keep_idx]
                    w_client = torch.exp(-d_kept / max(dist_tau, 1e-12))
                    w_client = w_client / (w_client.sum() + 1e-12)

                    kept_cids = [cid_list[k.item()] for k in keep_idx]

                    w_i = torch.zeros_like(fused_layer.weight.data[i])
                    b_i = torch.zeros_like(fused_layer.bias.data[i]) if has_bias else None

                    for w, cid in zip(w_client.tolist(), kept_cids):
                        m = client_models[cid].to(self.device)
                        layer_k = dict(m.named_modules())[layer_name]
                        if not isinstance(layer_k, nn.Linear):
                            continue

                        if cid == base_client_id:
                            w_i += float(w) * layer_k.weight.data[i]
                            if has_bias:
                                b_i += float(w) * layer_k.bias.data[i]
                            continue

                        if cid not in align_per_client or i not in align_per_client[cid]:
                            continue
                        idxs, probs = align_per_client[cid][i]

                        w_mix = 0.0
                        b_mix = 0.0 if has_bias else None
                        for j, p in zip(idxs.tolist(), probs.tolist()):
                            w_mix = w_mix + float(p) * layer_k.weight.data[j]
                            if has_bias:
                                b_mix = b_mix + float(p) * layer_k.bias.data[j]

                        w_i += float(w) * w_mix
                        if has_bias:
                            b_i += float(w) * b_mix

                    fused_layer.weight.data[i].copy_(w_i)
                    if has_bias:
                        fused_layer.bias.data[i].copy_(b_i)

                self._assign_fused_layer(fused_model, layer_name, fused_layer)

        return fused_model

    @torch.no_grad()
    def fuse_multi_with_alignment_only(
        self,
        client_models: Dict[int, nn.Module],
        client_feature_banks: Dict[int, Dict[str, List[torch.Tensor]]],
        selected_client_ids: List[int],
        base_client_id: int,
        client_num_samples: Optional[Dict[int, int]] = None,  
    ):
        """
        Ablation: given channel alignment results (CKA / UOT),
        directly fuse parameters WITHOUT centroid/distance weighting.

        Fusion is weighted by each client's data size (num samples).
        """
        if base_client_id not in selected_client_ids:
            raise ValueError("base_client_id must be in selected_client_ids")

        # fallback: if not provided, treat all clients equally
        if client_num_samples is None:
            client_num_samples = {cid: 1 for cid in selected_client_ids}
        else:
            # ensure every selected client has a positive weight
            client_num_samples = {
                cid: int(max(1, client_num_samples.get(cid, 1))) for cid in selected_client_ids
            }

        base_model = client_models[base_client_id]
        fused_model = copy.deepcopy(base_model).to(self.device)
        fused_model.eval()

        feature_layers = self._get_feature_layers(base_model)
        base_modules = dict(base_model.named_modules())

        for layer_name in feature_layers:
            if layer_name not in base_modules:
                continue
            base_layer = base_modules[layer_name]
            if not isinstance(base_layer, (nn.Conv2d, nn.Linear)):
                continue
            if layer_name not in client_feature_banks.get(base_client_id, {}):
                continue

            channel_mats_base = client_feature_banks[base_client_id][layer_name]
            C_out = len(channel_mats_base)
            if C_out == 0:
                continue

            # --------------------------------------------------
            # Step 1: compute alignment to base for each client
            # --------------------------------------------------
            align_per_client: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}

            for cid in selected_client_ids:
                if cid == base_client_id:
                    continue
                if layer_name not in client_feature_banks.get(cid, {}):
                    continue

                mats_k = client_feature_banks[cid][layer_name]
                if len(mats_k) == 0:
                    continue

                S = self._compute_channel_cka_matrix_2d(channel_mats_base, mats_k)

                if self.use_uot:
                    T = self._compute_transport_matrix_uot(S)
                    per_i = {}
                    for i in range(C_out):
                        out = self._uot_row_to_soft_alignment(T[i], topk=self.uot_topk)
                        if out is None:
                            continue
                        idxs, probs = out
                        per_i[i] = (idxs.to(self.device), probs.to(self.device))
                    align_per_client[cid] = per_i
                else:
                    idx_A, idx_B = compute_channel_matching_from_similarity(
                        S, sim_threshold=self.sim_threshold
                    )
                    per_i = {}
                    for a, b in zip(idx_A.tolist(), idx_B.tolist()):
                        per_i[a] = (
                            torch.tensor([b], device=self.device),
                            torch.tensor([1.0], device=self.device),
                        )
                    align_per_client[cid] = per_i

            # --------------------------------------------------
            # Step 2: direct parameter fusion (data-size weighted)
            # --------------------------------------------------
            if isinstance(base_layer, nn.Conv2d):
                fused_layer = copy.deepcopy(base_layer).to(self.device)
                has_bias = fused_layer.bias is not None

                for i in range(C_out):
                    # base contribution
                    w_base = float(client_num_samples.get(base_client_id, 1))
                    w_sum = w_base * base_layer.weight.data[i].to(self.device)
                    b_sum = (w_base * base_layer.bias.data[i].to(self.device)) if has_bias else None
                    w_total = w_base

                    for cid in selected_client_ids:
                        if cid == base_client_id:
                            continue
                        if cid not in align_per_client:
                            continue
                        if i not in align_per_client[cid]:
                            continue

                        w_c = float(client_num_samples.get(cid, 1))
                        layer_k = dict(client_models[cid].named_modules())[layer_name]
                        if not isinstance(layer_k, nn.Conv2d):
                            continue

                        idxs, probs = align_per_client[cid][i]

                        # mix within this client according to (idxs, probs)
                        w_mix = 0.0
                        b_mix = 0.0 if has_bias else None
                        for j, p in zip(idxs.tolist(), probs.tolist()):
                            w_mix = w_mix + float(p) * layer_k.weight.data[j].to(self.device)
                            if has_bias:
                                b_mix = b_mix + float(p) * layer_k.bias.data[j].to(self.device)

                        w_sum = w_sum + w_c * w_mix
                        if has_bias:
                            b_sum = b_sum + w_c * b_mix
                        w_total += w_c

                    fused_layer.weight.data[i].copy_(w_sum / max(w_total, 1e-12))
                    if has_bias:
                        fused_layer.bias.data[i].copy_(b_sum / max(w_total, 1e-12))

                self._assign_fused_layer(fused_model, layer_name, fused_layer)

            elif isinstance(base_layer, nn.Linear):
                fused_layer = copy.deepcopy(base_layer).to(self.device)
                has_bias = fused_layer.bias is not None
                out_features = fused_layer.weight.shape[0]

                for i in range(min(out_features, C_out)):
                    w_base = float(client_num_samples.get(base_client_id, 1))
                    w_sum = w_base * base_layer.weight.data[i].to(self.device)
                    b_sum = (w_base * base_layer.bias.data[i].to(self.device)) if has_bias else None
                    w_total = w_base

                    for cid in selected_client_ids:
                        if cid == base_client_id:
                            continue
                        if cid not in align_per_client:
                            continue
                        if i not in align_per_client[cid]:
                            continue

                        w_c = float(client_num_samples.get(cid, 1))
                        layer_k = dict(client_models[cid].named_modules())[layer_name]
                        if not isinstance(layer_k, nn.Linear):
                            continue

                        idxs, probs = align_per_client[cid][i]

                        w_mix = 0.0
                        b_mix = 0.0 if has_bias else None
                        for j, p in zip(idxs.tolist(), probs.tolist()):
                            w_mix = w_mix + float(p) * layer_k.weight.data[j].to(self.device)
                            if has_bias:
                                b_mix = b_mix + float(p) * layer_k.bias.data[j].to(self.device)

                        w_sum = w_sum + w_c * w_mix
                        if has_bias:
                            b_sum = b_sum + w_c * b_mix
                        w_total += w_c

                    fused_layer.weight.data[i].copy_(w_sum / max(w_total, 1e-12))
                    if has_bias:
                        fused_layer.bias.data[i].copy_(b_sum / max(w_total, 1e-12))

                self._assign_fused_layer(fused_model, layer_name, fused_layer)

        return fused_model

    @torch.no_grad()
    def fuse_personalized_by_channel_direction(
        self,
        init_model: nn.Module, #训练前的共同初始化模型
        client_models: Dict[int, nn.Module], #各客户端的本地模型
        client_num_samples: Optional[Dict[int, int]] = None, #各客户端的数据量
        sim_threshold: float = 0.2, #通道方向相似度阈值
    ):
        """
        Build a personalized model for EACH client by
        aggregating only channels with similar update directions.

        Returns:
            personalized_models: {cid: nn.Module}
        """
        if client_num_samples is None:
            client_num_samples = {cid: 1 for cid in client_models}

        device = self.device
        init_model = init_model.to(device)

        # 1) precompute channel update directions
        directions = self._get_channel_update_directions(init_model, client_models)

        personalized_models: Dict[int, nn.Module] = {}

        for target_cid in client_models:
            # start from its own model
            model_c = copy.deepcopy(client_models[target_cid]).to(device)
            model_c.eval()

            for layer_name, layer in model_c.named_modules():
                if not isinstance(layer, (nn.Conv2d, nn.Linear)):
                    continue

                w0 = init_model.state_dict()[f"{layer_name}.weight"]
                wc = layer.weight.data
                C_out = wc.shape[0]

                for i in range(C_out):
                    # target direction
                    d_t = directions[layer_name][target_cid][i]

                    weight_sum = 0.0
                    w_acc = torch.zeros_like(wc[i])
                    b_acc = 0.0 if layer.bias is not None else None

                    for cid, model_k in client_models.items():
                        d_k = directions[layer_name][cid][i]
                        sim = self._channel_direction_similarity(d_t, d_k)

                        if sim < sim_threshold:
                            continue 

                        w_k = client_num_samples.get(cid, 1) * max(sim, 0.0)

                        layer_k = dict(model_k.named_modules())[layer_name]
                        w_acc += w_k * layer_k.weight.data[i]
                        if layer.bias is not None:
                            b_acc += w_k * layer_k.bias.data[i]

                        weight_sum += w_k

                    # fallback：只用自己
                    if weight_sum < 1e-12:
                        continue

                    wc[i].copy_(w_acc / weight_sum)
                    if layer.bias is not None:
                        layer.bias.data[i].copy_(b_acc / weight_sum)

            personalized_models[target_cid] = model_c

        return personalized_models

    @torch.no_grad()
    def fuse_personalized_by_aligned_channel_direction(
        self,
        init_model: nn.Module,
        client_models: Dict[int, nn.Module],
        client_feature_banks: Dict[int, Dict[str, List[torch.Tensor]]],
        selected_client_ids: Optional[List[int]] = None,
        client_num_samples: Optional[Dict[int, int]] = None,
        sim_threshold: float = 0.2,
    ) -> Dict[int, nn.Module]:
        """
        Personalized channel-wise aggregation with:
            (1) CKA/UOT alignment to the TARGET client (per layer, per channel)
            (2) Direction-similarity gating based on weight-update directions (DeltaW wrt init_model)
            (3) Data-size * similarity weighted parameter averaging

        Returns:
            personalized_models: {target_cid: personalized_model}

        Notes:
            - Alignment reference (base) is *each target client itself*.
            - For each target channel i, other clients contribute an aligned mixture of their channels.
            - Direction similarity is computed between:
                target_dir(i)  vs  aligned_mix_dir_from_client(i)
        """
        device = self.device
        init_model = init_model.to(device).eval()

        if selected_client_ids is None:
            selected_client_ids = list(client_models.keys())

        # default data-size weights
        if client_num_samples is None:
            client_num_samples = {cid: 1 for cid in selected_client_ids}
        else:
            client_num_samples = {cid: int(max(1, client_num_samples.get(cid, 1))) for cid in selected_client_ids}

        # -------- helper: get per-channel delta vector (flatten) --------
        def _delta_vec(layer0_w: torch.Tensor, layer_w: torch.Tensor, i: int) -> torch.Tensor:
            # layer0_w, layer_w: full weight tensors of the layer
            return (layer_w[i] - layer0_w[i]).reshape(-1)

        # feature layers (Conv/Linear)
        any_model = client_models[selected_client_ids[0]]
        feature_layers = self._get_feature_layers(any_model)

        personalized_models: Dict[int, nn.Module] = {}
        #每个 target_cid 都会“自己当 base”，把其它客户端的通道对齐到 target 的通道空间。
        for target_cid in selected_client_ids:
            # 将自己设置为模板
            target_model = client_models[target_cid].to(device).eval()
            model_out = copy.deepcopy(target_model).to(device).eval()

            # 检测是否收集到了 target 的 feature bank
            if target_cid not in client_feature_banks:
                raise ValueError(f"Missing feature bank for target client {target_cid}")
            #提取 target 的 feature bank
            target_fb = client_feature_banks[target_cid]

            for layer_name in feature_layers:
                # layer existence checks
                if layer_name not in dict(target_model.named_modules()):
                    continue
                if layer_name not in dict(model_out.named_modules()):
                    continue
                if layer_name not in target_fb:
                    continue

                layer_t = dict(target_model.named_modules())[layer_name]
                layer_out = dict(model_out.named_modules())[layer_name]
                if not isinstance(layer_t, (nn.Conv2d, nn.Linear)):
                    continue

                # init weights for direction computation
                sd0 = init_model.state_dict()
                w0 = sd0.get(f"{layer_name}.weight", None)
                b0 = sd0.get(f"{layer_name}.bias", None)

                if w0 is None:
                    continue  # cannot compute delta directions without init weights

                # 将同一层的 target 通道特征矩阵提取出来
                channel_mats_base = target_fb[layer_name]
                C_out = len(channel_mats_base)
                if C_out == 0:
                    continue

                # -------- Step 1: compute alignments from each other client -> target (per layer) --------
                # align_per_client[cid][i] = (idxs, probs) meaning:
                #   for target channel i, take client's channels idxs mixed by probs
                align_per_client: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}

                for cid in selected_client_ids:
                    if cid == target_cid:
                        continue
                    fb = client_feature_banks.get(cid, {})
                    if layer_name not in fb:
                        continue

                    mats_k = fb[layer_name] # 其他 client 的通道特征 [C_k] 列表
                    if len(mats_k) == 0:
                        continue

                    S = self._compute_channel_cka_matrix_2d(channel_mats_base, mats_k)  # [C_out, C_k]

                    if self.use_uot:
                        T = self._compute_transport_matrix_uot(S)  # [C_out, C_k]
                        per_i: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                        for i in range(C_out):
                            out = self._uot_row_to_soft_alignment(T[i], topk=self.uot_topk)
                            if out is None:
                                continue
                            idxs, probs = out
                            per_i[i] = (idxs.to(device), probs.to(device))
                        align_per_client[cid] = per_i
                    else:
                        idx_A, idx_B = compute_channel_matching_from_similarity(S, sim_threshold=self.sim_threshold)
                        per_i: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                        for a, b in zip(idx_A.tolist(), idx_B.tolist()):
                            per_i[a] = (torch.tensor([b], device=device), torch.tensor([1.0], device=device))
                        align_per_client[cid] = per_i

                # -------- Step 2: per-channel personalized aggregation (aligned + direction-gated) --------
                has_bias = layer_out.bias is not None

                # weights in model_out to be updated
                W_out = layer_out.weight.data
                B_out = layer_out.bias.data if has_bias else None

                # target weights (for including itself and for direction baseline)
                W_t = layer_t.weight.data
                B_t = layer_t.bias.data if has_bias else None

                # init weights on device
                w0 = w0.to(device)
                if has_bias and b0 is not None:
                    b0 = b0.to(device)

                for i in range(min(C_out, W_out.shape[0])):
                    # target direction (normalized)
                    dt = _delta_vec(w0, W_t, i)
                    dt = dt / (dt.norm() + 1e-12)

                    # always include itself
                    wt_self = float(client_num_samples.get(target_cid, 1))
                    weight_sum = wt_self
                    w_acc = wt_self * W_t[i].clone()
                    b_acc = (wt_self * B_t[i].clone()) if has_bias else None

                    # aggregate from others if aligned & direction-similar
                    for cid in selected_client_ids:
                        if cid == target_cid:
                            continue
                        if cid not in align_per_client:
                            continue
                        if i not in align_per_client[cid]:
                            continue

                        idxs, probs = align_per_client[cid][i]

                        model_k = client_models[cid].to(device).eval()
                        layer_k = dict(model_k.named_modules())[layer_name]
                        if not isinstance(layer_k, type(layer_t)):
                            continue

                        # build aligned-mix direction for this client at target channel i
                        # mix deltas of its matched channels
                        dk_mix = 0.0
                        for j, p in zip(idxs.tolist(), probs.tolist()):
                            dj = _delta_vec(w0, layer_k.weight.data, j)
                            dk_mix = dk_mix + float(p) * dj
                        dk_mix = dk_mix / (dk_mix.norm() + 1e-12)

                        sim = float(torch.dot(dt, dk_mix))
                        if sim < sim_threshold:
                            continue

                        w_c = float(client_num_samples.get(cid, 1)) * max(sim, 0.0)

                        # build aligned-mix parameters from this client
                        w_mix = 0.0
                        b_mix = 0.0 if has_bias else None
                        for j, p in zip(idxs.tolist(), probs.tolist()):
                            w_mix = w_mix + float(p) * layer_k.weight.data[j]
                            if has_bias:
                                b_mix = b_mix + float(p) * layer_k.bias.data[j]

                        w_acc = w_acc + w_c * w_mix
                        if has_bias:
                            b_acc = b_acc + w_c * b_mix
                        weight_sum += w_c

                    # write back
                    W_out[i].copy_(w_acc / max(weight_sum, 1e-12))
                    if has_bias:
                        B_out[i].copy_(b_acc / max(weight_sum, 1e-12))

            personalized_models[target_cid] = model_out

        return personalized_models

    @torch.no_grad()
    def fuse_personalized_by_pooled_aligned_channel_direction(
        self,
        init_model: nn.Module,                                                  # 训练前的共同初始化模型
        client_models: Dict[int, nn.Module],                                    # 各客户端的本地模型
        client_feature_banks: Dict[int, Dict[str, List[torch.Tensor]]],         # 各客户端的特征银行
        selected_client_ids: Optional[List[int]] = None,                        # 参与融合的客户端列表
        client_num_samples: Optional[Dict[int, int]] = None,                    # 各客户端的数据量 
        sim_threshold: float = 0.2,                                             # 通道方向相似度阈值 
        gating_mode: str = "per_item",  # "overall" | "per_item"                # 门控模式
        topk_pool: Optional[int] = None,                                        # 若不为 None，用于限制池对齐的topk（覆盖 self.uot_topk）
        # 以自己为数据源的跨客户端特征银行（优先级高于 client_feature_banks）
        cross_feature_banks: Optional[Dict[int, Dict[int, Dict[str, List[torch.Tensor]]]]] = None,      
        align_data_source: str = "target",  # "target" | "self"                 # 对齐数据来源，用 target 客户端数据在各模型上提特征
    ) -> Dict[int, nn.Module]:
        """
        Personalized channel-wise aggregation with:
            (1) POOLED alignment: target layer channels aligned against a joint pool of
                all other clients' channels (per layer, per target channel).
            (2) Direction-similarity gating (DeltaW wrt init_model) with a switch:
                - gating_mode="overall": gate once on the mixed direction of pooled items
                - gating_mode="per_item": gate each pooled item independently
            (3) Data-size * similarity weighted parameter averaging

        Returns:
            personalized_models: {target_cid: personalized_model}

        Notes:
            - Alignment reference is each target client itself.
            - Pool items are indexed by (cid, j) meaning client cid's channel j.
            - Direction baseline uses w0[i] (target channel index) consistently for pooled items.
        """
        #统一获取 feature bank 的入口
        def _get_fb(data_cid: int, model_cid: int) -> Dict[str, List[torch.Tensor]]:
            """
            如果传入了 crossbank，就从 crossbank 里取：用 data_cid 的数据，在 model_cid 模型上提的特征库。
            如果没传 crossbank，则退回旧版：直接取 client_feature_banks[model_cid]
            Return feature bank for (data_cid, model_cid).
            Priority: cross_feature_banks if provided, else client_feature_banks[model_cid].
            """
            if cross_feature_banks is not None:
                return cross_feature_banks[data_cid][model_cid]
            if client_feature_banks is None:
                raise ValueError("Either cross_feature_banks or client_feature_banks must be provided.")
            return client_feature_banks[model_cid]
        
        if gating_mode not in ("overall", "per_item", "uot_only"):
            raise ValueError('gating_mode must be "overall" or "per_item"')
        device = self.device
        init_model = init_model.to(device).eval() #训练前的初始模型冻结

        if selected_client_ids is None:
            selected_client_ids = list(client_models.keys()) #若没指定，就默认参与的就是 client_models 里所有 key。

        # default data-size weights，没提供样本数，就所有客户端权重=1
        if client_num_samples is None:
            client_num_samples = {cid: 1 for cid in selected_client_ids}
        else:
            client_num_samples = {
                cid: int(max(1, client_num_samples.get(cid, 1))) for cid in selected_client_ids
            }

        # -------- helper: get per-channel delta vector (flatten) --------
        def _delta_vec_from_baseline(baseline_w_i: torch.Tensor, layer_w_j: torch.Tensor) -> torch.Tensor:
            # baseline_w_i: weight tensor for target channel i (same shape as layer_w_j)
            '''
            输入：两个通道权重张量（形状一样）
            输出：展平的差向量（用来算余弦相似度）。
            '''
            return (layer_w_j - baseline_w_i).reshape(-1)

        # feature layers (Conv/Linear)
        any_model = client_models[selected_client_ids[0]]
        feature_layers = self._get_feature_layers(any_model) #会返回 Conv2d/Linear 层名列表

        personalized_models: Dict[int, nn.Module] = {} #最终返回 {target_cid: 个性化模型}。

        ################################################################################
        # 每个 target_cid 都会“自己当 base”，把其它客户端的通道对齐到 target 的通道空间。
        ################################################################################
        for target_cid in selected_client_ids:
            # 输出模型从 target 拷贝一份，后面逐通道替换model_out参数。
            target_model = client_models[target_cid].to(device).eval()
            model_out = copy.deepcopy(target_model).to(device).eval()
            # 这里似乎没用啊？
            if align_data_source == "target":
                data_cid_for_align = target_cid
            elif align_data_source == "self":
                data_cid_for_align = None  # handled per model below
            else:
                raise ValueError('align_data_source must be "target" or "self"')

            # base feature bank (for target model)
            # 这里是在为参考系 target_cid 提取 feature bank
            if cross_feature_banks is not None:
                target_fb = _get_fb(target_cid, target_cid)
            else:
                # fallback old behavior
                if client_feature_banks is None or target_cid not in client_feature_banks:
                    raise ValueError(f"Missing feature bank for target client {target_cid}")
                target_fb = client_feature_banks[target_cid]
            #这里开始执行逐层处理
            for layer_name in feature_layers:
                # 这里是在检查 layer_name 在 target_model 和 model_out 中是否存在
                t_modules = dict(target_model.named_modules())
                o_modules = dict(model_out.named_modules())
                if layer_name not in t_modules or layer_name not in o_modules:
                    continue
                if layer_name not in target_fb:
                    continue
                # 提取 target 层模块
                layer_t = t_modules[layer_name]
                layer_out = o_modules[layer_name]
                if not isinstance(layer_t, (nn.Conv2d, nn.Linear)):
                    continue
                has_bias = layer_out.bias is not None
                # 从 init_model 取本层初始权重/偏置，用于后续的方向计算
                w0_full, b0_full = None, None
                if gating_mode != "uot_only":
                    sd0 = init_model.state_dict()
                    w0_full = sd0.get(f"{layer_name}.weight", None)
                    b0_full = sd0.get(f"{layer_name}.bias", None)
                    if w0_full is None:
                        continue
                if gating_mode != "uot_only":
                    w0_full = w0_full.to(device)
                    if has_bias and b0_full is not None:
                        b0_full = b0_full.to(device)

                # 拿到 target 本层每个通道的特征矩阵列表
                channel_mats_base = target_fb[layer_name]   # target 的通道特征列表
                C_out = len(channel_mats_base) #输出通道数
                if C_out == 0:
                    continue

                # ---------- Step 1: 构建联合池 pool（其它所有客户端该层的通道特征）----------
                pool_mats: List[torch.Tensor] = [] #池中通道特征矩阵列表
                pool_map: List[Tuple[int, int]] = []  # 通道在池中的索引(cid, j)

                for cid in selected_client_ids:
                    # 排除 target 自己
                    if cid == target_cid:
                        continue
                    #提取 cid 客户端的 feature bank
                    if cross_feature_banks is not None:
                        if align_data_source == "target":
                            fb = _get_fb(target_cid, cid)   # 用 target 数据在 model cid 上的 bank
                        else:
                            fb = _get_fb(cid, cid)          # self 模式：用 cid 自己数据在自己模型上的 bank
                    else:
                        fb = client_feature_banks.get(cid, {})
                    if layer_name not in fb:
                        continue
                    mats_k = fb[layer_name]
                    if len(mats_k) == 0:
                        continue
                    for j, mat in enumerate(mats_k):
                        #把该层的所有通道特征加入池，并记录来源 (cid, j)
                        pool_mats.append(mat)
                        pool_map.append((cid, j))
                # 池子为空就跳过
                if len(pool_mats) == 0:
                    continue

                # 计算 target 通道 vs pool 通道的 CKA 相似度矩阵
                S_all = self._compute_channel_cka_matrix_2d(channel_mats_base, pool_mats)
                if self.transport_log_dir is not None:
                    layer_dir = os.path.join(self.transport_log_dir, f"layer={layer_name}", f"target={target_cid}")
                    self._analyze_and_save_row_distribution(
                        M=S_all,
                        save_dir=layer_dir,
                        tag=f"{layer_name}_target{target_cid}",
                        mode="S_all_softmax",
                        topk_save=int(self.analysis_topk),
                        temperature=float(self.analysis_temperature),
                        save_full=bool(self.analysis_save_full),
                    )
                # align_pool[i] = (pool_idxs, probs) where pool_idxs indexes pool_map/pool_mats 计算对齐结果 align_pool
                align_pool: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

                if self.use_uot:
                    # UOT 对齐
                    T = self._compute_transport_matrix_uot(S_all)  # UOT 运输矩阵[C_out, C_pool]
                    if self.transport_log_dir is not None:
                        layer_dir = os.path.join(self.transport_log_dir, f"layer={layer_name}", f"target={target_cid}")
                        self._analyze_and_save_row_distribution(
                            M=T,
                            save_dir=layer_dir,
                            tag=f"{layer_name}_target{target_cid}",
                            mode="T_rowprob",
                            topk_save=int(self.analysis_topk),
                            save_full=bool(self.analysis_save_full),
                        )

                    k_use = self.uot_topk if topk_pool is None else int(topk_pool) #池对齐 topk
                    # 对每个 target 通道 i，取其在池中的 top-k 对齐结果
                    for i in range(C_out):
                        out = self._uot_row_to_soft_alignment(T[i], topk=k_use)
                        if out is None:
                            continue
                        idxs, probs = out
                        align_pool[i] = (idxs.to(device), probs.to(device))     #记录对齐结果
                else: # 非 UOT，每个 target 通道只选最相似的一个池通道（且相似度过阈值）。
                    # simple baseline: per target channel pick top-1 pooled channel if >= self.sim_threshold
                    for i in range(C_out):
                        vals, idxs = torch.topk(S_all[i], k=1, largest=True)
                        if float(vals[0]) < float(self.sim_threshold):
                            continue
                        align_pool[i] = (idxs.to(device), torch.tensor([1.0], device=device))

                # 保存对齐和融合权重日志
                if self.transport_log_dir is not None:
                    print("[UOT-LOG] transport_log_dir =", self.transport_log_dir)
                    layer_dir = os.path.join(self.transport_log_dir, f"layer={layer_name}", f"target={target_cid}")
                    self._save_alignment_and_fusion_weights(
                        S_all=S_all,
                        align_pool=align_pool,
                        pool_map=pool_map,
                        client_num_samples=client_num_samples,
                        target_cid=target_cid,
                        save_dir=layer_dir,
                        tag=f"{layer_name}_target{target_cid}",
                    )

                # ---------- Step 2: per-channel personalized aggregation (pooled-aligned + gated) ----------
                #判断是否有 bias，并取权重引用
                has_bias = layer_out.bias is not None

                W_out = layer_out.weight.data
                B_out = layer_out.bias.data if has_bias else None

                W_t = layer_t.weight.data
                B_t = layer_t.bias.data if has_bias else None


                # cache layers for this layer_name to avoid repeated dict lookup
                # (still minimal change / safe) 缓存每个客户端该层 layer 对象（避免反复查字典）
                layer_cache: Dict[int, nn.Module] = {}
                for cid in selected_client_ids:
                    m = client_models[cid].to(device).eval()
                    layer_cache[cid] = dict(m.named_modules()).get(layer_name, None)

                for i in range(min(C_out, W_out.shape[0])):
                    # 计算 target 通道 i 的更新方向 dt: dt = (W_t[i] - w0_full[i])
                    if gating_mode != "uot_only":
                        dt = (W_t[i] - w0_full[i]).reshape(-1)
                        dt = dt / (dt.norm() + 1e-12)

                    # always include itself
                    wt_self = float(client_num_samples.get(target_cid, 1))
                    weight_sum = wt_self    # 总权重，先加上自己的（这里的权重是从客户端数据量client_num_samples中获取的）
                    w_acc = wt_self * W_t[i].clone() # 权重 X 模型权重参数
                    b_acc = (wt_self * B_t[i].clone()) if has_bias else None    # 权重 X 模型偏置参数
                    # 如果池里没有对齐项，直接用自己
                    if i not in align_pool:
                        W_out[i].copy_(w_acc / max(weight_sum, 1e-12))
                        if has_bias:
                            B_out[i].copy_(b_acc / max(weight_sum, 1e-12))
                        continue

                    pool_idxs, probs = align_pool[i] #取对齐到通道 i 的池项集合，其中参数的含义：
                    """
                    这一步取出来了UOT对某个通道的匹配方案
                    pool_idxs：一个 1D tensor，里面是池中的索引（比如 [13, 201, 7, ...]）。
                    probs：一个 1D tensor，长度与 pool_idxs 相同，对应每个池项的“对齐概率/混合权重”。通常 probs.sum() = 1。
                    """
                    # ----- gating_mode = "overall": gate once on mixed direction of pooled items -----
                    if gating_mode == "overall":
                        # 初始化“混合方向向量” dk_mix
                        dk_mix = torch.zeros_like(dt)
                        for pool_idx, p in zip(pool_idxs.tolist(), probs.tolist()):
                            cid, j = pool_map[pool_idx]
                            layer_k = layer_cache.get(cid, None)
                            if layer_k is None or not isinstance(layer_k, type(layer_t)):
                                continue
                            # 计算池项的“更新向量” dj（相对 init 的 target 通道 i）
                            dj = _delta_vec_from_baseline(w0_full[i], layer_k.weight.data[j])
                            dk_mix += float(p) * dj

                        dk_mix = dk_mix / (dk_mix.norm() + 1e-12)
                        sim_overall = float(torch.dot(dt, dk_mix))
                        if sim_overall >= sim_threshold:
                            sim_overall = max(sim_overall, 0.0)
                            for pool_idx, p in zip(pool_idxs.tolist(), probs.tolist()):
                                cid, j = pool_map[pool_idx]
                                layer_k = layer_cache.get(cid, None)
                                if layer_k is None or not isinstance(layer_k, type(layer_t)):
                                    continue

                                w_item = float(client_num_samples.get(cid, 1)) * float(p) * sim_overall

                                w_acc = w_acc + w_item * layer_k.weight.data[j]
                                if has_bias:
                                    b_acc = b_acc + w_item * layer_k.bias.data[j]
                                weight_sum += w_item

                    # ----- gating_mode = "per_item": gate each pooled item independently -----
                    elif gating_mode == "per_item":
                        for pool_idx, p in zip(pool_idxs.tolist(), probs.tolist()):
                            cid, j = pool_map[pool_idx]     #把池索引映射回真实来源：哪个客户端、哪个通道
                            layer_k = layer_cache.get(cid, None)
                            if layer_k is None or not isinstance(layer_k, type(layer_t)):
                                continue
                            # 计算池项的“更新向量” dj（相对 init 的 target 通道 i）
                            dj = _delta_vec_from_baseline(w0_full[i], layer_k.weight.data[j])
                            dj = dj / (dj.norm() + 1e-12)
                            # 算方向相似度（余弦相似度）
                            sim_item = float(torch.dot(dt, dj))
                            # “逐项门控”：不过阈值直接丢掉这个候选通道
                            if sim_item < sim_threshold:
                                continue
                            # 计算该候选通道最终参与融合的权重 w_item
                            w_item = float(client_num_samples.get(cid, 1)) * float(p) * max(sim_item, 0.0)

                            w_acc = w_acc + w_item * layer_k.weight.data[j]
                            if has_bias:
                                b_acc = b_acc + w_item * layer_k.bias.data[j]
                            weight_sum += w_item

                    else:  # "uot_only"
                        for pool_idx, p in zip(pool_idxs.tolist(), probs.tolist()):
                            cid, j = pool_map[pool_idx]
                            layer_k = layer_cache.get(cid, None)
                            if layer_k is None or not isinstance(layer_k, type(layer_t)):
                                continue

                            # 只用 UOT 的对齐权重 p（可叠加数据量）
                            w_item = float(client_num_samples.get(cid, 1)) * float(p)

                            w_acc = w_acc + w_item * layer_k.weight.data[j]
                            if has_bias:
                                b_acc = b_acc + w_item * layer_k.bias.data[j]
                            weight_sum += w_item

                    # write back
                    W_out[i].copy_(w_acc / max(weight_sum, 1e-12))
                    if has_bias:
                        B_out[i].copy_(b_acc / max(weight_sum, 1e-12))

            personalized_models[target_cid] = model_out

        return personalized_models
