# methods/CRIP.py
# ------------------------------------------------------------
# CRIP: channel-level representation injection for personalized
# one-shot federated learning.
#
# This module implements the main algorithm from the paper:
#   1. Run a target-domain calibration mini-batch through the target
#      and source feature extractors.
#   2. Compute channel-wise linear CKA between target and source
#      intermediate activations.
#   3. Select top-1 or top-k aligned source channels per target channel.
#   4. During inference, inject the aligned source representations into
#      the target model without updating model parameters.
# ------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F


Batch = Union[torch.Tensor, Sequence[object], Mapping[str, object]]


def get_module_by_path(model: nn.Module, path: str) -> nn.Module:
    """Return a nested module using dotted paths such as layer4.1.bn2."""
    cur: nn.Module = model
    for name in path.split("."):
        if name.isdigit():
            cur = cur[int(name)]  # type: ignore[index]
        else:
            cur = getattr(cur, name)
    return cur


def get_x_from_batch(batch: Batch) -> torch.Tensor:
    """Extract the input tensor from common DataLoader batch formats."""
    if torch.is_tensor(batch):
        return batch
    if isinstance(batch, (tuple, list)):
        if len(batch) == 0 or not torch.is_tensor(batch[0]):
            raise ValueError("Batch tuple/list must contain an input tensor at index 0.")
        return batch[0]
    if isinstance(batch, Mapping):
        for key in ("x", "image", "img", "inputs", "input"):
            value = batch.get(key)
            if torch.is_tensor(value):
                return value
        raise KeyError("Cannot find an input tensor in batch dict.")
    raise TypeError(f"Unsupported batch type: {type(batch)!r}")


def get_xy_from_batch(batch: Batch) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract input and label tensors from common DataLoader batch formats."""
    if isinstance(batch, (tuple, list)):
        if len(batch) < 2 or not torch.is_tensor(batch[0]) or not torch.is_tensor(batch[1]):
            raise ValueError("Batch tuple/list must contain tensors at indices 0 and 1.")
        return batch[0], batch[1]
    if isinstance(batch, Mapping):
        x = get_x_from_batch(batch)
        for key in ("y", "label", "target", "labels"):
            value = batch.get(key)
            if torch.is_tensor(value):
                return x, value
        raise KeyError("Cannot find a label tensor in batch dict.")
    raise TypeError(f"Unsupported labelled batch type: {type(batch)!r}")


class LayerOutputCollector:
    """Forward-hook collector for one or more module outputs."""

    def __init__(self, model: nn.Module, layer_paths: Sequence[str]):
        self.model = model
        self.layer_paths = list(layer_paths)
        self.outputs: Dict[str, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def install(self) -> None:
        for path in self.layer_paths:
            module = get_module_by_path(self.model, path)
            self._handles.append(module.register_forward_hook(self._make_hook(path)))

    def clear(self) -> None:
        self.outputs.clear()

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.clear()

    def _make_hook(self, path: str):
        def hook(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output):
            if isinstance(output, (tuple, list)):
                output = output[0]
            if torch.is_tensor(output):
                self.outputs[path] = output.detach()

        return hook


def channel_gram_flat(
    feats: torch.Tensor,
    device: Union[str, torch.device],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Build centered per-channel Gram matrices and flatten them.

    Args:
        feats: Tensor shaped [N, C, ...]. For conv maps this is [N, C, H, W].

    Returns:
        Tensor shaped [C, N*N], where each row is vec(X_c X_c^T).
    """
    if feats.dim() < 2:
        raise ValueError(f"Expected features shaped [N,C,...], got {tuple(feats.shape)}")

    n = feats.shape[0]
    c = feats.shape[1]
    x = feats.reshape(n, c, -1).permute(1, 0, 2).contiguous()
    x = x.to(device=device, dtype=dtype)
    x = x - x.mean(dim=1, keepdim=True)
    gram = torch.bmm(x, x.transpose(1, 2))
    return gram.reshape(c, n * n)


def cka_similarity_matrix(
    target_feats: torch.Tensor,
    source_feats: torch.Tensor,
    device: Union[str, torch.device],
    block_rows: int = 64,
    block_cols: int = 64,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Compute channel-wise linear CKA.

    Args:
        target_feats: [N, C_t, ...]
        source_feats: [N, C_s, ...]

    Returns:
        CPU tensor S shaped [C_t, C_s], larger means more similar.
    """
    if target_feats.shape[0] != source_feats.shape[0]:
        n = min(target_feats.shape[0], source_feats.shape[0])
        target_feats = target_feats[:n]
        source_feats = source_feats[:n]
    if target_feats.shape[0] == 0:
        raise ValueError("Cannot compute CKA with zero calibration samples.")

    kt = channel_gram_flat(target_feats, device=device, dtype=dtype)
    ks = channel_gram_flat(source_feats, device=device, dtype=dtype)

    ct, _ = kt.shape
    cs, _ = ks.shape
    nt = (kt * kt).sum(dim=1).clamp_min(1e-12).sqrt().detach().cpu()
    ns = (ks * ks).sum(dim=1).clamp_min(1e-12).sqrt().detach().cpu()

    sim = torch.empty((ct, cs), dtype=torch.float32, device="cpu")
    for i0 in range(0, ct, block_rows):
        i1 = min(ct, i0 + block_rows)
        row_parts = []
        kt_blk = kt[i0:i1]
        for j0 in range(0, cs, block_cols):
            j1 = min(cs, j0 + block_cols)
            score = kt_blk @ ks[j0:j1].transpose(0, 1)
            row_parts.append(score.detach().cpu())
        score_row = torch.cat(row_parts, dim=1)
        denom = (nt[i0:i1].unsqueeze(1) * ns.unsqueeze(0)).clamp_min(1e-12)
        sim[i0:i1] = score_row / denom

    del kt, ks
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return sim


def compute_top1_mapping(similarity: torch.Tensor) -> Tuple[torch.LongTensor, torch.Tensor]:
    """Return one best source channel for each target channel."""
    idx = torch.argmax(similarity, dim=1, keepdim=True).to(torch.long)
    weight = torch.ones_like(idx, dtype=torch.float32)
    return idx, weight


def compute_topk_mapping(
    similarity: torch.Tensor,
    topk: int,
    temperature: float = 1.0,
) -> Tuple[torch.LongTensor, torch.Tensor]:
    """Return top-k source channels and softmax weights per target channel."""
    if similarity.dim() != 2:
        raise ValueError(f"Expected a 2D similarity matrix, got {tuple(similarity.shape)}")
    k = min(max(int(topk), 1), similarity.shape[1])
    vals, idx = torch.topk(similarity, k=k, dim=1)
    logits = vals / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values
    weight = torch.softmax(logits, dim=1).to(torch.float32)
    return idx.to(torch.long), weight


@dataclass
class CRIPLayerPlan:
    """Fixed channel correspondences for one target injection layer."""

    layer_path: str
    source_indices: Dict[int, torch.LongTensor]
    source_channel_weights: Dict[int, torch.Tensor]
    source_weights: Dict[int, float]
    alpha: float = 0.8
    injection_mode: str = "residual"
    align_mean_std: bool = False
    match_mode: str = "top1"
    topk: int = 1
    mean_similarity: Optional[Dict[int, float]] = None


def _as_model_dict(models: Union[Sequence[nn.Module], Mapping[int, nn.Module]]) -> Dict[int, nn.Module]:
    if isinstance(models, Mapping):
        return {int(k): v for k, v in models.items()}
    return {i: m for i, m in enumerate(models)}


def _cache_calibration_inputs(
    calibration_loader: Iterable[Batch],
    max_batches: int,
) -> List[torch.Tensor]:
    cached: List[torch.Tensor] = []
    for batch_id, batch in enumerate(calibration_loader):
        if batch_id >= int(max_batches):
            break
        cached.append(get_x_from_batch(batch).detach().cpu())
    if not cached:
        raise RuntimeError("Calibration loader produced no batches.")
    return cached


@torch.no_grad()
def _collect_features(
    model: nn.Module,
    cached_inputs: Sequence[torch.Tensor],
    layer_paths: Sequence[str],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    model.eval()
    model.to(device)
    collector = LayerOutputCollector(model, layer_paths)
    collector.install()
    output_lists: Dict[str, List[torch.Tensor]] = {path: [] for path in layer_paths}

    try:
        for xb_cpu in cached_inputs:
            collector.clear()
            xb = xb_cpu.to(device, non_blocking=True)
            _ = model(xb)
            for path in layer_paths:
                if path not in collector.outputs:
                    raise RuntimeError(f"Layer '{path}' did not produce a tensor output.")
                output_lists[path].append(collector.outputs[path].detach().cpu().float())
    finally:
        collector.remove()

    return {path: torch.cat(parts, dim=0) for path, parts in output_lists.items()}


@torch.no_grad()
def build_crip_plans(
    target_model: nn.Module,
    source_models: Union[Sequence[nn.Module], Mapping[int, nn.Module]],
    calibration_loader: Iterable[Batch],
    layer_paths: Sequence[str],
    device: Union[str, torch.device] = "cpu",
    max_calibration_batches: int = 1,
    alpha: float = 0.8,
    match_mode: str = "top1",
    topk: int = 10,
    temperature: float = 1.0,
    injection_mode: str = "residual",
    align_mean_std: bool = False,
    block_rows: int = 64,
    block_cols: int = 64,
) -> Dict[str, CRIPLayerPlan]:
    """
    Calibrate CRIP channel alignments on target-domain local data.

    The returned plans are fixed and can be reused for all later inference
    samples from the target client.
    """
    if match_mode not in {"top1", "topk"}:
        raise ValueError("match_mode must be 'top1' or 'topk'.")
    if injection_mode not in {"residual", "convex"}:
        raise ValueError("injection_mode must be 'residual' or 'convex'.")

    source_dict = _as_model_dict(source_models)
    if not source_dict:
        raise ValueError("source_models must contain at least one model.")

    dev = torch.device(device)
    layers = list(layer_paths)
    cached_inputs = _cache_calibration_inputs(calibration_loader, max_calibration_batches)

    target_feats = _collect_features(target_model, cached_inputs, layers, dev)
    source_feats: Dict[int, Dict[str, torch.Tensor]] = {}
    for sid, model in source_dict.items():
        source_feats[sid] = _collect_features(model, cached_inputs, layers, dev)

    uniform_source_weight = 1.0 / len(source_dict)
    plans: Dict[str, CRIPLayerPlan] = {}

    for layer_path in layers:
        idx_by_source: Dict[int, torch.LongTensor] = {}
        channel_weight_by_source: Dict[int, torch.Tensor] = {}
        mean_similarity: Dict[int, float] = {}

        for sid in sorted(source_dict):
            sim = cka_similarity_matrix(
                target_feats=target_feats[layer_path],
                source_feats=source_feats[sid][layer_path],
                device=dev,
                block_rows=block_rows,
                block_cols=block_cols,
            )
            if match_mode == "top1":
                idx, weight = compute_top1_mapping(sim)
            else:
                idx, weight = compute_topk_mapping(sim, topk=topk, temperature=temperature)

            idx_by_source[sid] = idx.contiguous()
            channel_weight_by_source[sid] = weight.contiguous().float()
            chosen_scores = sim.gather(1, idx).mean(dim=1)
            mean_similarity[sid] = float(chosen_scores.mean().item())

        plans[layer_path] = CRIPLayerPlan(
            layer_path=layer_path,
            source_indices=idx_by_source,
            source_channel_weights=channel_weight_by_source,
            source_weights={sid: uniform_source_weight for sid in source_dict},
            alpha=float(alpha),
            injection_mode=injection_mode,
            align_mean_std=bool(align_mean_std),
            match_mode=match_mode,
            topk=int(topk if match_mode == "topk" else 1),
            mean_similarity=mean_similarity,
        )

    return plans


def _match_mean_std(source: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = (0,) + tuple(range(2, source.dim()))
    mu_s = source.mean(dim=dims, keepdim=True)
    mu_t = target.mean(dim=dims, keepdim=True)
    std_s = source.var(dim=dims, unbiased=False, keepdim=True).add(eps).sqrt()
    std_t = target.var(dim=dims, unbiased=False, keepdim=True).add(eps).sqrt()
    return (source - mu_s) / std_s * std_t + mu_t


def _select_weighted_channels(
    source: torch.Tensor,
    indices: torch.LongTensor,
    weights: torch.Tensor,
    target_shape: torch.Size,
) -> torch.Tensor:
    """Map source channels to target channels using a fixed [C_t, K] plan."""
    if source.dim() < 2:
        raise ValueError(f"Expected source shaped [B,C,...], got {tuple(source.shape)}")
    if source.shape[0] != target_shape[0]:
        raise ValueError("Source and target batch sizes must match during CRIP inference.")

    ct, k = indices.shape
    if ct != int(target_shape[1]):
        raise ValueError(f"Plan has {ct} target channels, but target layer has {target_shape[1]}.")

    idx_flat = indices.reshape(-1).to(source.device)
    selected = torch.index_select(source, dim=1, index=idx_flat)
    spatial = tuple(source.shape[2:])
    selected = selected.reshape(source.shape[0], ct, k, *spatial)

    w_shape = (1, ct, k) + (1,) * len(spatial)
    weighted = selected * weights.to(source.device, dtype=source.dtype).reshape(w_shape)
    mixed = weighted.sum(dim=2)

    if tuple(mixed.shape[2:]) != tuple(target_shape[2:]):
        if mixed.dim() == 4 and len(target_shape) == 4:
            mixed = F.interpolate(
                mixed,
                size=tuple(target_shape[2:]),
                mode="bilinear",
                align_corners=False,
            )
        else:
            raise ValueError(
                "Source and target feature shapes differ and automatic resize is only "
                "implemented for 2D feature maps."
            )
    return mixed


class CRIPPersonalizer(nn.Module):
    """
    Parameter-free CRIP inference wrapper for one target client.

    The target model's parameters are not modified. Source models are used
    only to extract aligned intermediate representations for each input.
    """

    def __init__(
        self,
        target_model: nn.Module,
        source_models: Union[Sequence[nn.Module], Mapping[int, nn.Module]],
        plans: Mapping[str, CRIPLayerPlan],
        device: Union[str, torch.device] = "cpu",
    ):
        super().__init__()
        self.target_model = target_model
        self.source_ids = sorted(_as_model_dict(source_models).keys())
        self.source_models = nn.ModuleDict(
            {str(sid): _as_model_dict(source_models)[sid] for sid in self.source_ids}
        )
        self.plans = dict(plans)
        self.device = torch.device(device)

        self.target_model.to(self.device)
        for model in self.source_models.values():
            model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        self.target_model.eval()
        for model in self.source_models.values():
            model.eval()

        source_outputs = self._collect_source_outputs(x)
        return self._forward_target_with_injection(x, source_outputs)

    @torch.no_grad()
    def _collect_source_outputs(self, x: torch.Tensor) -> Dict[str, Dict[int, torch.Tensor]]:
        layer_paths = list(self.plans.keys())
        outputs: Dict[str, Dict[int, torch.Tensor]] = {path: {} for path in layer_paths}
        collectors: List[Tuple[int, LayerOutputCollector]] = []

        try:
            for sid in self.source_ids:
                model = self.source_models[str(sid)]
                collector = LayerOutputCollector(model, layer_paths)
                collector.install()
                collectors.append((sid, collector))

            for sid, collector in collectors:
                collector.clear()
                _ = self.source_models[str(sid)](x)
                for path in layer_paths:
                    if path in collector.outputs:
                        outputs[path][sid] = collector.outputs[path].detach()
        finally:
            for _sid, collector in collectors:
                collector.remove()

        return outputs

    def _forward_target_with_injection(
        self,
        x: torch.Tensor,
        source_outputs: Dict[str, Dict[int, torch.Tensor]],
    ) -> torch.Tensor:
        patches: List[Tuple[nn.Module, object]] = []

        try:
            for layer_path, plan in self.plans.items():
                module = get_module_by_path(self.target_model, layer_path)
                original_forward = module.forward
                patches.append((module, original_forward))
                layer_source_outputs = source_outputs.get(layer_path, {})

                def make_forward(orig_forward, layer_plan: CRIPLayerPlan, src_out):
                    def patched_forward(*args, **kwargs):
                        target_out = orig_forward(*args, **kwargs)
                        if not torch.is_tensor(target_out) or target_out.dim() < 2:
                            return target_out
                        return self._apply_plan(target_out, layer_plan, src_out)

                    return patched_forward

                module.forward = make_forward(original_forward, plan, layer_source_outputs)  # type: ignore[method-assign]

            return self.target_model(x)
        finally:
            for module, original_forward in reversed(patches):
                module.forward = original_forward  # type: ignore[method-assign]

    @staticmethod
    def _apply_plan(
        target: torch.Tensor,
        plan: CRIPLayerPlan,
        layer_source_outputs: Mapping[int, torch.Tensor],
    ) -> torch.Tensor:
        active_sids = [
            sid
            for sid in sorted(plan.source_indices)
            if sid in layer_source_outputs and sid in plan.source_channel_weights
        ]
        if not active_sids:
            return target

        source_weights = torch.tensor(
            [float(plan.source_weights.get(sid, 0.0)) for sid in active_sids],
            device=target.device,
            dtype=target.dtype,
        )
        if float(source_weights.sum().item()) <= 1e-12:
            source_weights = torch.ones_like(source_weights)
        source_weights = source_weights / source_weights.sum()

        mixed = torch.zeros_like(target)
        for source_pos, sid in enumerate(active_sids):
            source = layer_source_outputs[sid].to(device=target.device, dtype=target.dtype)
            mapped = _select_weighted_channels(
                source=source,
                indices=plan.source_indices[sid],
                weights=plan.source_channel_weights[sid],
                target_shape=target.shape,
            )
            if plan.align_mean_std:
                mapped = _match_mean_std(mapped, target)
            mixed = mixed + source_weights[source_pos] * mapped

        alpha = float(plan.alpha)
        if plan.injection_mode == "convex":
            return (1.0 - alpha) * target + alpha * mixed
        return target + alpha * mixed


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    loader: Iterable[Batch],
    device: Union[str, torch.device] = "cpu",
) -> float:
    """Evaluate a plain model or CRIPPersonalizer on labelled batches."""
    dev = torch.device(device)
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        xb, yb = get_xy_from_batch(batch)
        logits = model(xb.to(dev, non_blocking=True))
        pred = torch.argmax(logits, dim=1).cpu()
        yb = yb.detach().cpu().long()
        correct += int((pred == yb).sum().item())
        total += int(yb.numel())
    return correct / max(total, 1)


def resnet18_bn_layers_in_order() -> List[str]:
    """BN feature layers matching the ResNet-18 variant in model/resnet18.py."""
    return [
        "bn1",
        "layer1.0.bn1",
        "layer1.0.bn2",
        "layer1.1.bn1",
        "layer1.1.bn2",
        "layer2.0.bn1",
        "layer2.0.bn2",
        "layer2.1.bn1",
        "layer2.1.bn2",
        "layer3.0.bn1",
        "layer3.0.bn2",
        "layer3.1.bn1",
        "layer3.1.bn2",
        "layer4.0.bn1",
        "layer4.0.bn2",
        "layer4.1.bn1",
        "layer4.1.bn2",
    ]
