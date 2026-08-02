import os

# ---- Fix OpenMP duplicate runtime on Windows ----
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import argparse
from typing import Dict, Any, List

import torch
torch.set_num_threads(1)

import numpy as np

try:
    import pandas as pd
except Exception:
    pd = None

import matplotlib.pyplot as plt


def _safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def load_index(index_path: str) -> Dict[str, Any]:
    with open(index_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_feats(pt_path: str) -> torch.Tensor:
    payload = torch.load(pt_path, map_location="cpu")
    return payload["feats"]


def channel_gram_flat(feats: torch.Tensor, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    feats: [N,C,H,W]
    returns: K_flat [C, N*N], where K_c = X_c X_c^T after centering across samples.
    """
    if feats.dim() != 4:
        raise ValueError(f"Expect conv feats [N,C,H,W], got {tuple(feats.shape)}")

    N, C, H, W = feats.shape
    D = H * W

    # [C, N, D]
    x = feats.permute(1, 0, 2, 3).contiguous().view(C, N, D).to(device=device, dtype=dtype)
    x = x - x.mean(dim=1, keepdim=True)  # center over N

    # [C, N, N]
    K = torch.bmm(x, x.transpose(1, 2))
    return K.view(C, N * N)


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
    Returns S [C_t, C_s] on CPU float32.
    """
    Kt = channel_gram_flat(feats_t, device=device, dtype=dtype)  # [Ct, M]
    Ks = channel_gram_flat(feats_s, device=device, dtype=dtype)  # [Cs, M]

    Ct, _ = Kt.shape
    Cs, _ = Ks.shape

    nt = (Kt * Kt).sum(dim=1).clamp_min(1e-12).sqrt()  # [Ct]
    ns = (Ks * Ks).sum(dim=1).clamp_min(1e-12).sqrt()  # [Cs]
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

        hsic_row = torch.cat(blocks, dim=1)  # [br, Cs]
        denom = (nt_cpu[i0:i1].unsqueeze(1) * ns_cpu.unsqueeze(0)).clamp_min(1e-12)
        S[i0:i1] = (hsic_row / denom).float()

    del Kt, Ks
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return S


def topk_mean(S: torch.Tensor, k: int = 1) -> float:
    k = min(k, S.shape[1])
    vals, _ = torch.topk(S, k=k, dim=1)
    return float(vals.mean().item())


def mutual_match_rate(S: torch.Tensor) -> float:
    row_arg = torch.argmax(S, dim=1)
    col_arg = torch.argmax(S, dim=0)
    mutual = 0
    Ct = S.shape[0]
    for i in range(Ct):
        j = int(row_arg[i].item())
        if int(col_arg[j].item()) == i:
            mutual += 1
    return float(mutual / Ct)


def row_softmax_entropy(S: torch.Tensor, temperature: float = 1.0) -> float:
    x = (S / max(temperature, 1e-6)).float()
    x = x - x.max(dim=1, keepdim=True).values
    p = torch.softmax(x, dim=1)
    ent = -(p * (p.clamp_min(1e-12).log())).sum(dim=1)
    return float(ent.mean().item())


def gap1_topk_mean(S: torch.Tensor, k: int) -> float:
    """
    mean_i( top1(i) - mean(topk(i)) )
    k includes the top1 itself (so gap is >=0).
    """
    Cs = S.shape[1]
    k = min(k, Cs)
    vals, _ = torch.topk(S, k=k, dim=1)  # [Ct,k] sorted
    top1 = vals[:, 0]
    topk_mean_row = vals.mean(dim=1)
    gap = (top1 - topk_mean_row).clamp_min(0.0)
    return float(gap.mean().item())


def sample_permute_baseline_metrics(
    feats_t: torch.Tensor,
    feats_s: torch.Tensor,
    device: torch.device,
    block_rows: int,
    block_cols: int,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Baseline: permute sample order of feats_s (N dimension), breaking sample correspondence.
    """
    if feats_s.dim() != 4:
        raise ValueError("Baseline only implemented for conv feats [N,C,H,W].")

    N = feats_s.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=g)
    feats_s_perm = feats_s[perm]

    S_perm = cka_similarity_matrix(
        feats_t=feats_t,
        feats_s=feats_s_perm,
        device=device,
        block_rows=block_rows,
        block_cols=block_cols,
        dtype=torch.float32,
    )

    return {
        "top1_mean_perm": topk_mean(S_perm, 1),
        "top5_mean_perm": topk_mean(S_perm, 5),
        "entropy_perm": row_softmax_entropy(S_perm),
        "mmr_perm": mutual_match_rate(S_perm),
        "gap1_5_perm": gap1_topk_mean(S_perm, 5),
        "gap1_20_perm": gap1_topk_mean(S_perm, 20),
    }


def make_heatmap(mat: np.ndarray, title: str, out_path: str, xlabels: List[str], ylabels: List[str]):
    plt.figure(figsize=(7, 6))
    plt.imshow(mat, aspect="auto")
    plt.title(title)
    plt.xticks(range(len(xlabels)), xlabels, rotation=45, ha="right")
    plt.yticks(range(len(ylabels)), ylabels)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def make_scatter(x: np.ndarray, y: np.ndarray, title: str, xlabel: str, ylabel: str, out_path: str):
    plt.figure(figsize=(6, 6))
    plt.scatter(x, y, s=20)
    mn = float(min(x.min(), y.min()))
    mx = float(max(x.max(), y.max()))
    plt.plot([mn, mx], [mn, mx])
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def sanitize_name(layer: str) -> str:
    # 用于保存文件名，避免 "." 太多导致不便
    return layer.replace(".", "__").replace("/", "_")


def get_all_layers_from_index(index: Dict[str, Any]) -> List[str]:
    """
    自动从 index json 中找出所有 layer key：
    - 排除 meta keys（layers/num_clients/...）
    - 排除 fc
    - 只保留结构像 index[layer][target_x][model_y] 的层
    """
    meta_keys = {
        "layers", "layout", "num_clients", "num_classes",
        "target_client_ids", "model_client_ids",
        "max_samples_total", "batch_size", "spatial_size",
        "split", "correct_only_mode",
        "max_samples_total_correct",
    }
    layers = []
    for k, v in index.items():
        if k in meta_keys:
            continue
        if k == "fc":
            continue
        # 简单结构检查：应该是 dict 且包含 target_0 或 target_1 这样的键
        if isinstance(v, dict) and any(str(tk).startswith("target_") for tk in v.keys()):
            layers.append(k)
    layers.sort()
    return layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=str, default="./dumped_feature_maps_cross_resnet18_correct_onlyC_allconv/dump_index_cross_correctC_allconv.json")
    ap.add_argument("--out_dir", type=str, default="./structural_evidence_out_allconv")
    ap.add_argument("--layers", type=str, default="all",
                    help="comma-separated layer names OR 'all'/'auto' to analyze all conv layers in index")
    ap.add_argument("--num_clients", type=int, default=6)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--block_rows", type=int, default=64)
    ap.add_argument("--block_cols", type=int, default=64)
    ap.add_argument("--perm_seed", type=int, default=0)
    ap.add_argument("--max_layers", type=int, default=-1,
                    help="debug: if >0, only analyze first N layers (after sorting)")
    args = ap.parse_args()

    index = load_index(args.index)
    out_dir = args.out_dir
    _safe_mkdir(out_dir)
    _safe_mkdir(os.path.join(out_dir, "heatmaps"))
    _safe_mkdir(os.path.join(out_dir, "scatters"))

    device = torch.device(args.device)

    # -------- choose layers --------
    if args.layers.strip().lower() in {"all", "auto"}:
        layers = get_all_layers_from_index(index)
    else:
        layers = [x.strip() for x in args.layers.split(",") if x.strip()]

    layers = [l for l in layers if l != "fc"]

    if args.max_layers is not None and int(args.max_layers) > 0:
        layers = layers[: int(args.max_layers)]

    print(f"[Config] analyze_layers={len(layers)}")
    if len(layers) <= 30:
        for ln in layers:
            print(f"  - {ln}")

    num_clients = args.num_clients
    clients = list(range(num_clients))

    rows = []

    for layer in layers:
        if layer not in index:
            print(f"[Skip] layer '{layer}' not found in index.")
            continue

        print(f"\n[Layer] {layer}")

        top1_mat = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        ent_mat  = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        mmr_mat  = np.full((num_clients, num_clients), np.nan, dtype=np.float32)

        top1p_mat = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        entp_mat  = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        mmrp_mat  = np.full((num_clients, num_clients), np.nan, dtype=np.float32)

        dtop1_mat = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        dmmr_mat  = np.full((num_clients, num_clients), np.nan, dtype=np.float32)

        gap15_mat   = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        gap120_mat  = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        gap15p_mat  = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        gap120p_mat = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        dgap15_mat  = np.full((num_clients, num_clients), np.nan, dtype=np.float32)
        dgap120_mat = np.full((num_clients, num_clients), np.nan, dtype=np.float32)

        for t in clients:
            for s in clients:
                if s == t:
                    continue

                # index[layer][target_t][model_m]
                if f"target_{t}" not in index[layer]:
                    continue
                if f"model_{t}" not in index[layer][f"target_{t}"]:
                    continue
                if f"model_{s}" not in index[layer][f"target_{t}"]:
                    continue

                pt_t = index[layer][f"target_{t}"][f"model_{t}"]["path"].replace("\\", "/")
                pt_s = index[layer][f"target_{t}"][f"model_{s}"]["path"].replace("\\", "/")

                feats_t = load_feats(pt_t)
                feats_s = load_feats(pt_s)

                S = cka_similarity_matrix(
                    feats_t=feats_t,
                    feats_s=feats_s,
                    device=device,
                    block_rows=args.block_rows,
                    block_cols=args.block_cols,
                    dtype=torch.float32,
                )

                top1 = topk_mean(S, 1)
                top5 = topk_mean(S, 5)
                ent = row_softmax_entropy(S)
                mmr = mutual_match_rate(S)
                gap1_5 = gap1_topk_mean(S, 5)
                gap1_20 = gap1_topk_mean(S, 20)

                base = sample_permute_baseline_metrics(
                    feats_t=feats_t,
                    feats_s=feats_s,
                    device=device,
                    block_rows=args.block_rows,
                    block_cols=args.block_cols,
                    seed=args.perm_seed,
                )

                top1_mat[t, s] = top1
                ent_mat[t, s] = ent
                mmr_mat[t, s] = mmr

                top1p_mat[t, s] = base["top1_mean_perm"]
                entp_mat[t, s]  = base["entropy_perm"]
                mmrp_mat[t, s]  = base["mmr_perm"]

                dtop1_mat[t, s] = top1 - base["top1_mean_perm"]
                dmmr_mat[t, s]  = mmr - base["mmr_perm"]

                gap15_mat[t, s] = gap1_5
                gap120_mat[t, s] = gap1_20
                gap15p_mat[t, s] = base["gap1_5_perm"]
                gap120p_mat[t, s] = base["gap1_20_perm"]
                dgap15_mat[t, s] = gap1_5 - base["gap1_5_perm"]
                dgap120_mat[t, s] = gap1_20 - base["gap1_20_perm"]

                rows.append({
                    "layer": layer,
                    "target": t,
                    "source": s,

                    "top1_mean": top1,
                    "top5_mean": top5,
                    "row_entropy": ent,
                    "mmr": mmr,
                    "gap1_5": gap1_5,
                    "gap1_20": gap1_20,

                    "top1_mean_perm": base["top1_mean_perm"],
                    "top5_mean_perm": base["top5_mean_perm"],
                    "entropy_perm": base["entropy_perm"],
                    "mmr_perm": base["mmr_perm"],
                    "gap1_5_perm": base["gap1_5_perm"],
                    "gap1_20_perm": base["gap1_20_perm"],

                    "delta_top1": top1 - base["top1_mean_perm"],
                    "delta_mmr": mmr - base["mmr_perm"],
                    "delta_gap1_5": gap1_5 - base["gap1_5_perm"],
                    "delta_gap1_20": gap1_20 - base["gap1_20_perm"],
                })

        labels = [f"c{i}" for i in range(num_clients)]
        hm_dir = os.path.join(out_dir, "heatmaps")
        layer_tag = sanitize_name(layer)

        make_heatmap(top1_mat,  f"{layer} | Top1Mean (CKA)", os.path.join(hm_dir, f"{layer_tag}_top1.png"), labels, labels)
        make_heatmap(ent_mat,   f"{layer} | RowEntropy",     os.path.join(hm_dir, f"{layer_tag}_entropy.png"), labels, labels)
        make_heatmap(mmr_mat,   f"{layer} | MMR",            os.path.join(hm_dir, f"{layer_tag}_mmr.png"), labels, labels)

        make_heatmap(top1p_mat, f"{layer} | Top1Mean (permute samples)", os.path.join(hm_dir, f"{layer_tag}_top1_perm.png"), labels, labels)
        make_heatmap(entp_mat,  f"{layer} | Entropy (permute samples)",  os.path.join(hm_dir, f"{layer_tag}_entropy_perm.png"), labels, labels)
        make_heatmap(mmrp_mat,  f"{layer} | MMR (permute samples)",      os.path.join(hm_dir, f"{layer_tag}_mmr_perm.png"), labels, labels)

        make_heatmap(dtop1_mat, f"{layer} | ΔTop1 (real - perm)", os.path.join(hm_dir, f"{layer_tag}_dtop1.png"), labels, labels)
        make_heatmap(dmmr_mat,  f"{layer} | ΔMMR (real - perm)",  os.path.join(hm_dir, f"{layer_tag}_dmmr.png"), labels, labels)

        make_heatmap(gap15_mat,   f"{layer} | GAP1-5 (top1 - mean(top5))", os.path.join(hm_dir, f"{layer_tag}_gap1_5.png"), labels, labels)
        make_heatmap(gap120_mat,  f"{layer} | GAP1-20 (top1 - mean(top20))", os.path.join(hm_dir, f"{layer_tag}_gap1_20.png"), labels, labels)

        make_heatmap(gap15p_mat,  f"{layer} | GAP1-5 (permute samples)", os.path.join(hm_dir, f"{layer_tag}_gap1_5_perm.png"), labels, labels)
        make_heatmap(gap120p_mat, f"{layer} | GAP1-20 (permute samples)", os.path.join(hm_dir, f"{layer_tag}_gap1_20_perm.png"), labels, labels)

        make_heatmap(dgap15_mat,  f"{layer} | ΔGAP1-5 (real - perm)", os.path.join(hm_dir, f"{layer_tag}_dgap1_5.png"), labels, labels)
        make_heatmap(dgap120_mat, f"{layer} | ΔGAP1-20 (real - perm)", os.path.join(hm_dir, f"{layer_tag}_dgap1_20.png"), labels, labels)

    # CSV
    if pd is not None:
        df = pd.DataFrame(rows)
        csv_path = os.path.join(out_dir, "structural_metrics.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"\n[Saved] {csv_path}")
    else:
        print("\n[Warn] pandas not available; skip CSV output.")

    print(f"\n[Done] Outputs saved in: {out_dir}")
    print("  - heatmaps/*.png")
    print("  - scatters/*.png (not generated in all-layer mode by default)")
    if pd is not None:
        print("  - structural_metrics.csv")


if __name__ == "__main__":
    main()
