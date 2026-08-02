import argparse
import os
import subprocess
import sys
from typing import List


DEFAULT_SEEDS = [42, 123, 456]


def parse_csv_list(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_int_list(text: str) -> List[int]:
    return [int(item) for item in parse_csv_list(text)]


def run_command(cmd: List[str], dry_run: bool = False) -> None:
    print("\n[Run] " + " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def add_flag(cmd: List[str], flag: str, enabled: bool) -> None:
    if enabled:
        cmd.append(flag)


def crip_variant_suffix(args: argparse.Namespace) -> str:
    alpha_text = str(args.alpha).replace(".", "p")
    if args.match_mode == "topk":
        return f"cripk_top{args.topk}_alpha{alpha_text}"
    if args.match_mode == "ot":
        return f"cripot_top{args.topk}_alpha{alpha_text}"
    return f"crip_top1_alpha{alpha_text}"


def train_command(dataset: str, seed: int, args: argparse.Namespace) -> List[str]:
    ckpt_dir = os.path.join(args.output_root, "checkpoints", dataset, f"seed_{seed}")
    log_dir = os.path.join(args.output_root, "training_logs", dataset)
    base = [sys.executable]

    if dataset == "domainnet":
        cmd = base + [
            "train_clients_oneshots_DomainNet_resnet.py",
            "--seed", str(seed),
            "--root", args.domainnet_root,
            "--save_dir", ckpt_dir,
            "--results_dir", log_dir,
            "--device", args.device,
            "--batch_size", str(args.domainnet_batch_size),
            "--max_epochs", str(args.domainnet_max_epochs),
            "--patience", str(args.patience),
            "--num_workers", str(args.domainnet_num_workers),
            "--n_per_class", str(args.k_shot),
        ]
    elif dataset == "pacs":
        cmd = base + [
            "train_clients_oneshots_PACS_resnet.py",
            "--seed", str(seed),
            "--root", args.pacs_root,
            "--save_dir", ckpt_dir,
            "--results_dir", log_dir,
            "--device", args.device,
            "--batch_size", str(args.pacs_batch_size),
            "--max_epochs", str(args.pacs_max_epochs),
            "--patience", str(args.patience),
            "--num_workers", str(args.pacs_num_workers),
            "--k_shot", str(args.k_shot),
        ]
    elif dataset == "officehome":
        cmd = base + [
            "train_clients_oneshot_resnet18_officehome_hf_es.py",
            "--seed", str(seed),
            "--save_dir", ckpt_dir,
            "--results_dir", log_dir,
            "--device", args.device,
            "--batch_size", str(args.officehome_batch_size),
            "--max_epochs", str(args.officehome_max_epochs),
            "--patience", str(args.patience),
            "--num_workers", str(args.officehome_num_workers),
            "--k_shot", str(args.k_shot),
        ]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    add_flag(cmd, "--deterministic", args.deterministic)
    return cmd


def eval_command(dataset: str, seed: int, args: argparse.Namespace) -> List[str]:
    ckpt_dir = os.path.join(args.output_root, "checkpoints", dataset, f"seed_{seed}")
    out_dir = os.path.join(args.output_root, "eval", dataset)
    base = [sys.executable]
    variant_suffix = crip_variant_suffix(args)

    common = [
        "--seed", str(seed),
        "--ckpt_dir", ckpt_dir,
        "--inject_layers", args.inject_layers,
        "--alpha", str(args.alpha),
        "--align_mean_std",
        "--calib_batches", str(args.calib_batches),
        "--block_rows", str(args.block_rows),
        "--block_cols", str(args.block_cols),
        "--match_mode", args.match_mode,
        "--topk", str(args.topk),
        "--device", args.device,
        "--out_dir", out_dir,
    ]

    if dataset == "domainnet":
        return base + [
            "exp_fuse_soft_topk_residual_inject.py",
            "--num_clients", "6",
            "--num_classes", "10",
            "--domainnet_root", args.domainnet_root,
            "--split", args.domainnet_split,
            "--batch_size", str(args.domainnet_eval_batch_size),
            "--client_domain_map", "0:clipart,1:infograph,2:painting,3:quickdraw,4:real,5:sketch",
            "--out_name", f"domainnet_seed{seed}_{variant_suffix}",
        ] + common
    if dataset == "pacs":
        return base + [
            "exp_fuse_RIonPACS.py",
            "--num_clients", "4",
            "--num_classes", "7",
            "--pacs_root", args.pacs_root,
            "--split", args.pacs_split,
            "--batch_size", str(args.pacs_eval_batch_size),
            "--client_domain_map", "0:art_painting,1:cartoon,2:photo,3:sketch",
            "--out_name", f"pacs_seed{seed}_{variant_suffix}",
        ] + common
    if dataset == "officehome":
        return base + [
            "exp_fuse_basic_residual_inject_topk_officehome_hf.py",
            "--num_clients", "4",
            "--num_classes", "65",
            "--split", args.officehome_split,
            "--batch_size", str(args.officehome_eval_batch_size),
            "--client_domain_map", "0:Art,1:Clipart,2:Product,3:Real World",
            "--out_name", f"officehome_seed{seed}_{variant_suffix}_{args.officehome_split}",
        ] + common
    raise ValueError(f"Unknown dataset: {dataset}")


def fedpft_command(dataset: str, seed: int, args: argparse.Namespace) -> List[str]:
    ckpt_dir = os.path.join(args.output_root, "checkpoints", dataset, f"seed_{seed}")
    out_dir = os.path.join(args.output_root, "eval", dataset)
    base = [
        sys.executable,
        "baseline_fedpft.py",
        "--dataset", dataset,
        "--seed", str(seed),
        "--ckpt_dir", ckpt_dir,
        "--device", args.device,
        "--k_shot", str(args.k_shot),
        "--batch_size", str(args.fedpft_batch_size),
        "--num_workers", str(args.fedpft_num_workers),
        "--server_epochs", str(args.fedpft_server_epochs),
        "--server_lr", str(args.fedpft_server_lr),
        "--server_batch_size", str(args.fedpft_server_batch_size),
        "--n_mixtures", str(args.fedpft_n_mixtures),
        "--cov_type", args.fedpft_cov_type,
        "--out_dir", out_dir,
    ]
    if dataset == "domainnet":
        return base + [
            "--num_classes", "10",
            "--domainnet_root", args.domainnet_root,
            "--split", args.domainnet_split,
            "--client_domain_map", "0:clipart,1:infograph,2:painting,3:quickdraw,4:real,5:sketch",
            "--out_name", f"domainnet_seed{seed}_fedpft",
        ]
    if dataset == "pacs":
        return base + [
            "--num_classes", "7",
            "--pacs_root", args.pacs_root,
            "--split", args.pacs_split,
            "--client_domain_map", "0:art_painting,1:cartoon,2:photo,3:sketch",
            "--out_name", f"pacs_seed{seed}_fedpft",
        ]
    if dataset == "officehome":
        return base + [
            "--num_classes", "65",
            "--split", args.officehome_split,
            "--client_domain_map", "0:Art,1:Clipart,2:Product,3:Real World",
            "--out_name", f"officehome_seed{seed}_fedpft_{args.officehome_split}",
        ]
    raise ValueError(f"Unknown dataset: {dataset}")


def vqcfl_command(dataset: str, seed: int, args: argparse.Namespace) -> List[str]:
    ckpt_dir = os.path.join(args.output_root, "checkpoints", dataset, f"seed_{seed}")
    out_dir = os.path.join(args.output_root, "eval", dataset)
    base = [
        sys.executable,
        "baseline_vqcfl.py",
        "--dataset", dataset,
        "--seed", str(seed),
        "--ckpt_dir", ckpt_dir,
        "--device", args.device,
        "--k_shot", str(args.k_shot),
        "--batch_size", str(args.vqcfl_batch_size),
        "--num_workers", str(args.vqcfl_num_workers),
        "--rounds", str(args.vqcfl_rounds),
        "--local_epochs", str(args.vqcfl_local_epochs),
        "--local_lr", str(args.vqcfl_local_lr),
        "--lr_decay", str(args.vqcfl_lr_decay),
        "--weight_decay", str(args.vqcfl_weight_decay),
        "--num_clusters", str(args.vqcfl_num_clusters),
        "--num_codewords", str(args.vqcfl_num_codewords),
        "--feature_fusion", args.vqcfl_feature_fusion,
        "--cluster_interval", str(args.vqcfl_cluster_interval),
        "--vq_beta", str(args.vqcfl_vq_beta),
        "--vq_loss_weight", str(args.vqcfl_vq_loss_weight),
        "--vq_loss_decay", str(args.vqcfl_vq_loss_decay),
        "--quant_loss_gamma", str(args.vqcfl_quant_loss_gamma),
        "--dictionary_loss_zeta", str(args.vqcfl_dictionary_loss_zeta),
        "--anchor_loss_weight", str(args.vqcfl_anchor_loss_weight),
        "--anchor_loss_decay", str(args.vqcfl_anchor_loss_decay),
        "--anchor_delta", str(args.vqcfl_anchor_delta),
        "--anchor_momentum", str(args.vqcfl_anchor_momentum),
        "--anchor_align_alpha", str(args.vqcfl_anchor_align_alpha),
        "--eval_interval", str(args.vqcfl_eval_interval),
        "--out_dir", out_dir,
    ]
    add_flag(base, "--train_head_only", args.vqcfl_train_head_only)
    add_flag(base, "--init_from_ckpt", args.vqcfl_init_from_ckpt)
    add_flag(base, "--normalize_classifier_weights", args.vqcfl_normalize_classifier_weights)
    if dataset == "domainnet":
        return base + [
            "--num_classes", "10",
            "--domainnet_root", args.domainnet_root,
            "--split", args.domainnet_split,
            "--client_domain_map", "0:clipart,1:infograph,2:painting,3:quickdraw,4:real,5:sketch",
            "--out_name", f"domainnet_seed{seed}_vqcfl_r{args.vqcfl_rounds}",
        ]
    if dataset == "pacs":
        return base + [
            "--num_classes", "7",
            "--pacs_root", args.pacs_root,
            "--split", args.pacs_split,
            "--client_domain_map", "0:art_painting,1:cartoon,2:photo,3:sketch",
            "--out_name", f"pacs_seed{seed}_vqcfl_r{args.vqcfl_rounds}",
        ]
    if dataset == "officehome":
        return base + [
            "--num_classes", "65",
            "--split", args.officehome_split,
            "--client_domain_map", "0:Art,1:Clipart,2:Product,3:Real World",
            "--out_name", f"officehome_seed{seed}_vqcfl_r{args.vqcfl_rounds}_{args.officehome_split}",
        ]
    raise ValueError(f"Unknown dataset: {dataset}")


def fdrl_command(dataset: str, seed: int, args: argparse.Namespace) -> List[str]:
    ckpt_dir = os.path.join(args.output_root, "checkpoints", dataset, f"seed_{seed}")
    out_dir = os.path.join(args.output_root, "eval", dataset)
    base = [
        sys.executable,
        "baseline_fdrl.py",
        "--dataset", dataset,
        "--seed", str(seed),
        "--ckpt_dir", ckpt_dir,
        "--device", args.device,
        "--k_shot", str(args.k_shot),
        "--batch_size", str(args.fdrl_batch_size),
        "--num_workers", str(args.fdrl_num_workers),
        "--rounds", str(args.fdrl_rounds),
        "--local_epochs", str(args.fdrl_local_epochs),
        "--local_lr", str(args.fdrl_local_lr),
        "--lr_decay", str(args.fdrl_lr_decay),
        "--weight_decay", str(args.fdrl_weight_decay),
        "--alpha_model", str(args.fdrl_alpha_model),
        "--beta_rep", str(args.fdrl_beta_rep),
        "--model_sigma", str(args.fdrl_model_sigma),
        "--participation_rate", str(args.fdrl_participation_rate),
        "--aggregation_weighting", args.fdrl_aggregation_weighting,
        "--eval_interval", str(args.fdrl_eval_interval),
        "--out_dir", out_dir,
    ]
    add_flag(base, "--train_classifier_only", args.fdrl_train_classifier_only)
    add_flag(base, "--pretrained", args.fdrl_pretrained)
    add_flag(base, "--init_from_ckpt", args.fdrl_init_from_ckpt)
    if dataset == "domainnet":
        return base + [
            "--num_classes", "10",
            "--domainnet_root", args.domainnet_root,
            "--split", args.domainnet_split,
            "--client_domain_map", "0:clipart,1:infograph,2:painting,3:quickdraw,4:real,5:sketch",
            "--out_name", f"domainnet_seed{seed}_fdrl_r{args.fdrl_rounds}",
        ]
    if dataset == "pacs":
        return base + [
            "--num_classes", "7",
            "--pacs_root", args.pacs_root,
            "--split", args.pacs_split,
            "--client_domain_map", "0:art_painting,1:cartoon,2:photo,3:sketch",
            "--out_name", f"pacs_seed{seed}_fdrl_r{args.fdrl_rounds}",
        ]
    if dataset == "officehome":
        return base + [
            "--num_classes", "65",
            "--split", args.officehome_split,
            "--client_domain_map", "0:Art,1:Clipart,2:Product,3:Real World",
            "--out_name", f"officehome_seed{seed}_fdrl_r{args.fdrl_rounds}_{args.officehome_split}",
        ]
    raise ValueError(f"Unknown dataset: {dataset}")


def fol_command(dataset: str, seed: int, args: argparse.Namespace) -> List[str]:
    ckpt_dir = os.path.join(args.output_root, "checkpoints", dataset, f"seed_{seed}")
    out_dir = os.path.join(args.output_root, "eval", dataset)
    base = [
        sys.executable,
        "baseline_fol.py",
        "--dataset", dataset,
        "--seed", str(seed),
        "--ckpt_dir", ckpt_dir,
        "--device", args.device,
        "--k_shot", str(args.k_shot),
        "--batch_size", str(args.fol_batch_size),
        "--num_workers", str(args.fol_num_workers),
        "--candidate_limit", str(args.fol_candidate_limit),
        "--top_k", str(args.fol_top_k),
        "--val_fraction", str(args.fol_val_fraction),
        "--ft_epochs", str(args.fol_ft_epochs),
        "--ft_patience", str(args.fol_ft_patience),
        "--ft_lr", str(args.fol_ft_lr),
        "--weight_decay", str(args.fol_weight_decay),
        "--prune_epochs", str(args.fol_prune_epochs),
        "--prune_lr", str(args.fol_prune_lr),
        "--prune_step_size", str(args.fol_prune_step_size),
        "--prune_scheduler_gamma", str(args.fol_prune_scheduler_gamma),
        "--prune_lambda_reg", str(args.fol_prune_lambda_reg),
        "--prune_gamma_shared", str(args.fol_prune_gamma_shared),
        "--prune_gamma_unshared", str(args.fol_prune_gamma_unshared),
        "--prune_max_grad_norm", str(args.fol_prune_max_grad_norm),
        "--gate_threshold", str(args.fol_gate_threshold),
        "--post_ft_epochs", str(args.fol_post_ft_epochs),
        "--post_ft_patience", str(args.fol_post_ft_patience),
        "--ensemble_epochs", str(args.fol_ensemble_epochs),
        "--ensemble_patience", str(args.fol_ensemble_patience),
        "--ensemble_lr", str(args.fol_ensemble_lr),
        "--distill_epochs", str(args.fol_distill_epochs),
        "--distill_patience", str(args.fol_distill_patience),
        "--distill_lr", str(args.fol_distill_lr),
        "--temperature", str(args.fol_temperature),
        "--distill_lambda_reg", str(args.fol_distill_lambda_reg),
        "--out_dir", out_dir,
    ]
    add_flag(base, "--no-apply_gates", not args.fol_apply_gates)
    add_flag(base, "--no-ensemble_softmax_weights", not args.fol_ensemble_softmax_weights)
    if dataset == "domainnet":
        return base + [
            "--num_classes", "10",
            "--domainnet_root", args.domainnet_root,
            "--split", args.domainnet_split,
            "--client_domain_map", "0:clipart,1:infograph,2:painting,3:quickdraw,4:real,5:sketch",
            "--out_name", f"domainnet_seed{seed}_fol",
        ]
    if dataset == "pacs":
        return base + [
            "--num_classes", "7",
            "--pacs_root", args.pacs_root,
            "--split", args.pacs_split,
            "--client_domain_map", "0:art_painting,1:cartoon,2:photo,3:sketch",
            "--out_name", f"pacs_seed{seed}_fol",
        ]
    if dataset == "officehome":
        return base + [
            "--num_classes", "65",
            "--split", args.officehome_split,
            "--client_domain_map", "0:Art,1:Clipart,2:Product,3:Real World",
            "--out_name", f"officehome_seed{seed}_fol_{args.officehome_split}",
        ]
    raise ValueError(f"Unknown dataset: {dataset}")


def aggregate_command(args: argparse.Namespace) -> List[str]:
    patterns = [os.path.join(args.output_root, "eval", dataset, "*.csv") for dataset in parse_csv_list(args.datasets)]
    return [
        sys.executable,
        "aggregate_multiseed_results.py",
        "--inputs",
        *patterns,
        "--out_dir",
        os.path.join(args.output_root, "statistics"),
        "--seeds",
        args.seeds,
    ]


def should_train_clients(args: argparse.Namespace, only_baselines: set) -> bool:
    if args.skip_train:
        return False
    from_scratch_baselines = set()
    if not args.vqcfl_init_from_ckpt:
        from_scratch_baselines.add("vqcfl")
    if not args.fdrl_init_from_ckpt:
        from_scratch_baselines.add("fdrl")
    if only_baselines and only_baselines.issubset(from_scratch_baselines):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=str, default="domainnet,pacs,officehome")
    ap.add_argument("--seeds", type=str, default=",".join(str(x) for x in DEFAULT_SEEDS))
    ap.add_argument("--output_root", type=str, default="./multiseed_results")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument("--skip_aggregate", action="store_true")
    ap.add_argument("--baselines", type=str, default="", help="optional comma-separated baselines, currently: fedpft,vqcfl,fdrl,fol")
    ap.add_argument("--only_baselines", type=str, default="", help="run only these baselines, currently: fedpft,vqcfl,fdrl,fol")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--deterministic", action="store_true")

    ap.add_argument("--domainnet_root", type=str, default="D:/code/DomainNet")
    ap.add_argument("--pacs_root", type=str, default="D:/code/PACS/Train val splits and h5py files pre-read")
    ap.add_argument("--domainnet_split", type=str, default="test")
    ap.add_argument("--pacs_split", type=str, default="test")
    ap.add_argument("--officehome_split", type=str, default="val")

    ap.add_argument("--k_shot", type=int, default=16)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--domainnet_max_epochs", type=int, default=500)
    ap.add_argument("--pacs_max_epochs", type=int, default=500)
    ap.add_argument("--officehome_max_epochs", type=int, default=300)
    ap.add_argument("--domainnet_batch_size", type=int, default=128)
    ap.add_argument("--pacs_batch_size", type=int, default=128)
    ap.add_argument("--officehome_batch_size", type=int, default=64)
    ap.add_argument("--domainnet_num_workers", type=int, default=4)
    ap.add_argument("--pacs_num_workers", type=int, default=0)
    ap.add_argument("--officehome_num_workers", type=int, default=0)

    ap.add_argument("--domainnet_eval_batch_size", type=int, default=128)
    ap.add_argument("--pacs_eval_batch_size", type=int, default=128)
    ap.add_argument("--officehome_eval_batch_size", type=int, default=128)
    ap.add_argument("--inject_layers", type=str, default="layer4.1.conv2")
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--calib_batches", type=int, default=4)
    ap.add_argument("--block_rows", type=int, default=64)
    ap.add_argument("--block_cols", type=int, default=64)
    ap.add_argument("--match_mode", type=str, default="top1", choices=["top1", "topk", "ot"])
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--fedpft_batch_size", type=int, default=128)
    ap.add_argument("--fedpft_num_workers", type=int, default=0)
    ap.add_argument("--fedpft_server_epochs", type=int, default=50)
    ap.add_argument("--fedpft_server_lr", type=float, default=1e-4)
    ap.add_argument("--fedpft_server_batch_size", type=int, default=32)
    ap.add_argument("--fedpft_n_mixtures", type=int, default=1)
    ap.add_argument("--fedpft_cov_type", type=str, default="spherical", choices=["spherical", "diag", "full"])
    ap.add_argument("--vqcfl_batch_size", type=int, default=64)
    ap.add_argument("--vqcfl_num_workers", type=int, default=0)
    ap.add_argument("--vqcfl_rounds", type=int, default=10)
    ap.add_argument("--vqcfl_local_epochs", type=int, default=1)
    ap.add_argument("--vqcfl_local_lr", type=float, default=1e-3)
    ap.add_argument("--vqcfl_lr_decay", type=float, default=0.99)
    ap.add_argument("--vqcfl_weight_decay", type=float, default=1e-4)
    ap.add_argument("--vqcfl_num_clusters", type=int, default=2)
    ap.add_argument("--vqcfl_num_codewords", type=int, default=16)
    ap.add_argument("--vqcfl_feature_fusion", type=str, default="mean", choices=["mean", "sum", "quantized"])
    ap.add_argument("--vqcfl_cluster_interval", type=int, default=5)
    ap.add_argument("--vqcfl_vq_beta", type=float, default=0.25)
    ap.add_argument("--vqcfl_vq_loss_weight", type=float, default=1.0)
    ap.add_argument("--vqcfl_vq_loss_decay", type=float, default=0.99)
    ap.add_argument("--vqcfl_quant_loss_gamma", type=float, default=1.0)
    ap.add_argument("--vqcfl_dictionary_loss_zeta", type=float, default=1.0)
    ap.add_argument("--vqcfl_anchor_loss_weight", type=float, default=0.1)
    ap.add_argument("--vqcfl_anchor_loss_decay", type=float, default=0.99)
    ap.add_argument("--vqcfl_anchor_delta", type=float, default=0.1)
    ap.add_argument("--vqcfl_anchor_momentum", type=float, default=0.0)
    ap.add_argument("--vqcfl_anchor_align_alpha", type=float, default=1.0)
    ap.add_argument("--vqcfl_normalize_classifier_weights", action="store_true")
    ap.add_argument("--vqcfl_eval_interval", type=int, default=0, help="evaluate VQCFL every N rounds; 0 disables per-round eval")
    ap.add_argument("--vqcfl_train_head_only", action="store_true")
    ap.add_argument("--vqcfl_init_from_ckpt", action="store_true", help="warm-start VQCFL from seed-specific client checkpoints; off by default")
    ap.add_argument("--fdrl_batch_size", type=int, default=64)
    ap.add_argument("--fdrl_num_workers", type=int, default=0)
    ap.add_argument("--fdrl_rounds", type=int, default=200)
    ap.add_argument("--fdrl_local_epochs", type=int, default=5)
    ap.add_argument("--fdrl_local_lr", type=float, default=0.1)
    ap.add_argument("--fdrl_lr_decay", type=float, default=0.99)
    ap.add_argument("--fdrl_weight_decay", type=float, default=1e-4)
    ap.add_argument("--fdrl_alpha_model", type=float, default=1.0)
    ap.add_argument("--fdrl_beta_rep", type=float, default=1.0)
    ap.add_argument("--fdrl_model_sigma", type=float, default=1.0)
    ap.add_argument("--fdrl_participation_rate", type=float, default=1.0)
    ap.add_argument("--fdrl_aggregation_weighting", type=str, default="uniform", choices=["uniform", "samples"])
    ap.add_argument("--fdrl_eval_interval", type=int, default=0, help="evaluate FDRL every N rounds; 0 disables per-round eval")
    ap.add_argument("--fdrl_train_classifier_only", action="store_true")
    ap.add_argument("--fdrl_pretrained", action="store_true", help="use ImageNet-pretrained shared/private encoders; off by default to match the paper's from-scratch CNN setting")
    ap.add_argument("--fdrl_init_from_ckpt", action="store_true", help="warm-start FDRL from seed-specific client checkpoints; off by default")
    ap.add_argument("--fol_batch_size", type=int, default=128)
    ap.add_argument("--fol_num_workers", type=int, default=0)
    ap.add_argument("--fol_candidate_limit", type=int, default=0, help="0 uses all source clients")
    ap.add_argument("--fol_top_k", type=int, default=10)
    ap.add_argument("--fol_val_fraction", type=float, default=0.2)
    ap.add_argument("--fol_ft_epochs", type=int, default=200)
    ap.add_argument("--fol_ft_patience", type=int, default=50)
    ap.add_argument("--fol_ft_lr", type=float, default=0.01)
    ap.add_argument("--fol_weight_decay", type=float, default=0.001)
    ap.add_argument("--fol_prune_epochs", type=int, default=50)
    ap.add_argument("--fol_prune_lr", type=float, default=0.01)
    ap.add_argument("--fol_prune_step_size", type=int, default=20)
    ap.add_argument("--fol_prune_scheduler_gamma", type=float, default=0.1)
    ap.add_argument("--fol_prune_lambda_reg", type=float, default=0.1)
    ap.add_argument("--fol_prune_gamma_shared", type=float, default=0.05)
    ap.add_argument("--fol_prune_gamma_unshared", type=float, default=0.02)
    ap.add_argument("--fol_prune_max_grad_norm", type=float, default=1.0)
    ap.add_argument("--fol_apply_gates", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fol_gate_threshold", type=float, default=0.0)
    ap.add_argument("--fol_post_ft_epochs", type=int, default=200)
    ap.add_argument("--fol_post_ft_patience", type=int, default=50)
    ap.add_argument("--fol_ensemble_epochs", type=int, default=200)
    ap.add_argument("--fol_ensemble_patience", type=int, default=20)
    ap.add_argument("--fol_ensemble_lr", type=float, default=0.01)
    ap.add_argument("--fol_ensemble_softmax_weights", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fol_distill_epochs", type=int, default=200)
    ap.add_argument("--fol_distill_patience", type=int, default=20)
    ap.add_argument("--fol_distill_lr", type=float, default=0.01)
    ap.add_argument("--fol_temperature", type=float, default=2.0)
    ap.add_argument("--fol_distill_lambda_reg", type=float, default=0.01)
    args = ap.parse_args()

    datasets = parse_csv_list(args.datasets)
    seeds = parse_int_list(args.seeds)
    baselines = {item.lower() for item in parse_csv_list(args.baselines)}
    only_baselines = {item.lower() for item in parse_csv_list(args.only_baselines)}
    os.makedirs(args.output_root, exist_ok=True)

    for dataset in datasets:
        for seed in seeds:
            if should_train_clients(args, only_baselines):
                run_command(train_command(dataset, seed, args), dry_run=args.dry_run)
            if only_baselines:
                if "fedpft" in only_baselines:
                    run_command(fedpft_command(dataset, seed, args), dry_run=args.dry_run)
                if "vqcfl" in only_baselines:
                    run_command(vqcfl_command(dataset, seed, args), dry_run=args.dry_run)
                if "fdrl" in only_baselines:
                    run_command(fdrl_command(dataset, seed, args), dry_run=args.dry_run)
                if "fol" in only_baselines:
                    run_command(fol_command(dataset, seed, args), dry_run=args.dry_run)
            elif not args.skip_eval:
                run_command(eval_command(dataset, seed, args), dry_run=args.dry_run)
                if "fedpft" in baselines:
                    run_command(fedpft_command(dataset, seed, args), dry_run=args.dry_run)
                if "vqcfl" in baselines:
                    run_command(vqcfl_command(dataset, seed, args), dry_run=args.dry_run)
                if "fdrl" in baselines:
                    run_command(fdrl_command(dataset, seed, args), dry_run=args.dry_run)
                if "fol" in baselines:
                    run_command(fol_command(dataset, seed, args), dry_run=args.dry_run)

    if not args.skip_aggregate:
        run_command(aggregate_command(args), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
