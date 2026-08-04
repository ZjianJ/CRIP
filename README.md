# CRIP: Channel-level Representation Injection for Personalized One-Shot Federated Learning

CRIP is an inference-time personalization framework for one-shot federated learning.
It injects aligned source-client representations into the target model without
modifying model parameters, preserving privacy while improving accuracy under
domain heterogeneity.

---

## 1. Project Architecture

```
CRIPcode/
├── methods/                                  # Core fusion algorithms
│   ├── CRIP.py                               # CRIP: CKA-based channel alignment + residual injection
│   ├── base.py                               # Abstract base class for fusion methods
│   ├── CKAFuse.py                            # CKA-based parameter fusion baseline
│   └── FedAvg.py                             # Classical FedAvg baseline
├── model/
│   ├── resnet18.py                           # ResNet-18 backbone (ImageNet pretrained)
│   ├── ONElayerCNN.py                        # Single-layer CNN (demo / debug)
│   └── TWOlayerCNN.py                        # Two-layer CNN (demo / debug)
├── data/
│   ├── DomainNet_Dataset.py                  # DomainNet dataset loader
│   ├── OfficeHome_HF_Dataset.py              # OfficeHome dataset loader
│   ├── PACS_HDF5_Dataset.py                  # PACS dataset loader (HDF5)
│   └── DomainNet_Dataset_Train_Test/         # Train/test splits for DomainNet (txt)
├── utils/
│   ├── trainer.py                            # Client local training loop (SGD)
│   ├── reproducibility.py                    # Random seed / deterministic utilities
│   └── tester.py                             # Evaluation helpers
│
├── train_clients_oneshots_DomainNet_resnet.py   # Train local clients on DomainNet
├── train_clients_oneshots_PACS_resnet.py        # Train local clients on PACS
├── train_clients_oneshot_resnet18_officehome_hf_es.py  # Train local clients on OfficeHome
│
├── exp_fuse_soft_topk_residual_inject.py       # Main CRIP experiment (DomainNet)
├── exp_fuse_RIonPACS.py                        # CRIP experiment (PACS)
├── exp_fuse_basic_residual_inject_topk_officehome_hf.py  # CRIP experiment (OfficeHome)
│
├── run_multiseed_experiments.py                # Multi-seed experiment orchestrator
├── aggregate_multiseed_results.py              # Aggregate results across seeds
│
├── baseline_fedpft.py                          # FedPFT baseline
├── baseline_fdrl.py                            # FDRL baseline (multi-round FL)
├── baseline_fol.py                             # FOL baseline (one-shot PFL)
├── baseline_vqcfl.py                           # VQCFL baseline (multi-round FL)
├── fedbip_official_adapter.py                  # FedBiP baseline adapter
│
├── run_mia_experiments.py                      # Membership inference attack (MIA)
├── benchmark_inference.py                      # Inference overhead benchmark
│
├── validate_cka_semantic_assumption.py         # CKA-semantic alignment validation
├── validate_cka_class_selectivity_profile.py   # Class selectivity profile validation
├── analyze_cka_region_contrasts.py             # CKA high-vs-low region contrast analysis
├── compute_structural_evidence_all_layers.py   # Structural evidence computation (all layers)
├── dump_feature_maps.py                        # Feature map extraction for CKA analysis
│
├── plot_cka_profile_similarity.py              # CKA vs. profile similarity plots
├── plot_cka_profile_by_source_domain.py        # CKA profile by source domain
├── plot_cka_profile_by_target_domain.py        # CKA profile by target domain
├── plot_class_selectivity_profile_schematic.py # Schematic of class selectivity profiles
├── plot_full_matrix_cka_profile_by_target_domain.py  # Full-matrix CKA profiles
├── plot_full_matrix_cka_profile_domainnet_mosaic.py  # DomainNet mosaic CKA figure
│
├── demo_crip_minimal.py                        # Minimal CRIP smoke test (no dataset needed)
├── eval_clients_local_and_global.py            # Local vs. global model evaluation
│
├── mia_results_corrected/                      # MIA experiment outputs (CSV + LaTeX)
├── inference_overhead_results/                 # Benchmark outputs (CSV + LaTeX)
├── class_selectivity_profile_validation*/      # CKA validation outputs (SVG, LaTeX, CSV)
├── multiseed_results/                          # Model checkpoints and training logs
│
├── run_reproduce_crip_main.ps1                 # Full reproduction PowerShell script
└── README_CRIP_REPRODUCTION.md                 # Detailed reproduction guide
```

---

## 2. Experiments

### 2.1 Client Local Training

Train individual ResNet-18 models on each domain partition.

**Purpose:** Produce the local feature extractors that CRIP fuses at inference time.
All clients start from an ImageNet-pretrained checkpoint and train with SGD
(lr=0.001, momentum=0.9, weight_decay=5e-4, batch_size=128) with early stopping.

```bash
# DomainNet (6 domains)
python train_clients_oneshots_DomainNet_resnet.py --num_clients 6

# PACS (4 domains)
python train_clients_oneshots_PACS_resnet.py --num_clients 4

# OfficeHome (4 domains)
python train_clients_oneshot_resnet18_officehome_hf_es.py --num_clients 4
```

### 2.2 CRIP Inference-Time Fusion

Calibrate CKA-based channel alignments and inject source representations
into the target model during inference.

**Purpose:** Evaluate the accuracy of CRIP-personalized inference on each
target domain using the remaining domains as sources.

```bash
# DomainNet (multi-target, top-1 matching)
python exp_fuse_soft_topk_residual_inject.py \
  --num_classes 10 --split test \
  --inject_layers layer4.1.conv2 --alpha 0.8 \
  --match_mode top1 --calib_batches 4

# PACS
python exp_fuse_RIonPACS.py \
  --inject_layers layer4.1.conv2 --alpha 0.8 \
  --match_mode top1

# OfficeHome
python exp_fuse_basic_residual_inject_topk_officehome_hf.py \
  --inject_layers layer4.1.conv2 --alpha 0.8 \
  --match_mode top1
```

### 2.3 Baselines

Run comparison methods under the same experimental protocol.

| Baseline | Type | Command |
|----------|------|---------|
| FedPFT | One-shot PFL | `python baseline_fedpft.py --datasets pacs,officehome` |
| FDRL | Multi-round FL | `python baseline_fdrl.py --rounds 50` |
| FOL | One-shot PFL | `python baseline_fol.py` |
| VQCFL | Multi-round FL | `python baseline_vqcfl.py` |
| FedAvg | Parameter average | Used via `methods/FedAvg.py` in fusion experiments |
| FedBiP | One-shot FL | `python fedbip_official_adapter.py` |

### 2.4 Multi-Seed Statistical Validation

Run all experiments across 3 random seeds and report mean ± std with
statistical significance tests.

```bash
python run_multiseed_experiments.py --datasets "domainnet,pacs,officehome" --seeds "42,123,456"
python aggregate_multiseed_results.py
```

### 2.5 Membership Inference Attack (MIA)

Shadow-model MIA at the representation level. A shadow ResNet-18 is
trained on proxy data; its GAP features train an attack MLP that is
then transferred to the target model. Also supports a direct-attack
baseline (`--no_shadow`) that uses the target model's own features.

```bash
# Shadow-model attack (standard)
python run_mia_experiments.py \
  --datasets "domainnet,pacs,officehome" --seeds "42,123,456" \
  --shadow_epochs 40 --out_dir "./mia_results"

# Direct attack (upper bound, no shadow model)
python run_mia_experiments.py \
  --datasets "domainnet,pacs,officehome" --seeds "42,123,456" \
  --shadow_epochs 40 --out_dir "./mia_results_direct" --no_shadow
```

### 2.6 Inference Overhead Benchmark

Quantify latency, FLOPs, peak GPU memory, and per-component breakdown
for CRIP inference at varying numbers of source clients ($K = 1$–$5$).

```bash
python benchmark_inference.py \
  --datasets "domainnet,pacs,officehome" --seeds "42,123,456" \
  --device "cuda" --out_dir "./inference_overhead_results"
```

### 2.7 CKA-Semantic Alignment Validation

Verify the core CRIP assumption that CKA similarity between channel pairs
predicts profile (semantic) similarity.

```bash
python validate_cka_semantic_assumption.py \
  --datasets "domainnet,pacs,officehome" --layer layer4.1.conv2
```

### 2.8 CKA Region Contrast Analysis

Compare high-CKA vs. low-CKA channel-pair regions at multiple selection
ratios (10%, 20%, 30%, 40%, 50%).

```bash
python analyze_cka_region_contrasts.py \
  --contrasts "bottom10_top10:0.10:0.10,bottom20_top20:0.20:0.20,bottom30_top30:0.30:0.30,bottom40_top40:0.40:0.40,bottom50_top50:0.50:0.50"
```

---

## 3. Results

### 3.1 Membership Inference Attack

All metrics are near the random-guessing baseline, indicating no detectable
membership leakage at the representation level.

| Dataset | Attack Acc. ↓ | AUC ↓ | TPR@1%FPR ↓ | Memb. Adv. ↓ |
|---------|:------------:|:-----:|:-----------:|:------------:|
| DomainNet | 0.498 ± 0.035 | 0.504 ± 0.030 | 0.011 ± 0.012 | 0.062 ± 0.034 |
| OfficeHome | 0.576 ± 0.043 | 0.525 ± 0.014 | 0.017 ± 0.008 | 0.062 ± 0.018 |
| PACS | 0.510 ± 0.043 | 0.510 ± 0.047 | 0.023 ± 0.014 | 0.092 ± 0.049 |

*Advantage defined as $\max_\tau[\mathrm{TPR}(\tau)-\mathrm{FPR}(\tau)]$. Mean ± std across 3 seeds × all domains.*

### 3.2 Inference Overhead

CRIP latency scales linearly with $K$ (source clients), with modest memory growth.
Measured on NVIDIA GeForce RTX 4060 Laptop GPU (batch size 1).

| Dataset | Method | Latency (ms) | FLOPs (G) | Peak Mem. (MB) | Overhead |
|---------|--------|:-----------:|:---------:|:-------------:|:--------:|
| DomainNet | Baseline | 3.1 ± 1.1 | 3.63 | 1165 | 1.0× |
| DomainNet | CRIP ($K{=}1$) | 7.1 ± 2.5 | 7.25 | 1178 | 2.3× |
| DomainNet | CRIP ($K{=}3$) | 14.1 ± 5.2 | 14.51 | 1202 | 4.5× |
| DomainNet | CRIP ($K{=}5$) | 20.8 ± 7.7 | 21.76 | 1227 | 6.7× |
| PACS | Baseline | 2.4 ± 0.4 | 3.63 | 1186 | 1.0× |
| PACS | CRIP ($K{=}3$) | 10.5 ± 1.7 | 14.51 | 1223 | 4.3× |
| OfficeHome | Baseline | 2.6 ± 0.6 | 3.63 | 1295 | 1.0× |
| OfficeHome | CRIP ($K{=}3$) | 10.9 ± 2.5 | 14.51 | 1332 | 4.2× |

### 3.3 Per-Component Latency Breakdown

Source feature extraction dominates the total cost and scales linearly with $K$;
the residual injection stage is nearly constant.

| Dataset | $K$ | Feat. Extract (ms) | Inject (ms) | FLOPs (G) |
|---------|:---:|:------------------:|:-----------:|:---------:|
| DomainNet | 1 | 3.4 ± 1.2 | 3.8 ± 1.3 | 7.25 |
| DomainNet | 3 | 9.8 ± 3.6 | 4.3 ± 1.5 | 14.51 |
| DomainNet | 5 | 15.2 ± 5.7 | 4.6 ± 1.5 | 21.76 |
| PACS | 1 | 2.1 ± 0.2 | 2.7 ± 0.3 | 7.25 |
| PACS | 3 | 6.7 ± 1.3 | 3.1 ± 0.5 | 14.51 |
| OfficeHome | 1 | 2.5 ± 0.6 | 3.1 ± 0.9 | 7.25 |
| OfficeHome | 3 | 7.1 ± 1.4 | 3.3 ± 0.9 | 14.51 |

### 3.4 CKA Region Contrast

High-CKA channel pairs consistently exhibit higher profile similarity than
low-CKA pairs across all datasets and selection ratios ($p < 10^{-8}$ for all).

*Full tables available in `CRIPcode/class_selectivity_profile_validation_full_matrices/cka_region_contrasts/`.*

---

## Citation

If you use this code, please cite:

```bibtex
@article{jiang2026CRIP,
  title   = {{CRIP}: Channel Level Representation Injection for Personalized One-Shot Federated Learning},
  author  = {Jiang, Zijian and Sun, Chaoli and Wang, Handing and Wang, Xilu},
  journal = {arXiv preprint arXiv:2608.02222},
  year    = {2026}
}
```

## License

This project is released for academic research purposes. See the paper for details.
