# Server Runbook for CRIP Comparison Experiments

This bundle contains code only. Large datasets, checkpoints, generated results,
and external baseline repositories are intentionally excluded.

## 1. Expected Layout

After unzipping on the server:

```text
CRIP_server_bundle/
  CRIPcode/
  reviews.md
  RESPONSE_TO_REVIEWS.md
  SUPPLEMENTARY_EXPERIMENTS_PLAN.md
  SERVER_RUNBOOK.md
```

Run commands from inside `CRIPcode/`.

## 2. Python Environment

Recommended:

```bash
conda create -n crip python=3.10 -y
conda activate crip
pip install torch torchvision torchaudio
pip install numpy scipy scikit-learn pandas tqdm h5py datasets pillow matplotlib
```

If the server has a specific CUDA version, install the matching PyTorch build
from the official PyTorch selector.

## 3. Data Paths

Default paths in the scripts are Windows paths. On the server, pass Linux paths
explicitly:

```bash
--domainnet_root /path/to/DomainNet
--pacs_root "/path/to/PACS/Train val splits and h5py files pre-read"
```

OfficeHome uses the HuggingFace dataset `flwrlabs/office-home`; make sure the
server can access HuggingFace or has the dataset cached.

DomainNet should contain the image folders and the provided split text files in
`CRIPcode/data/DomainNet_Dataset_Train_Test`.

PACS should contain HDF5 files named like:

```text
art_painting_train.hdf5
art_painting_val.hdf5
art_painting_test.hdf5
...
```

## 4. Full CRIP Multi-Seed Run

```bash
python run_multiseed_experiments.py \
  --datasets domainnet,pacs,officehome \
  --seeds 42,123,456 \
  --device cuda \
  --domainnet_root /path/to/DomainNet \
  --pacs_root "/path/to/PACS/Train val splits and h5py files pre-read"
```

## 5. Add FedPFT

If CRIP checkpoints already exist:

```bash
python run_multiseed_experiments.py \
  --datasets domainnet,pacs,officehome \
  --seeds 42,123,456 \
  --device cuda \
  --skip_train \
  --only_baselines fedpft \
  --domainnet_root /path/to/DomainNet \
  --pacs_root "/path/to/PACS/Train val splits and h5py files pre-read"
```

## 6. Add VQCFL

Stable 20-round setting used for the adapted VQCFL comparison:

```bash
python run_multiseed_experiments.py \
  --datasets domainnet,pacs,officehome \
  --seeds 42,123,456 \
  --device cuda \
  --only_baselines vqcfl \
  --vqcfl_rounds 20 \
  --vqcfl_local_epochs 5 \
  --vqcfl_local_lr 0.015 \
  --vqcfl_vq_loss_weight 0.1 \
  --vqcfl_anchor_loss_weight 0.01 \
  --vqcfl_cluster_interval 5 \
  --vqcfl_anchor_delta 0.1 \
  --vqcfl_normalize_classifier_weights \
  --domainnet_root /path/to/DomainNet \
  --pacs_root "/path/to/PACS/Train val splits and h5py files pre-read"
```

For a 100-round stability test, reduce per-round update/regularization strength:

```bash
python run_multiseed_experiments.py \
  --datasets pacs \
  --seeds 42 \
  --device cuda \
  --only_baselines vqcfl \
  --vqcfl_rounds 100 \
  --vqcfl_local_epochs 1 \
  --vqcfl_local_lr 0.003 \
  --vqcfl_vq_loss_weight 0.03 \
  --vqcfl_anchor_loss_weight 0.003 \
  --vqcfl_anchor_align_alpha 0.1 \
  --vqcfl_anchor_momentum 0.9 \
  --vqcfl_cluster_interval 10 \
  --vqcfl_anchor_delta 0.1 \
  --vqcfl_normalize_classifier_weights \
  --pacs_root "/path/to/PACS/Train val splits and h5py files pre-read"
```

## 7. Add FDRL

FDRL is another multi-round comparison method. The adapted implementation
follows Algorithm 1 and Eq. (10) from the paper: shared/private encoders,
model-difference similarity, representation-overlap similarity, and server-side
uniform averaging of selected shared encoders.

```bash
python run_multiseed_experiments.py \
  --datasets domainnet,pacs,officehome \
  --seeds 42,123,456 \
  --device cuda \
  --only_baselines fdrl \
  --fdrl_rounds 200 \
  --fdrl_local_epochs 5 \
  --fdrl_local_lr 0.1 \
  --fdrl_alpha_model 1 \
  --fdrl_beta_rep 1 \
  --fdrl_participation_rate 1.0 \
  --fdrl_eval_interval 5 \
  --domainnet_root /path/to/DomainNet \
  --pacs_root "/path/to/PACS/Train val splits and h5py files pre-read"
```

## 8. Aggregate Existing Results

```bash
python aggregate_multiseed_results.py \
  --inputs multiseed_results/eval/domainnet/*.csv \
           multiseed_results/eval/pacs/*.csv \
           multiseed_results/eval/officehome/*.csv \
  --out_dir multiseed_results/statistics \
  --seeds 42,123,456
```

## 9. FedBiP

FedBiP requires the official repository and folder-layout data. The bundle only
contains `fedbip_official_adapter.py`; clone the official repository separately:

```bash
git clone https://github.com/HaokunChen245/FedBiP ../external_baselines/FedBiP
```

Then follow the `FedBiP Baseline` section in
`CRIPcode/README_CRIP_REPRODUCTION.md`.
