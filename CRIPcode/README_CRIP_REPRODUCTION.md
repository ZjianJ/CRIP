# CRIP Reproduction Notes

This project contains the submitted paper `CRIP: Channel Level Representation
Injection for Personalized One-Shot Federated Learning` and its experimental
code bundle. The reusable implementation added here is:

- `methods/CRIP.py`: generic CRIP calibration and inference wrapper.
- `demo_crip_minimal.py`: a self-contained smoke test that needs no external
  dataset or checkpoints.

## Main Algorithm

For one target client:

1. Keep the target model and source client feature extractors fixed.
2. Run a small target-domain calibration batch through the target model and
   all source models.
3. For each selected layer and each target/source pair, compute channel-wise
   linear CKA:
   `S[c, c'] = CKA(psi_target_c, psi_source_c')`.
4. Select the top-1 channel, or top-k channels for the CRIP-K variant.
5. During inference, forward the same input through source models, gather the
   aligned source channels, average them across sources, and inject them into
   the target representation:
   `z_hat = z_target + alpha * z_source_bar`.

The implementation also supports `injection_mode="convex"` for compatibility
with the existing experiment scripts, which use
`z_hat = (1 - alpha) * z_target + alpha * z_source_bar`.

## Smoke Test

Run:

```bash
python demo_crip_minimal.py --device cpu
```

Expected behavior: it prints the calibrated layers, per-source mean CKA scores,
base/CRIP output shapes, and a non-zero mean logit delta.

## Main Paper Results Reproduced Locally

Resources from `D:/code/CKA-Fuse` have been connected into this project through
directory junctions:

- `saved_local_models_resnet18`
- `saved_local_models_resnet18_pacs_es`
- `saved_local_models_resnet18_officehome_es`

The external datasets used by the original scripts are available at:

- DomainNet: `D:/code/DomainNet`
- PACS HDF5: `D:/code/PACS/Train val splits and h5py files pre-read`
- OfficeHome: HuggingFace dataset `flwrlabs/office-home`

Run all three main CRIP reproductions:

```powershell
.\run_reproduce_crip_main.ps1
```

Current reproduced CRIP top-1 results (`alpha=0.8`, `layer4.1.conv2`,
mean/std alignment enabled):

| Dataset | Domains | CRIP Acc. (%) | Avg (%) |
| --- | --- | --- | --- |
| DomainNet | C / I / P / Q / R / S | 81.17 / 68.97 / 87.24 / 91.47 / 98.15 / 85.66 | 85.44 |
| PACS | A / C / P / S | 88.53 / 60.49 / 95.99 / 63.58 | 77.15 |
| OfficeHome | A / C / P / R | 63.37 / 60.32 / 81.98 / 79.82 | 71.37 |

The result files are:

- `reproduced_crip_results_domainnet/domainnet_6domains_crip_top1_alpha0p8.json`
- `reproduced_crip_results_pacs/pacs_4domains_crip_top1_alpha0p8.json`
- `reproduced_crip_results_officehome/officehome_4domains_crip_top1_alpha0p8_val.json`

These reproduced files are single-seed results and should not be reported as
statistical evidence.

## Multi-Seed Statistical Validation

Reviewer-facing statistics can be produced with the new multi-seed pipeline.
It trains seed-specific client checkpoints, evaluates CRIP, and aggregates
mean, sample standard deviation, 95% confidence intervals, paired tests,
Bonferroni-corrected p-values, and paired effect sizes.

Run the full 3-seed protocol:

```powershell
python run_multiseed_experiments.py `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --device cuda
```

Run the same protocol with the FedPFT comparison baseline:

```powershell
python run_multiseed_experiments.py `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --device cuda `
  --baselines fedpft
```

Run the same protocol with the communication-limited VQCFL comparison
baseline. With `--only_baselines vqcfl`, the scheduler skips the unrelated CRIP
one-shot client-training stage and runs VQCFL from the shared ImageNet
initialization:

```powershell
python run_multiseed_experiments.py `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --device cuda `
  --only_baselines vqcfl `
  --vqcfl_rounds 10
```

Run the same protocol with the multi-round FDRL comparison baseline:

```powershell
python run_multiseed_experiments.py `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --device cuda `
  --only_baselines fdrl `
  --fdrl_rounds 200 `
  --fdrl_local_epochs 5 `
  --fdrl_local_lr 0.1 `
  --fdrl_alpha_model 1 `
  --fdrl_beta_rep 1
```

Run the same protocol with the one-shot personalized FOL comparison baseline:

```powershell
python run_multiseed_experiments.py `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --device cuda `
  --skip_train `
  --only_baselines fol
```

Outputs:

- `multiseed_results/checkpoints/<dataset>/seed_<seed>/client_*.pth`
- `multiseed_results/training_logs/<dataset>/*_seed<seed>.csv`
- `multiseed_results/eval/<dataset>/*_seed<seed>*.csv`
- `multiseed_results/statistics/multiseed_statistics.csv`
- `multiseed_results/statistics/multiseed_statistics.md`

To aggregate already completed runs:

```powershell
python aggregate_multiseed_results.py `
  --inputs multiseed_results/eval/domainnet/*.csv `
           multiseed_results/eval/pacs/*.csv `
           multiseed_results/eval/officehome/*.csv `
  --out_dir multiseed_results/statistics
```

The aggregation first averages repeated rows within the same
`dataset/method/domain/seed`, then computes statistics across seeds. This avoids
treating multiple clients or duplicate CSV files from one seed as independent
random seeds.

## FedPFT Baseline

The adapted FedPFT baseline is implemented in `baseline_fedpft.py`. It follows
the Parametric Feature Transfer idea: each client extracts frozen foundation
features, fits per-class Gaussian mixture models, the server samples synthetic
features from those GMMs, and then trains a linear classifier head.

The original public implementation has been cloned for reference under:

- `../external_baselines/FedPFT`

Our adapter keeps the local experimental setting aligned with CRIP:

- same `DomainNet`, `PACS`, and `OfficeHome` target domains
- same seeds and K-shot value
- same output schema as CRIP, with `method=FedPFT`
- same multi-seed statistics aggregator

Example standalone FedPFT run on PACS:

```powershell
python baseline_fedpft.py `
  --dataset pacs `
  --seed 42 `
  --device cuda `
  --num_classes 7 `
  --pacs_root "D:/code/PACS/Train val splits and h5py files pre-read" `
  --split test `
  --client_domain_map "0:art_painting,1:cartoon,2:photo,3:sketch" `
  --ckpt_dir "multiseed_results/checkpoints/pacs/seed_42" `
  --out_dir "multiseed_results/eval/pacs" `
  --out_name "pacs_seed42_fedpft"
```

## FedBiP Baseline

The official FedBiP repository is cloned under:

- `../external_baselines/FedBiP`

FedBiP is heavier than FedPFT. Its official workflow has three stages:

1. concept/prompt personalization with Stable Diffusion
2. synthetic image generation
3. classifier training on generated images

The adapter `fedbip_official_adapter.py` does not replace that algorithm with a
lightweight proxy. It prepares/prints/runs the official commands and converts
the final classifier-training logs into the same CSV schema used by CRIP and
FedPFT (`method=FedBiP`).

Check whether FedBiP can see the expected data folders:

```powershell
python fedbip_official_adapter.py --stages check --datasets domainnet,pacs,officehome
```

Create a junction for DomainNet, which already has a compatible folder layout:

```powershell
python fedbip_official_adapter.py `
  --stages prepare,check `
  --datasets domainnet `
  --domainnet_root "D:/code/DomainNet"
```

PACS and OfficeHome in this project are currently stored as HDF5 / HuggingFace
datasets, while the official FedBiP scripts expect folder-layout datasets under
`external_baselines/FedBiP/data/pacs/kfold` and
`external_baselines/FedBiP/data/officehome`. Export or prepare those folder
layouts before running FedBiP on those datasets.

Dry-run the official FedBiP commands:

```powershell
python fedbip_official_adapter.py `
  --stages train,generate,clf `
  --datasets domainnet `
  --seeds 42,123,456 `
  --dry_run
```

After the official `clf` stage has produced logs, convert them to comparison
CSVs:

```powershell
python fedbip_official_adapter.py `
  --stages collect `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --out_dir "multiseed_results/eval/fedbip"
```

Then aggregate with the existing statistics script:

```powershell
python aggregate_multiseed_results.py `
  --inputs multiseed_results/eval/domainnet/*.csv `
           multiseed_results/eval/pacs/*.csv `
           multiseed_results/eval/officehome/*.csv `
           multiseed_results/eval/fedbip/*.csv `
  --out_dir multiseed_results/statistics_all_3seeds_with_fedpft_fedbip `
  --seeds 42,123,456
```

## VQCFL Baseline

The IEEE paper linked as document `11105561` corresponds to
`Vector Quantization-Based Clustered Federated Learning with Global Feature
Anchors for Improved Representation and Generalization`. Its public GitHub
repository is available only as a placeholder at the time of writing:

- `../external_baselines/VQCFL`

The repository README describes the intended method but states that code will
be released after paper acceptance. Therefore, this project adds a
paper-faithful local implementation in `baseline_vqcfl.py` based on the PDF
placed in the project root:

- `../Vector_Quantization-Based_Clustered_Federated_Learning_With_Global_Feature_Anchors_for_Improved_Representation_and_Generalization.pdf`

The implementation follows the paper-level algorithm rather than the earlier
proxy:

- same client/domain splits, K-shot setting, and random seed list as CRIP
- same shared ImageNet initialization used by the CRIP client-training scripts
- VQNet with learnable feature dictionary vectors
- fused classifier input from feature extractor output and VQNet reconstruction
- local loss `Llocal = Lcls + eta(t/2) LVQNet + kappa(t/2) Lanchor`
- `LVQNet = Lrecon + gamma Lquant + zeta Ldictionary`
- thresholded anchor regularization `max(||v_i-a_i||^2-delta, 0)`
- UPGMA/average-linkage hierarchical clustering using cosine distance between
  corresponding feature dictionary vectors
- intracluster weighted aggregation of feature extractor/classifier parameters
- global feature dictionary update by averaging client dictionary vectors
- cross-cluster classifier aggregation using classifier cosine similarity
- same CSV schema as CRIP/FedPFT, with `method=VQCFL`

By default, VQCFL does not initialize from the previously trained
`client_*.pth` files. Those checkpoints are used only to populate the existing
`Base Acc` column for side-by-side reporting. To intentionally run a warm-start
variant, add `--vqcfl_init_from_ckpt`; do not report that variant as the main
VQCFL comparison.

Because VQCFL is a multi-round FL method while CRIP is one-shot inference-time
personalization, the recommended reviewer-facing setting caps communication at
10 rounds and one local epoch per round. The paper uses clustering interval
`Tc=5`, anchor threshold `delta=0.1`, SGD, and learning-rate decay `0.99`;
these are the defaults of the adapter.

```powershell
python run_multiseed_experiments.py `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --device cuda `
  --only_baselines vqcfl `
  --vqcfl_rounds 10 `
  --vqcfl_local_epochs 1 `
  --vqcfl_num_clusters 2 `
  --vqcfl_num_codewords 16 `
  --vqcfl_cluster_interval 5 `
  --vqcfl_anchor_delta 0.1
```

To run VQCFL together with FedPFT after CRIP checkpoints already exist:

```powershell
python run_multiseed_experiments.py `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --device cuda `
  --skip_train `
  --only_baselines fedpft,vqcfl `
  --vqcfl_rounds 10 `
  --vqcfl_cluster_interval 5
```

For a quicker smoke test on one seed and one dataset:

```powershell
python baseline_vqcfl.py `
  --dataset pacs `
  --seed 42 `
  --device cuda `
  --num_classes 7 `
  --pacs_root "D:/code/PACS/Train val splits and h5py files pre-read" `
  --split test `
  --client_domain_map "0:art_painting,1:cartoon,2:photo,3:sketch" `
  --ckpt_dir "multiseed_results/checkpoints/pacs/seed_42" `
  --rounds 10 `
  --cluster_interval 5 `
  --anchor_delta 0.1 `
  --out_dir "multiseed_results/eval/pacs" `
  --out_name "pacs_seed42_vqcfl_r10"
```

A legacy single-seed preview can be generated for sanity checks only:

```powershell
python aggregate_multiseed_results.py `
  --inputs reproduced_crip_results_domainnet/*.csv `
           reproduced_crip_results_pacs/*.csv `
           reproduced_crip_results_officehome/*.csv `
  --out_dir multiseed_results/statistics_legacy_single_seed `
  --default_seed 0
```

## FDRL Baseline

The IEEE paper linked as document `10345648` corresponds to `Federated
Discriminative Representation Learning for Image Classification`. This project
adds a local adapted implementation in `baseline_fdrl.py` so it can be compared
under the same client/domain/K-shot setting as CRIP.

The implementation follows the paper-level multi-round mechanism in Algorithm
1 and Eq. (10):

- each client has a shared ResNet18 encoder and a private ResNet18 encoder
- the classifier consumes concatenated shared/private features
- local training optimizes cross-entropy plus the model-difference similarity
  `alpha * Sm` and representation-overlap similarity `beta * Sr`
- `Sm` is implemented as an exponential-kernel similarity between matched
  shared/private model parameters
- `Sr` is implemented as the absolute inner-product overlap between
  shared/private representations
- each round can sample a random subset of participating clients
- the server aggregates only the selected shared encoders; by default this uses
  the paper's uniform average `pt = 1/m`
- private encoders and classifier heads remain client-local
- same CSV schema as CRIP/FedPFT/VQCFL, with `method=FDRL`

By default, FDRL uses randomly initialized CNN encoders, matching the paper's
from-scratch CNN setting. To intentionally use the ImageNet initialization used
by the other ResNet18 baselines, add `--fdrl_pretrained`. Previously trained
CRIP `client_*.pth` files are used only to populate `Base Acc` when they exist;
to intentionally run a warm-start variant, add `--fdrl_init_from_ckpt`.

The paper reports the main FL setting as `K = 200` communication rounds,
`tau = 5` local updates/epochs, learning rate `eta = 0.1`, and cross-validated
regularization weights with the best setting `alpha = beta = 1`. Those values
are the defaults exposed by this adapter. In the original paper `r = 0.1` is
used with many clients; because our domain-level benchmarks have only 4-6
clients, the default reviewer-facing setting uses full participation
(`--fdrl_participation_rate 1.0`) while still supporting partial participation.

Full 3-seed FDRL run:

```powershell
python run_multiseed_experiments.py `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --device cuda `
  --only_baselines fdrl `
  --fdrl_rounds 200 `
  --fdrl_local_epochs 5 `
  --fdrl_local_lr 0.1 `
  --fdrl_alpha_model 1 `
  --fdrl_beta_rep 1 `
  --fdrl_participation_rate 1.0 `
  --fdrl_eval_interval 5
```

For a quicker smoke test on one seed and one dataset:

```powershell
python baseline_fdrl.py `
  --dataset pacs `
  --seed 42 `
  --device cuda `
  --num_classes 7 `
  --pacs_root "D:/code/PACS/Train val splits and h5py files pre-read" `
  --split test `
  --client_domain_map "0:art_painting,1:cartoon,2:photo,3:sketch" `
  --ckpt_dir "multiseed_results/checkpoints/pacs/seed_42" `
  --rounds 10 `
  --local_epochs 5 `
  --local_lr 0.1 `
  --alpha_model 1 `
  --beta_rep 1 `
  --out_dir "multiseed_results/eval/pacs" `
  --out_name "pacs_seed42_fdrl_r10"
```

## FOL Baseline

The ICML 2025 paper `Federated Oriented Learning: A Practical One-Shot
Personalized Federated Learning Framework` is added as `baseline_fol.py`. The
official supplementary code is kept for reference under:

- `../external_baselines/FOL/supplementary/FOLcode`

FOL is a one-shot PFL method. To keep the experimental setting aligned with
CRIP, stage-1 client pretraining uses the same seed-specific `client_*.pth`
checkpoints produced by this project. For every target domain, the adapter then
runs the remaining FOL stages locally:

- collect all peer client models as candidate base models
- fine-tune each peer model on the target client's K-shot training data
- run alignment-regularized structured pruning with gating parameters
- post-pruning fine-tune the adapted peer model
- score the adapted peer models plus the local model on a target validation
  split; ties are broken by cosine similarity to the local model
- select Top-K candidates
- optimize ensemble weights with cross-entropy
- distill the weighted ensemble into a student initialized from the local model

The default hyperparameters follow the official notebooks:

- initial fine-tuning: SGD, lr `0.01`, momentum `0.9`, weight decay `0.001`,
  `200` epochs, patience `50`
- structured pruning: SGD lr `0.01`, StepLR step `20`, gamma `0.1`, `50`
  epochs, `lambda=0.1`, `gamma_shared=0.05`, `gamma_unshared=0.02`, gradient
  clipping `1.0`, gates clamped to `[0,1]`
- post-pruning fine-tuning: same as initial fine-tuning
- ensemble refinement: SGD lr `0.01`, momentum `0.9`, `200` epochs, patience
  `20`
- distillation: temperature `2.0`, local-model L2 regularization `0.01`, SGD
  lr `0.01`, momentum `0.9`, weight decay `0.001`, `200` epochs, patience `20`

Full 3-seed FOL run after local checkpoints already exist:

```powershell
python run_multiseed_experiments.py `
  --datasets domainnet,pacs,officehome `
  --seeds 42,123,456 `
  --device cuda `
  --skip_train `
  --only_baselines fol
```

If checkpoints do not exist yet, remove `--skip_train`; the runner will first
train the same local client models used by CRIP.

Quick one-source smoke test:

```powershell
python run_multiseed_experiments.py `
  --datasets pacs `
  --seeds 42 `
  --device cuda `
  --skip_train `
  --only_baselines fol `
  --fol_candidate_limit 1 `
  --fol_top_k 2 `
  --fol_ft_epochs 1 `
  --fol_prune_epochs 1 `
  --fol_post_ft_epochs 1 `
  --fol_ensemble_epochs 1 `
  --fol_distill_epochs 1 `
  --skip_aggregate
```

## Using Real Client Checkpoints

After training local clients with the existing scripts, create a target model,
load source models, and call:

```python
from methods.CRIP import CRIPPersonalizer, build_crip_plans

plans = build_crip_plans(
    target_model=target_model,
    source_models=source_models,
    calibration_loader=target_local_loader,
    layer_paths=["layer4.1.bn2"],
    device="cuda",
    max_calibration_batches=4,
    alpha=0.8,
    match_mode="top1",
    injection_mode="residual",
)
model = CRIPPersonalizer(target_model, source_models, plans, device="cuda")
logits = model(images)
```

The original dataset-specific scripts remain available:

- `exp_fuse_soft_topk_residual_inject.py` for DomainNet.
- `exp_fuse_RIonPACS.py` for PACS HDF5.
- `exp_fuse_basic_residual_inject_topk_officehome_hf.py` for Office-Home.
