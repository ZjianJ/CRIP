$ErrorActionPreference = "Stop"

Write-Host "Running CRIP main-algorithm reproduction..."

python exp_fuse_soft_topk_residual_inject.py `
  --num_clients 6 `
  --num_classes 10 `
  --domainnet_root "D:/code/DomainNet" `
  --split test `
  --ckpt_dir "./saved_local_models_resnet18" `
  --client_domain_map "0:clipart,1:infograph,2:painting,3:quickdraw,4:real,5:sketch" `
  --inject_layers layer4.1.conv2 `
  --alpha 0.8 `
  --align_mean_std `
  --calib_batches 4 `
  --batch_size 128 `
  --block_rows 64 `
  --block_cols 64 `
  --match_mode top1 `
  --topk 1 `
  --seed 0 `
  --out_dir "./reproduced_crip_results_domainnet" `
  --out_name "domainnet_6domains_crip_top1_alpha0p8"

python exp_fuse_RIonPACS.py `
  --num_clients 4 `
  --num_classes 7 `
  --pacs_root "D:/code/PACS/Train val splits and h5py files pre-read" `
  --split test `
  --ckpt_dir "./saved_local_models_resnet18_pacs_es" `
  --client_domain_map "0:art_painting,1:cartoon,2:photo,3:sketch" `
  --inject_layers layer4.1.conv2 `
  --alpha 0.8 `
  --align_mean_std `
  --calib_batches 4 `
  --batch_size 128 `
  --block_rows 64 `
  --block_cols 64 `
  --match_mode top1 `
  --topk 1 `
  --seed 0 `
  --out_dir "./reproduced_crip_results_pacs" `
  --out_name "pacs_4domains_crip_top1_alpha0p8"

python exp_fuse_basic_residual_inject_topk_officehome_hf.py `
  --num_clients 4 `
  --num_classes 65 `
  --split val `
  --ckpt_dir "./saved_local_models_resnet18_officehome_es" `
  --client_domain_map "0:Art,1:Clipart,2:Product,3:Real World" `
  --inject_layers layer4.1.conv2 `
  --alpha 0.8 `
  --align_mean_std `
  --calib_batches 4 `
  --batch_size 128 `
  --block_rows 64 `
  --block_cols 64 `
  --match_mode top1 `
  --topk 1 `
  --seed 0 `
  --out_dir "./reproduced_crip_results_officehome" `
  --out_name "officehome_4domains_crip_top1_alpha0p8_val"

Write-Host "Done. Results are in reproduced_crip_results_* directories."
