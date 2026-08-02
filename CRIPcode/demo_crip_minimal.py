import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from methods.CRIP import CRIPPersonalizer, build_crip_plans, evaluate_accuracy
from model.TWOlayerCNN import get_two_layer_cnn


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal CRIP smoke test without external datasets.")
    parser.add_argument("--num_clients", type=int, default=3)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--num_samples", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--calib_batches", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--match_mode", choices=["top1", "topk"], default="top1")
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--injection_mode", choices=["residual", "convex"], default="residual")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(7)
    device = torch.device(args.device)

    x = torch.randn(args.num_samples, 3, 32, 32)
    y = torch.randint(0, args.num_classes, (args.num_samples,))
    loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=False)

    models = {
        cid: get_two_layer_cnn(num_classes=args.num_classes).to(device)
        for cid in range(args.num_clients)
    }

    target_id = 0
    target_model = models[target_id]
    source_models = {cid: model for cid, model in models.items() if cid != target_id}

    plans = build_crip_plans(
        target_model=target_model,
        source_models=source_models,
        calibration_loader=loader,
        layer_paths=["conv1", "conv2"],
        device=device,
        max_calibration_batches=args.calib_batches,
        alpha=args.alpha,
        match_mode=args.match_mode,
        topk=args.topk,
        injection_mode=args.injection_mode,
        align_mean_std=True,
    )

    crip_model = CRIPPersonalizer(
        target_model=target_model,
        source_models=source_models,
        plans=plans,
        device=device,
    )

    xb, _ = next(iter(loader))
    xb = xb.to(device)
    with torch.no_grad():
        base_logits = target_model(xb)
        crip_logits = crip_model(xb)

    print("Built CRIP plans for layers:", ", ".join(plans.keys()))
    for layer, plan in plans.items():
        print(f"  {layer}: mode={plan.match_mode}, topk={plan.topk}, mean_similarity={plan.mean_similarity}")
    print("base logits shape:", tuple(base_logits.shape))
    print("crip logits shape:", tuple(crip_logits.shape))
    print("mean abs logit delta:", float((crip_logits - base_logits).abs().mean().item()))
    print("base random-data acc:", f"{evaluate_accuracy(target_model, loader, device):.4f}")
    print("crip random-data acc:", f"{evaluate_accuracy(crip_model, loader, device):.4f}")


if __name__ == "__main__":
    main()
