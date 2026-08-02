import argparse
import csv
import glob
import os
import re
import subprocess
import sys
from typing import Dict, Iterable, List, Optional, Tuple


DOMAINS = {
    "domainnet": ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"],
    "pacs": ["art_painting", "cartoon", "photo", "sketch"],
    "officehome": ["Art", "Clipart", "Product", "Real"],
}

NUM_CLASSES = {
    "domainnet": 10,
    "pacs": 7,
    "officehome": 20,
}


def canonical_domain(dataset: str, domain: str) -> str:
    if dataset == "officehome" and domain == "Real":
        return "Real World"
    return domain


def parse_csv_list(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_seed_map(text: str) -> Dict[int, int]:
    if not text:
        return {}
    mapping = {}
    for item in parse_csv_list(text):
        left, right = item.split(":", 1)
        mapping[int(left)] = int(right)
    return mapping


def run_command(cmd: List[str], cwd: str, dry_run: bool, log_path: Optional[str] = None) -> None:
    print("[Run] " + " ".join(cmd))
    if log_path:
        print(f"[Log] {log_path}")
    if dry_run:
        return
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            subprocess.run(cmd, cwd=cwd, check=True, stdout=f, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, cwd=cwd, check=True)


def ensure_junction(link_path: str, target_path: str, dry_run: bool) -> None:
    if os.path.exists(link_path):
        print(f"[Exists] {link_path}")
        return
    os.makedirs(os.path.dirname(link_path), exist_ok=True)
    cmd = ["cmd", "/c", "mklink", "/J", link_path, target_path]
    run_command(cmd, cwd=os.getcwd(), dry_run=dry_run)


def prepare_data_links(args: argparse.Namespace) -> None:
    data_root = os.path.join(args.repo_path, "data")
    os.makedirs(data_root, exist_ok=True)
    if args.domainnet_root:
        ensure_junction(os.path.join(data_root, "domainnet"), args.domainnet_root, args.dry_run)
    if args.fedbip_pacs_root:
        ensure_junction(os.path.join(data_root, "pacs", "kfold"), args.fedbip_pacs_root, args.dry_run)
    if args.fedbip_officehome_root:
        ensure_junction(os.path.join(data_root, "officehome"), args.fedbip_officehome_root, args.dry_run)


def check_data(args: argparse.Namespace, datasets: Iterable[str]) -> None:
    for dataset in datasets:
        if dataset == "domainnet":
            path = os.path.join(args.repo_path, "data", "domainnet")
        elif dataset == "pacs":
            path = os.path.join(args.repo_path, "data", "pacs", "kfold")
        elif dataset == "officehome":
            path = os.path.join(args.repo_path, "data", "officehome")
        else:
            raise ValueError(dataset)
        status = "OK" if os.path.exists(path) else "MISSING"
        print(f"[Data] {dataset}: {status} {path}")


def fedbip_train_commands(dataset: str, seed: int, args: argparse.Namespace) -> List[List[str]]:
    commands = []
    for domain in DOMAINS[dataset]:
        output_dir = os.path.join(
            args.work_root,
            f"exps_{dataset}",
            f"prompt_seed{seed}_d_{domain}_multiclient",
        )
        commands.append([
            sys.executable,
            "train.py",
            "--output_dir", output_dir,
            "--evaluation_type", "generate",
            "--num_train_epochs", str(args.prompt_epochs),
            "--train_batch_size", str(args.prompt_batch_size),
            "--domain", domain,
            "--train_type", "prompt",
            "--dataset", dataset,
            "--num_shot", str(args.num_shot),
            "--learning_rate", str(args.prompt_lr),
            "--seed", str(seed),
            "--report_to", "none",
        ])
    return commands


def fedbip_generate_commands(dataset: str, seed: int, args: argparse.Namespace) -> List[List[str]]:
    commands = []
    for domain in DOMAINS[dataset]:
        output_dir = os.path.join(args.work_root, f"datasets_{dataset}_seed{seed}")
        commands.append([
            sys.executable,
            "generate.py",
            "--output_dir", output_dir,
            "--evaluation_type", "generate_prompt",
            "--domain", domain,
            "--test_type", args.generate_test_type,
            "--dataset", dataset,
            "--seed", str(seed),
        ])
    return commands


def fedbip_clf_command(dataset: str, args: argparse.Namespace) -> List[str]:
    log_dir = os.path.join(args.work_root, "logs_fedbip", dataset)
    os.makedirs(log_dir, exist_ok=True)
    return [
        sys.executable,
        "clf_train.py",
        "--train_type", args.clf_train_type,
        "--dataset", dataset,
        "--pretrained",
        "--train_batch_size", str(args.clf_batch_size),
    ]


def load_base_accs(eval_root: str, dataset: str, seeds: List[int]) -> Dict[Tuple[int, str], float]:
    pattern = os.path.join(eval_root, dataset, "*crip*.csv")
    base: Dict[Tuple[int, str], float] = {}
    for path in glob.glob(pattern):
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                seed = int(float(row.get("seed", 0)))
                if seed not in seeds:
                    continue
                domain = canonical_domain(dataset, row["domain"])
                base[(seed, domain)] = float(row["acc_base"])
    return base


def parse_fedbip_log(path: str, seed_map: Dict[int, int]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    current_seed: Optional[int] = None
    current_setting = ""
    domain_accs: Dict[str, float] = {}
    seed_re = re.compile(r"Training with seed\s+(\d+)\s+and setting\s+(.+)")
    acc_re = re.compile(r"([A-Za-z_ ]+):\s*([0-9]+(?:\.[0-9]+)?)")
    epoch_re = re.compile(r"Epoch\s+\d+:\s+Accuracy\s*=\s*([0-9]+(?:\.[0-9]+)?)")

    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = seed_re.search(line)
            if m:
                current_seed = seed_map.get(int(m.group(1)), int(m.group(1)))
                current_setting = m.group(2).strip()
                domain_accs = {}

            for domain, acc_text in acc_re.findall(line):
                name = domain.strip()
                if name.lower() not in {"epoch", "accuracy"}:
                    domain_accs[name] = float(acc_text) / 100.0

            if current_seed is not None and epoch_re.search(line) and domain_accs:
                for domain, acc in domain_accs.items():
                    rows.append({
                        "seed": current_seed,
                        "domain": domain,
                        "fedbip_acc": acc,
                        "train_setting": current_setting,
                        "source_log": path,
                    })
                domain_accs = {}
    return rows


def collect_results(args: argparse.Namespace, datasets: List[str], seeds: List[int]) -> None:
    seed_map = parse_seed_map(args.seed_map)
    os.makedirs(args.out_dir, exist_ok=True)
    for dataset in datasets:
        base = load_base_accs(args.eval_root, dataset, seeds)
        rows = []
        log_patterns = [os.path.join(args.log_dir, dataset, "*.txt")]
        log_patterns.extend(os.path.join(args.work_root, "logs_fedbip", dataset, "*.txt") for _ in [0])
        for pattern in log_patterns:
            for log_path in glob.glob(pattern):
                for parsed in parse_fedbip_log(log_path, seed_map):
                    seed = int(parsed["seed"])
                    official_domain = str(parsed["domain"])
                    domain = canonical_domain(dataset, official_domain)
                    if seed not in seeds:
                        continue
                    acc_base = base.get((seed, domain), 0.0)
                    acc_fedbip = float(parsed["fedbip_acc"])
                    rows.append({
                        "method": "FedBiP",
                        "seed": seed,
                        "target_id": DOMAINS[dataset].index(official_domain) if official_domain in DOMAINS[dataset] else -1,
                        "domain": domain,
                        "split": args.split,
                        "match_mode": "fedbip_official",
                        "topk": 0,
                        "alpha": 0.0,
                        "align_mean_std": False,
                        "inject_layers": "",
                        "planned_bn_layers": 0,
                        "acc_base": acc_base,
                        "acc_fused": acc_fedbip,
                        "delta": acc_fedbip - acc_base,
                        "train_setting": parsed["train_setting"],
                        "source_log": parsed["source_log"],
                    })
        if not rows:
            print(f"[Warn] No FedBiP rows collected for {dataset}.")
            continue
        out_csv = os.path.join(args.out_dir, f"{dataset}_fedbip_official.csv")
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[Saved] {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_path", type=str, default="../external_baselines/FedBiP")
    ap.add_argument("--datasets", type=str, default="domainnet,pacs,officehome")
    ap.add_argument("--seeds", type=str, default="42,123,456")
    ap.add_argument("--stages", type=str, default="check", help="comma-separated: prepare,check,train,generate,clf,collect")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--work_root", type=str, default="./multiseed_results/fedbip_official")
    ap.add_argument("--out_dir", type=str, default="./multiseed_results/eval/fedbip")
    ap.add_argument("--eval_root", type=str, default="./multiseed_results/eval")
    ap.add_argument("--log_dir", type=str, default="./multiseed_results/fedbip_official/logs_fedbip")
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--seed_map", type=str, default="0:42,1:123,2:456", help="map official clf_train seeds to paper seeds")

    ap.add_argument("--domainnet_root", type=str, default="D:/code/DomainNet")
    ap.add_argument("--fedbip_pacs_root", type=str, default="", help="folder-layout PACS root expected by FedBiP")
    ap.add_argument("--fedbip_officehome_root", type=str, default="", help="folder-layout OfficeHome root expected by FedBiP")

    ap.add_argument("--num_shot", type=int, default=16)
    ap.add_argument("--prompt_epochs", type=int, default=50)
    ap.add_argument("--prompt_batch_size", type=int, default=8)
    ap.add_argument("--prompt_lr", type=float, default=0.1)
    ap.add_argument("--generate_test_type", type=str, default="syn_wnoise_0.1_test_interp")
    ap.add_argument("--clf_train_type", type=str, default="train_syn_wnoise_0.1_interpolated_80")
    ap.add_argument("--clf_batch_size", type=int, default=64)
    args = ap.parse_args()

    args.repo_path = os.path.abspath(args.repo_path)
    args.work_root = os.path.abspath(args.work_root)
    args.out_dir = os.path.abspath(args.out_dir)
    args.eval_root = os.path.abspath(args.eval_root)
    args.log_dir = os.path.abspath(args.log_dir)
    datasets = parse_csv_list(args.datasets)
    seeds = [int(s) for s in parse_csv_list(args.seeds)]
    stages = set(parse_csv_list(args.stages))

    if "prepare" in stages:
        prepare_data_links(args)
    if "check" in stages:
        check_data(args, datasets)
    for dataset in datasets:
        for seed in seeds:
            if "train" in stages:
                for cmd in fedbip_train_commands(dataset, seed, args):
                    run_command(cmd, cwd=args.repo_path, dry_run=args.dry_run)
            if "generate" in stages:
                for cmd in fedbip_generate_commands(dataset, seed, args):
                    run_command(cmd, cwd=args.repo_path, dry_run=args.dry_run)
        if "clf" in stages:
            log_path = os.path.join(args.log_dir, dataset, f"{dataset}_{args.clf_train_type}.txt")
            run_command(fedbip_clf_command(dataset, args), cwd=args.repo_path, dry_run=args.dry_run, log_path=log_path)
    if "collect" in stages:
        collect_results(args, datasets, seeds)


if __name__ == "__main__":
    main()
