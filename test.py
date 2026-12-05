"""Evaluate the four matched paper conditions on the held-out OfficeHome images."""

import argparse
import json
from pathlib import Path
from statistics import mean

from experiment import evaluate_checkpoint, save_json

ROOT = Path(__file__).resolve().parent


def evaluate_single(args, targets):
    rows = []
    for arm, method in (("without_smoothing", "single_frozen_ce"),
                        ("with_smoothing", "single_frozen_hierarchy")):
        directory = args.results_dir / "single_lora_frozen" / arm
        manifest = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
        settings = {key: value for key, value in manifest["settings"].items()
                    if key not in ("configurations", "seeds", "test_envs")}
        settings.update(configuration="B", seed=42)
        for target in targets:
            fold = Path(arm) / "B" / "seed_42" / f"TE{target}"
            options = argparse.Namespace(
                checkpoint=directory.parent / fold / "best.pth", split="test", device=args.device,
                data_dir=args.data_dir, base_model_dir=args.base_model_dir, eval_batch_size=128,
                num_workers=0, max_eval_batches=args.max_eval_batches,
                output=args.output_dir / fold / "evaluation.json")
            report = evaluate_checkpoint(options, expected_settings=settings, expected_target=target)
            rows.append({"method": method, **{key: report[key] for key in (
                "target", "domain", "accuracy", "cross_entropy", "num_examples", "partial_evaluation")}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", choices=("all", "single-frozen", "cosine"), default="all", nargs="?")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results",
                        help="Parent directory of single_lora_frozen/ and cosine_top2/.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "OfficeHomeDataset_10072016")
    parser.add_argument("--base-model-dir", type=Path, default=ROOT / "base_models")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--fold", type=int, choices=range(4), help="Evaluate only this held-out domain.")
    parser.add_argument("--max-eval-batches", type=int, help="Use a partial test for a quick check.")
    args = parser.parse_args()
    if args.max_eval_batches is not None and args.max_eval_batches < 1:
        parser.error("--max-eval-batches must be positive")
    if args.output_dir.resolve().is_relative_to(args.results_dir.resolve()):
        parser.error("Choose an evaluation output directory outside the saved results.")
    targets = list(range(4)) if args.fold is None else [args.fold]
    rows = evaluate_single(args, targets) if args.pair in ("all", "single-frozen") else []
    if args.pair in ("all", "cosine"):
        from support.test_frozen import evaluate_frozen

        rows.extend(evaluate_frozen(args.results_dir / "cosine_top2", args.data_dir, args.base_model_dir,
                                    args.device, targets=targets, max_eval_batches=args.max_eval_batches))
    full = args.fold is None and args.max_eval_batches is None
    methods = dict.fromkeys(row["method"] for row in rows)
    means = {method: 100 * mean(row["accuracy"] for row in rows if row["method"] == method)
             for method in methods}
    mean_ce = {method: mean(row["cross_entropy"] for row in rows if row["method"] == method)
               for method in methods}
    summary = {"seed": 42, "four_full_domains": full, "folds": rows, "mean_accuracy_percent": means,
               "mean_cross_entropy": mean_ce}
    save_json(args.output_dir / "summary.json", summary)
    for method, accuracy in means.items():
        print(f"{method}: {accuracy:.2f}% ({'four domains' if full else 'partial evaluation'})")


if __name__ == "__main__":
    main()
