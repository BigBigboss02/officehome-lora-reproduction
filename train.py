"""Train the matched OfficeHome paper experiments at seed 42."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", choices=("all", "single-frozen", "cosine"), default="all", nargs="?")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "OfficeHomeDataset_10072016")
    parser.add_argument("--base-model-dir", type=Path, default=ROOT / "base_models")
    parser.add_argument("--output-dir", type=Path, help="Output parent (defaults to runs/seed42 or runs/quick).")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--fold", type=int, choices=range(4), help="Train on one held-out fold.")
    parser.add_argument("--quick", action="store_true", help="Run short training and validation jobs, on Art by default.")
    args = parser.parse_args()
    default_output = ROOT / "runs" / ("quick" if args.quick else "seed42")
    output = (args.output_dir or default_output).resolve()
    single = output / "single_lora_frozen"
    cosine = output / "cosine_top2"
    selected = [single, cosine] if args.pair == "all" else [cosine if args.pair == "cosine" else single]
    for folder in selected:
        for protected in (ROOT / "results", args.data_dir.resolve(), args.base_model_dir.resolve()):
            if folder.is_relative_to(protected) or protected.is_relative_to(folder):
                parser.error(f"Keep training output separate from inputs and released results: {folder}")
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            parser.error(f"Choose a fresh output directory: {folder}")

    target = 0 if args.quick and args.fold is None else args.fold
    assets = ["--base-model-dir", str(args.base_model_dir.resolve()), "--device", args.device]
    if single in selected:
        from support.experiment_metaclass import main as train_single

        fold = [] if target is None else ["--test-envs", str(target)]
        quick = ["--debug", "--batch-size", "2", "--eval-batch-size", "2"] if args.quick else []
        train_single(["compare", "--data-dir", str(args.data_dir.resolve()), "--output-dir", str(single),
                      *assets, *fold, *quick])
    if cosine in selected:
        from support.run_officehome_frozen_head_submission import main as train_cosine

        train_cosine(["smoke" if args.quick else "run", "--test-env", "all" if target is None else str(target),
                      "--full-data-dir", str(args.data_dir.resolve()),
                      "--output-dir", str(cosine), *assets])


if __name__ == "__main__":
    main()
