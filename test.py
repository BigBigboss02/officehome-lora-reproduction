"""Evaluate the four matched paper conditions on the held-out OfficeHome images."""

import argparse
from base64 import b64encode
from functools import partial
from html import escape
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
import webbrowser

from torchvision.transforms.functional import to_pil_image

from support.data import CLIP_MEAN, CLIP_STD
from support.experiment import evaluate_checkpoint, save_json

ROOT = Path(__file__).resolve().parent
METHOD_LABELS = {
    "single_frozen_ce": "Single LoRA, CE",
    "single_frozen_hierarchy": "Single LoRA, hierarchical CE",
    "cosine_top2_ce": "Cosine top-2, CE",
    "cosine_top2_hierarchy": "Cosine top-2, hierarchical CE",
}


def collect_preview(previews, method, domain, class_names, images, labels, predictions):
    count = min(6, len(images))
    mean = images.new_tensor(CLIP_MEAN).view(3, 1, 1)
    std = images.new_tensor(CLIP_STD).view(3, 1, 1)
    display_images = (images[:count] * std + mean).clamp(0, 1)
    previews[method, domain] = [
        (to_pil_image(image), class_names[label], class_names[prediction])
        for image, label, prediction in zip(display_images, labels[:count].tolist(), predictions[:count].tolist())
    ]


def show_previews(path, previews):
    sections = []
    for (method, domain), examples in previews.items():
        cards = []
        for image, actual, predicted in examples:
            with BytesIO() as buffer:
                image.save(buffer, format="JPEG", quality=90)
                source = b64encode(buffer.getvalue()).decode("ascii")
            cards.append(
                f'<figure><img src="data:image/jpeg;base64,{source}" alt="{escape(actual)}" '
                f'width="{image.width}" height="{image.height}" loading="lazy">'
                f'<figcaption>True <strong>{escape(actual)}</strong><br>'
                f'Predicted <strong>{escape(predicted)}</strong></figcaption></figure>'
            )
        title = f"{METHOD_LABELS[method]} · {domain.replace('_', '-')}"
        expanded = "" if sections else " open"
        sections.append(f'<details name="folds"{expanded}><summary>{escape(title)}</summary>'
                        f'<div class="samples">{"".join(cards)}</div></details>')

    path.write_text(
        """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OfficeHome test predictions</title>
<style>
body { margin: 0; background: #f5f6f8; color: #172235; font: 1rem/1.5 system-ui, sans-serif; }
main { max-width: 52rem; margin: 0 auto; padding: 1rem; }
details { background: white; border: 1px solid #cfd6e1; border-radius: .5rem; margin-bottom: .5rem; }
summary { cursor: pointer; font-weight: 600; padding: .7rem 1rem; }
.samples { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 13rem), 1fr)); gap: 1rem; padding: 1rem; }
figure { margin: 0; }
img { display: block; width: 100%; height: auto; border-radius: .25rem; }
figcaption { margin-top: .35rem; }
</style>
<main><h1>OfficeHome test predictions</h1>
""" + "\n".join(sections) + "\n</main>\n</html>\n",
        encoding="utf-8",
    )
    print(f"Image gallery saved to {path}", flush=True)
    try:
        opened = webbrowser.open_new_tab(path.resolve().as_uri())
    except (OSError, webbrowser.Error):
        opened = False
    if not opened:
        print("Open the gallery file in a browser to view the test images.")


def evaluate_single(args, targets, preview=None):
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
            report = evaluate_checkpoint(
                options, expected_settings=settings, expected_target=target,
                preview=partial(preview, method) if preview is not None else None,
            )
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
    parser.add_argument("--no-visualization", action="store_true", help="Skip the test image gallery.")
    args = parser.parse_args()
    if args.max_eval_batches is not None and args.max_eval_batches < 1:
        parser.error("--max-eval-batches must be positive")
    if args.output_dir.resolve().is_relative_to(args.results_dir.resolve()):
        parser.error("Choose an evaluation output directory outside the saved results.")
    targets = list(range(4)) if args.fold is None else [args.fold]
    previews = {}
    preview = None if args.no_visualization else partial(collect_preview, previews)
    rows = evaluate_single(args, targets, preview) if args.pair in ("all", "single-frozen") else []
    if args.pair in ("all", "cosine"):
        from support.test_frozen import evaluate_frozen

        rows.extend(evaluate_frozen(args.results_dir / "cosine_top2", args.data_dir, args.base_model_dir,
                                    args.device, targets=targets, max_eval_batches=args.max_eval_batches,
                                    preview=preview))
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
    if previews:
        show_previews(args.output_dir / "predictions.html", previews)


if __name__ == "__main__":
    main()
