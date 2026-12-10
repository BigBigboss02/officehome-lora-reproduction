"""Shared training and evaluation utilities for the OfficeHome ablation."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import platform
import random
import statistics
import sys

import numpy as np
import timm
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import DOMAIN_NAMES, OfficeHomeData
from .model import CONFIGURATIONS, create_model


CHECKPOINT_VERSION = 1
TRAIN_STEPS = 5001
CHECKPOINT_FREQ = 200


def environment_metadata(device: str) -> dict:
    return {
        "python": sys.version.split()[0], "torch": torch.__version__, "timm": timm.__version__,
        "platform": platform.platform(), "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else platform.processor() or "CPU",
        "cuda_runtime": torch.version.cuda,
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(path: Path, value: dict) -> None:
    """Replace reports atomically so interruption cannot leave truncated JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, *, weights_only: bool = True) -> dict:
    """Use the restricted loader for selected checkpoints and reports."""
    saved = torch.load(path, map_location="cpu", weights_only=weights_only)
    if saved.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint format; use a checkpoint from this experiment.")
    return saved


def checkpoint_architecture(saved: dict) -> dict:
    return saved["architecture"]


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    num_classes: int,
    batch_size: int = 128,
    num_workers: int = 0,
    max_batches: int | None = None,
    routing: bool = False,
    progress_desc: str | None = None,
    *,
    preview=None,
) -> dict:
    """Evaluate in class order with true labels on confusion matrix rows.

    An optional preview receives the first batch's images, labels, and predictions.
    """
    was_training = model.training
    model.eval()
    model.reset_routing_stats(enabled=routing)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(0),
    )
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    loss_sum = 0.0
    count = 0
    batches = tqdm(loader, total=min(len(loader), max_batches or len(loader)),
                   desc=progress_desc, unit="batch", leave=False, dynamic_ncols=True,
                   disable=progress_desc is None)
    for index, (images, labels) in enumerate(batches):
        if max_batches is not None and index >= max_batches:
            break
        sample = (images, labels) if preview is not None and index == 0 else None
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
        predicted = logits.argmax(dim=1)
        bins = labels * num_classes + predicted
        confusion += torch.bincount(bins.cpu(), minlength=num_classes**2).reshape(num_classes, num_classes)
        count += labels.numel()
        if sample is not None:
            preview(*sample, predicted)
    if count == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    result = {
        "accuracy": float(confusion.diag().sum()) / count,
        "cross_entropy": loss_sum / count,
        "num_examples": count,
        "dataset_size": len(dataset),
        "partial_evaluation": count < len(dataset),
        "confusion_matrix": confusion.tolist(),
    }
    if routing:
        result["routing"] = model.routing_stats()
    model.reset_routing_stats(enabled=False)
    model.train(was_training)
    return result


def _data(settings: dict, target: int) -> OfficeHomeData:
    return OfficeHomeData(
        settings["data_dir"], target=target,
        trial_seed=settings["trial_seed"], holdout_fraction=settings["holdout_fraction"],
    )


def _model(settings: dict, num_classes: int, architecture: dict | None = None):
    from .model_clip_head import FrozenCLIPHead
    from .officehome_submission_models import head_sha256
    from .run_officehome_frozen_head_submission import BACKBONE_SHA256, RECORDED, file_sha256, prepare_head

    model = create_model(
        configuration=settings["configuration"], base_model_dir=settings["base_model_dir"],
        adapter_placement=settings["adapter_placement"], num_classes=num_classes,
        architecture=architecture,
    )
    if file_sha256(model.base_checkpoint_path) != BACKBONE_SHA256:
        raise ValueError("Pretrained backbone differs from the recorded paper experiment")
    names = sorted(settings["class_to_idx"], key=settings["class_to_idx"].get)
    state, digest = prepare_head(RECORDED / "frozen_head.pth", model.base_checkpoint_path, names)
    model.head = FrozenCLIPHead(**state)
    model.head.load_state_dict(state, strict=True)
    if head_sha256(model) != digest or digest != settings["frozen_head_sha256"]:
        raise ValueError("Frozen classifier differs from the recorded paper experiment")
    return model


def _mean_std(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else None}


def summarize(reports: list[dict], settings: dict) -> dict:
    """Summarize fold scores within each seed and accuracy across seeds."""
    configurations = settings["configurations"]
    seeds = settings["seeds"]
    all_domains = set(settings["test_envs"]) == set(range(len(DOMAIN_NAMES)))
    results = {}
    for configuration in configurations:
        per_seed = []
        for seed in seeds:
            selected = [report for report in reports if report["configuration"] == configuration and report["seed"] == seed]
            per_seed.append({
                "seed": seed,
                "mean_accuracy": statistics.mean(report["accuracy"] for report in selected),
                "mean_cross_entropy": statistics.mean(report["cross_entropy"] for report in selected),
                "domains": {report["domain"]: report["accuracy"] for report in selected},
            })
        selected = [report for report in reports if report["configuration"] == configuration]
        architectures = [report.get("architecture", CONFIGURATIONS[configuration]) for report in selected]
        if any(recipe != architectures[0] for recipe in architectures[1:]):
            raise ValueError(f"Configuration {configuration} has inconsistent architectures across its saved models.")
        results[configuration] = {
            "architecture": architectures[0],
            "per_seed": per_seed,
            "accuracy_across_seed_domain_means": _mean_std([item["mean_accuracy"] for item in per_seed]),
            "per_domain_accuracy_across_seeds": {
                domain: _mean_std([report["accuracy"] for report in selected if report["domain"] == domain])
                for domain in sorted({report["domain"] for report in selected})
            },
            "trainable_parameters": sorted({report["trainable_parameters"] for report in selected}),
        }
        # Testing saved models does not run optimizer updates or measure training.
        for timing in ("mean_step_seconds", "mean_compute_seconds"):
            if all(timing in report for report in selected):
                results[configuration][timing] = statistics.mean(report[timing] for report in selected)
    return {
        "dataset": "OfficeHome",
        "environment": environment_metadata(settings["device"]),
        "accuracy_unit": "fraction",
        "standard_deviation": "Sample standard deviation (ddof=1) across seed-wise equally averaged held-out-domain accuracies; null for one seed.",
        "configurations": results,
        "domains": reports,
        "debug": settings["debug"],
        "short_run": settings["steps"] < TRAIN_STEPS,
        "partial_evaluation": any(report["partial_evaluation"] for report in reports),
        "all_four_domains": all_domains,
        "all_domains": all_domains,
        "complete_requested_comparison": all_domains and not settings["debug"] and settings["max_eval_batches"] is None and settings["steps"] >= TRAIN_STEPS,
    }


def evaluate_checkpoint(args: argparse.Namespace, *, expected_settings: dict | None = None,
                        expected_target: int | None = None, preview=None) -> dict:
    checkpoint_path = args.checkpoint.expanduser().resolve(strict=True)
    saved = load_checkpoint(checkpoint_path)
    if expected_settings is not None and saved["settings"] != expected_settings:
        raise ValueError(f"Checkpoint recipe does not match the experiment manifest: {checkpoint_path}")
    if expected_target is not None and saved["target"] != expected_target:
        raise ValueError(f"Checkpoint held-out domain does not match the experiment manifest: {checkpoint_path}")
    settings = saved["settings"].copy()
    settings["device"] = args.device
    if args.data_dir is not None:
        settings["data_dir"] = str(args.data_dir.expanduser().resolve())
    if args.base_model_dir is not None:
        settings["base_model_dir"] = str(args.base_model_dir.expanduser().resolve())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu.")
    data = _data(settings, saved["target"])
    if data.split_metadata() != saved["split_metadata"]:
        raise ValueError("Dataset membership or split differs from the checkpoint.")
    model = _model(settings, len(data.class_names), architecture=checkpoint_architecture(saved)).to(args.device)
    model.load_learned_state_dict(saved["learned_state"])
    model.eval()
    domain = data.domain_names[saved["target"]]
    report = evaluate_model(
        model, data.test, torch.device(args.device), len(data.class_names),
        batch_size=args.eval_batch_size, num_workers=args.num_workers,
        max_batches=args.max_eval_batches, routing=True,
        progress_desc=f"Test {settings['configuration']} TE{saved['target']} {domain}",
        preview=partial(preview, domain, data.class_names) if preview is not None else None,
    )
    report.update({
        "checkpoint": str(checkpoint_path), "configuration": settings["configuration"],
        "dataset": "OfficeHome",
        "architecture": model.architecture,
        "seed": settings["seed"],
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "target": saved["target"], "domain": domain,
        "class_names": list(data.class_names), "split": "test",
        "checkpoint_updates": saved["updates_completed"],
        "debug": settings["debug"], "short_run": settings["steps"] < TRAIN_STEPS,
        "planned_training_updates": settings["steps"],
        "environment": environment_metadata(args.device),
    })
    output = args.output or checkpoint_path.with_name("evaluation_test.json")
    save_json(output, report)
    print(f"Accuracy={report['accuracy']:.4f}; CE={report['cross_entropy']:.4f}; report={output}")
    return report
