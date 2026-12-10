"""OfficeHome Setup B: paired ordinary CE and within-meta-class label smoothing.

Four CUSTOM functional meta-classes, not an official OfficeHome hierarchy:
  electronics_electrical (19): powered devices, appliances and their components.
  furniture_fixtures_decor (12): furnishings, building fixtures and decorations.
  stationery_tools (16): writing/office supplies and hand/power tools.
  household_personal (18): household utensils, containers and personal/leisure items.
The exact, case-sensitive membership is defined in META_CLASSES below. Borderline
items follow function: Kettle is electrical, Lamp_Shade is decor, Knives are
household utensils, and Scissors are tools. All 65 labels occur exactly once;
there are no singleton groups. Any future singleton uses ordinary CE.

For true y, distribute meta_smoothing ONLY over OTHER labels in y's group.
The true-label weight is 1-meta_smoothing; outside-group targets are zero.
meta_smoothing is unrelated to LoRA alpha; the existing scale-one rank-8 B adapter
and all original initialization/data/optimizer/selection procedures are reused.

Use train.py single-frozen to train both objectives under the paper protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import statistics
import time

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from . import experiment as original
from .data import DOMAIN_NAMES
from .experiment import (
    CHECKPOINT_VERSION, CHECKPOINT_FREQ, TRAIN_STEPS, _data, _model, checkpoint_architecture,
    environment_metadata, evaluate_model, load_checkpoint, restore_rng, rng_state,
    save_checkpoint, save_json, seed_everything, synchronize,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "runs" / "seed42" / "single_lora_frozen"
PAIR_KIND = "officehome_setup_b_meta_pair"
META_CLASSES = {
    "electronics_electrical": (
        "Alarm_Clock", "Batteries", "Calculator", "Computer", "Desk_Lamp", "Fan",
        "Kettle", "Keyboard", "Laptop", "Monitor", "Mouse", "Oven", "Printer",
        "Radio", "Refrigerator", "Speaker", "Telephone", "TV", "Webcam",
    ),
    "furniture_fixtures_decor": (
        "Bed", "Candles", "Chair", "Couch", "Curtains", "Exit_Sign", "File_Cabinet",
        "Flowers", "Lamp_Shade", "Shelf", "Sink", "Table",
    ),
    "stationery_tools": (
        "Calendar", "Clipboards", "Drill", "Eraser", "Folder", "Hammer", "Marker",
        "Notebook", "Paper_Clip", "Pen", "Pencil", "Postit_Notes", "Push_Pin",
        "Ruler", "Scissors", "Screwdriver",
    ),
    "household_personal": (
        "Backpack", "Bike", "Bottle", "Bucket", "Flipflops", "Fork", "Glasses",
        "Helmet", "Knives", "Mop", "Mug", "Pan", "Sneakers", "Soda", "Spoon",
        "ToothBrush", "Toys", "Trash_Can",
    ),
}
ARMS = ("without_smoothing", "with_smoothing")


def build_meta_class_ids(class_names, groups=META_CLASSES) -> list[int]:
    """Require exact coverage, preserving the data loader's original label indices."""
    if len(set(class_names)) != len(class_names):
        raise ValueError("Duplicate class names in classifier taxonomy")
    membership = {}
    for group_id, (name, members) in enumerate(groups.items()):
        if not members:
            raise ValueError(f"Empty meta-class: {name}")
        for member in members:
            if member in membership:
                raise ValueError(f"Duplicate class in meta-class mapping: {member}")
            membership[member] = group_id
    missing = sorted(set(class_names) - set(membership))
    extra = sorted(set(membership) - set(class_names))
    if missing or extra:
        raise ValueError(f"Meta-class mapping missing labels {missing}; unexpected/extra labels {extra}")
    return [membership[name] for name in class_names]


def meta_class_cross_entropy(logits, labels, meta_class_ids, meta_smoothing=0.2,
                             reduction="mean"):
    """Mean individual -log p of same-group alternatives, excluding the true y."""
    if not math.isfinite(meta_smoothing) or not 0 <= meta_smoothing <= 1:
        raise ValueError("meta_smoothing must be finite and in [0, 1]")
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be none, mean, or sum")
    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.shape[0]:
        raise ValueError("Expected logits [N,C] and labels [N]")
    group_ids = torch.as_tensor(meta_class_ids, device=logits.device, dtype=torch.long)
    if group_ids.ndim != 1 or group_ids.numel() != logits.shape[1]:
        raise ValueError("meta_class_ids must contain one group id per classifier label")
    log_probs = F.log_softmax(logits, dim=1)
    # Match original CE's NLL implementation and reductions at smoothing zero.
    if meta_smoothing == 0:
        return F.nll_loss(log_probs, labels, reduction=reduction)
    exact_nll = F.nll_loss(log_probs, labels, reduction="none")
    alternatives = group_ids[labels, None] == group_ids[None, :]
    alternatives.scatter_(1, labels[:, None], False)
    counts = alternatives.sum(dim=1)
    other_mean_nll = (-log_probs).masked_fill(~alternatives, 0).sum(dim=1) / counts.clamp_min(1)
    losses = torch.where(
        counts > 0,
        (1 - meta_smoothing) * exact_nll + meta_smoothing * other_mean_nll,
        exact_nll,
    )
    return losses if reduction == "none" else (losses.mean() if reduction == "mean" else losses.sum())


def run_loss_checks() -> dict:
    """Required deterministic hand, singleton and zero-smoothing preflight checks."""
    probs = torch.tensor([[0.6, 0.2, 0.1, 0.1]], dtype=torch.float64)
    logits = probs.log().requires_grad_()
    labels = torch.tensor([0])
    actual = meta_class_cross_entropy(logits, labels, [0, 0, 0, 1], 0.2)
    expected = -0.8 * math.log(0.6) - 0.1 * math.log(0.2) - 0.1 * math.log(0.1)
    torch.testing.assert_close(actual.detach(), torch.tensor(expected, dtype=torch.float64))
    singleton = torch.tensor([3])
    torch.testing.assert_close(
        meta_class_cross_entropy(logits, singleton, [0, 0, 0, 1], 0.2),
        F.cross_entropy(logits, singleton), rtol=0, atol=0,
    )
    zero = meta_class_cross_entropy(logits, labels, [0, 0, 0, 1], 0)
    ce = F.cross_entropy(logits, labels)
    torch.testing.assert_close(zero, ce, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(zero, logits)[0],
                               torch.autograd.grad(ce, logits)[0], rtol=0, atol=0)
    return {"hand_example_loss": actual.item(), "singleton_matches_ce": True,
            "zero_smoothing_matches_ce_and_gradient": True}


def initialization_fingerprint(model) -> str:
    digest = hashlib.sha256()
    for name, value in model.learned_state_dict().items():
        digest.update(name.encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def selected_checkpoint(snapshot):
    keys = (
        "format_version", "settings", "target", "architecture", "class_names", "domain_names",
        "split_metadata", "adapter_blocks", "learned_state", "updates_completed", "best_step",
        "best_source_accuracy", "last_validated_step",
    )
    return {key: snapshot[key] for key in keys}


def train_domain_metaclass(settings: dict, run_dir: Path, target: int, resume_checkpoint: Path | None = None) -> dict:
    """Train one frozen-head single-LoRA fold with the selected classification target."""
    if settings["configuration"] != "B" or settings["dataset"] != "OfficeHome":
        raise ValueError("Only OfficeHome single-adapter B is supported")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = run_dir / "metrics.json"
    if report_path.is_file():
        print(f"Keeping completed {run_dir}", flush=True)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("settings") != settings or report.get("target") != target:
            raise ValueError("Completed model recipe differs")
        return report
    device = torch.device(settings["device"])
    seed_everything(settings["seed"])
    data = _data(settings, target)
    split_metadata = data.split_metadata()
    from .run_officehome_frozen_head_submission import ARCHIVE_SPLITS, read_json

    if split_metadata != read_json(ARCHIVE_SPLITS / f"TE{target}.json"):
        raise ValueError("OfficeHome split differs from the paper's recorded fold")
    meta_ids = torch.tensor(build_meta_class_ids(data.class_names, settings["meta_classes"]),
                            dtype=torch.long, device=device)
    recovery = Path(resume_checkpoint) if resume_checkpoint else run_dir / "latest.pth"
    saved = load_checkpoint(recovery, weights_only=False) if recovery.is_file() else None
    if saved is not None and (saved["settings"] != settings or saved["target"] != target):
        raise ValueError(f"Saved recipe differs in {recovery}; resume the original recipe.")
    architecture = checkpoint_architecture(saved) if saved is not None else None
    model = _model(settings, len(data.class_names), architecture=architecture).to(device)
    if model.architecture["top_k"] is not None or model.architecture["ranks"] != [8]:
        raise ValueError("This comparison requires the single rank-8 Setup B architecture")
    initialization_sha256 = initialization_fingerprint(model)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=settings["lr"], weight_decay=settings["weight_decay"])
    best_path, latest_path = run_dir / "best.pth", run_dir / "latest.pth"
    completed, last_validated = 0, 0
    best_accuracy, best_step, best_state = -1.0, None, None
    training_seconds, compute_seconds = 0.0, 0.0
    last_record = None
    if saved is not None:
        if saved.get("initialization_sha256") != initialization_sha256:
            raise ValueError("Model initialization changed since the saved checkpoint")
        if saved["split_metadata"] != split_metadata:
            raise ValueError("Dataset membership or split changed since the saved checkpoint.")
        model.load_learned_state_dict(saved["learned_state"])
        optimizer.load_state_dict(saved["optimizer"])
        completed = saved["updates_completed"]
        best_accuracy, best_step = saved["best_source_accuracy"], saved["best_step"]
        last_validated = saved.get("last_validated_step", completed)
        best_state = saved.get("best_learned_state")
        if best_state is None and best_step is not None:
            # Format-1 checkpoints from the first supervised implementation.
            if best_step == completed:
                best_state = saved["learned_state"]
            else:
                original_best = recovery.parent / "best.pth"
                if not original_best.is_file():
                    raise FileNotFoundError("This older recovery checkpoint needs its matching best.pth beside it.")
                selected = load_checkpoint(original_best)
                if selected["settings"] != settings or selected["target"] != target or selected["updates_completed"] != best_step:
                    raise ValueError("Best checkpoint does not match the selected model in recovery metadata.")
                best_state = selected["learned_state"]
        training_seconds, compute_seconds = saved["training_seconds"], saved["compute_seconds"]
        last_record = saved.get("last_validation_record")
        restore_rng(saved["rng"])
        print(f"Resuming {run_dir}: {completed}/{settings['steps']} updates", flush=True)
    if not 0 <= last_validated <= completed <= settings["steps"]:
        raise ValueError("Invalid saved update/validation counters")
    save_json(run_dir / "split.json", split_metadata)
    # A restarted run can revisit work recorded after its durable checkpoint.
    history_path = run_dir / "history.jsonl"
    history = {}
    if history_path.exists():
        for line in history_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record["updates_completed"] <= last_validated:
                history[record["updates_completed"]] = record
    if last_record:
        history[last_record["updates_completed"]] = last_record

    def write_history():
        temporary = history_path.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(json.dumps(history[key]) + "\n" for key in sorted(history)), encoding="utf-8")
        temporary.replace(history_path)

    write_history()
    evaluate_kwargs = dict(
        device=device, num_classes=len(data.class_names), batch_size=settings["eval_batch_size"],
        num_workers=settings["num_workers"], max_batches=settings["max_eval_batches"],
    )
    parameter_count = sum(parameter.numel() for parameter in trainable)
    total_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model.train()

    def snapshot():
        return {
            "format_version": CHECKPOINT_VERSION, "environment": environment_metadata(settings["device"]),
            "settings": settings, "target": target,
            "initialization_sha256": initialization_sha256,
            "architecture": model.architecture,
            "class_names": list(data.class_names), "domain_names": list(data.domain_names),
            "split_metadata": split_metadata, "base_checkpoint_path": str(model.base_checkpoint_path),
            "adapter_blocks": list(model.adapter_blocks), "learned_state": model.learned_state_dict(),
            "optimizer": optimizer.state_dict(), "rng": rng_state(), "updates_completed": completed,
            "last_validated_step": last_validated, "best_source_accuracy": best_accuracy,
            "best_step": best_step, "best_learned_state": best_state,
            "last_validation_record": last_record,
            "training_seconds": training_seconds, "compute_seconds": compute_seconds,
        }

    def validate(losses=None):
        nonlocal best_accuracy, best_step, best_state, last_validated, last_record
        source_metrics = {
            str(domain): evaluate_model(model, data.val[domain],
                progress_desc=f"Validate {data.domain_names[domain]}", **evaluate_kwargs)
            for domain in data.source_domains
        }
        accuracy = statistics.mean(metric["accuracy"] for metric in source_metrics.values())
        improved = accuracy > best_accuracy
        if improved:
            best_accuracy, best_step = accuracy, completed
            best_state = model.learned_state_dict()
        last_validated = completed
        last_record = {
            "updates_completed": completed, "mean_source_validation_accuracy": accuracy,
            "source_validation": source_metrics,
            "mean_step_seconds": training_seconds / max(completed, 1),
            "mean_compute_seconds": compute_seconds / max(completed, 1),
            **(losses or {}),
        }
        saved = snapshot()
        # latest contains the selected state too, so two-file writes can be recovered.
        if improved:
            save_checkpoint(best_path, selected_checkpoint(saved))
        save_checkpoint(latest_path, saved)
        history[completed] = last_record
        write_history()
        return accuracy

    # A kill during validation leaves a durable update whose selection is pending.
    if completed > last_validated and (completed % settings["checkpoint_freq"] == 0 or completed == settings["steps"]):
        validate()
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    progress = tqdm(
        range(completed, settings["steps"]), total=settings["steps"], initial=completed,
        desc=f"{settings['arm']} B seed{settings['seed']} TE{target} {data.domain_names[target]}",
        unit="update", dynamic_ncols=True, mininterval=1, smoothing=0,
    )
    train_batches = iter(data.training_batches(
        batch_size=settings["batch_size"], seed=settings["seed"], start_step=completed,
        steps=settings["steps"], num_workers=settings["num_workers"],
    ))
    try:
        for step in progress:
            step_started = time.perf_counter()
            batches = next(train_batches)
            images = torch.cat([batch[0] for batch in batches]).to(device, non_blocking=True)
            labels = [batch[1].to(device, non_blocking=True) for batch in batches]
            synchronize(device)
            compute_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            logits_by_domain = logits.split([len(label) for label in labels])
            classification_loss = torch.stack([
                meta_class_cross_entropy(output, label, meta_ids, settings["meta_smoothing"])
                for output, label in zip(logits_by_domain, labels)
            ]).mean()
            with torch.no_grad():
                ordinary_ce = torch.stack([
                    F.cross_entropy(output, label) for output, label in zip(logits_by_domain, labels)
                ]).mean()
            auxiliary_loss = model.auxiliary_loss()
            loss = classification_loss + settings["aux_weight"] * auxiliary_loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite loss at update {step + 1}")
            loss.backward()
            optimizer.step()
            synchronize(device)
            compute_seconds += time.perf_counter() - compute_started
            training_seconds += time.perf_counter() - step_started
            completed = step + 1
            needs_validation = completed % settings["checkpoint_freq"] == 0 or completed == settings["steps"]
            if stop_requested or needs_validation or completed % settings.get("save_freq", 50) == 0:
                # Save BEFORE validation too: a long validation can be interrupted safely.
                save_checkpoint(latest_path, snapshot())
            progress.set_postfix(loss=f"{float(loss.detach()):.3f}", best=f"{best_accuracy:.3f}", refresh=False)
            if stop_requested:
                raise KeyboardInterrupt
            if needs_validation:
                progress.set_postfix_str("source validation", refresh=True)
                accuracy = validate({
                    "classification_loss": float(classification_loss.detach()),
                    "meta_training_loss": float(classification_loss.detach()),
                    "ordinary_training_cross_entropy": float(ordinary_ce),
                    "auxiliary_loss": float(auxiliary_loss.detach()), "total_loss": float(loss.detach()),
                })
                progress.set_postfix_str(f"source_val={accuracy:.3f}", refresh=False)
            if stop_requested:
                raise KeyboardInterrupt
    finally:
        progress.close()
        signal.signal(signal.SIGINT, previous_handler)
    if best_state is None:
        raise RuntimeError("No source-selected checkpoint available after training")
    # Reconstruct best.pth if a recovery file was copied alone or writes were interrupted.
    best_saved = snapshot()
    best_saved.update(learned_state=best_state, updates_completed=best_step)
    # The latest checkpoint holds optimizer and RNG state for resuming training.
    if not best_path.is_file() or load_checkpoint(best_path)["updates_completed"] != best_step:
        save_checkpoint(best_path, selected_checkpoint(best_saved))
    model.load_learned_state_dict(best_state)
    target_metrics = evaluate_model(model, data.test, routing=True, progress_desc="Final target test", **evaluate_kwargs)
    report = {
        "dataset": "OfficeHome",
        "arm": settings["arm"], "meta_smoothing": settings["meta_smoothing"],
        "settings": settings, "initialization_sha256": initialization_sha256,
        "split_metadata_sha256": hashlib.sha256(json.dumps(split_metadata, sort_keys=True).encode()).hexdigest(),
        "configuration": settings["configuration"], "architecture": model.architecture,
        "seed": settings["seed"], "target": target, "domain": data.domain_names[target],
        "class_names": list(data.class_names),
        "selection": "Highest equally averaged source validation accuracy; earlier checkpoint wins ties.",
        "best_step": best_step, "best_source_validation_accuracy": best_accuracy,
        "source_updates": settings["steps"], "trainable_parameters": parameter_count,
        "total_parameters": total_parameter_count, "adapter_blocks": list(model.adapter_blocks),
        "training_seconds_excluding_validation": training_seconds, "compute_seconds": compute_seconds,
        "mean_step_seconds": training_seconds / settings["steps"],
        "mean_compute_seconds": compute_seconds / settings["steps"],
        "timing_note": "Step time includes data loading/optimization; compute time excludes loading. Both exclude validation/checkpoint writes and synchronize CUDA.",
        "checkpoint": str(best_path.resolve()), "debug": settings["debug"],
        "short_run": settings["steps"] < TRAIN_STEPS,
        "test_partition": f"Held-out domain {100 * (1 - settings['holdout_fraction']):g}% in partition, following the inherited DomainBed protocol.",
        **target_metrics,
    }
    save_json(report_path, report)
    print(f"{settings['configuration']} seed{settings['seed']} {report['domain']}: accuracy={report['accuracy']:.4f}, CE={report['cross_entropy']:.4f}", flush=True)
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Synthetic loss checks only; no training")
    for command in ("inspect", "compare"):
        child = commands.add_parser(command, allow_abbrev=False)
        child.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "datasets" / "OfficeHomeDataset_10072016")
        child.add_argument("--base-model-dir", type=Path, default=PROJECT_ROOT / "base_models")
        child.add_argument("--test-envs", type=int, choices=range(len(DOMAIN_NAMES)), nargs="+",
                           default=list(range(len(DOMAIN_NAMES))))
        child.add_argument("--batch-size", type=int, default=32)
        child.add_argument("--eval-batch-size", type=int, default=128)
        child.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        child.add_argument("--debug", action="store_true")
        child.add_argument("--output-dir", type=Path)
        if command == "compare":
            child.add_argument("--resume", type=Path, help="Resume the paired experiment's root folder")
    return parser


def resolve_pair_settings(args, parser):
    from .run_officehome_frozen_head_submission import FROZEN_HEAD_SHA256, protected_path

    if getattr(args, "resume", None) is not None:
        root = args.resume.expanduser().resolve(strict=True)
        protected_path(root)
        manifest = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
        if manifest.get("kind") != PAIR_KIND or manifest.get("format_version") != CHECKPOINT_VERSION:
            parser.error("Resume requires this script's paired OfficeHome root folder")
        settings = manifest["settings"]
    else:
        if min(args.batch_size, args.eval_batch_size) < 1 or len(set(args.test_envs)) != len(args.test_envs):
            parser.error("Use positive batch sizes and distinct folds.")
        default_output = OUTPUT_ROOT if not args.debug else PROJECT_ROOT / "runs" / "quick" / "single_lora_frozen"
        root = (args.output_dir or default_output).expanduser().resolve()
        protected_path(root)
        settings = {
            "dataset": "OfficeHome", "configurations": ["B"], "seeds": [42], "test_envs": args.test_envs,
            "data_dir": str(args.data_dir.expanduser().resolve()),
            "base_model_dir": str(args.base_model_dir.expanduser().resolve()),
            "adapter_placement": "last_qkv", "steps": 2 if args.debug else TRAIN_STEPS,
            "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
            "checkpoint_freq": 1 if args.debug else CHECKPOINT_FREQ, "save_freq": 50,
            "lr": 5e-5, "weight_decay": 0.0, "aux_weight": 0.01,
            "holdout_fraction": 0.2, "trial_seed": 0, "num_workers": 0,
            "device": args.device, "max_eval_batches": 1 if args.debug else None, "debug": args.debug,
            "frozen_head_sha256": FROZEN_HEAD_SHA256, "meta_smoothing": 0.2,
            "meta_classes": {name: list(members) for name, members in META_CLASSES.items()},
        }
    if settings.get("frozen_head_sha256") != FROZEN_HEAD_SHA256:
        parser.error("This experiment requires the paper's frozen OpenCLIP classifier.")
    data = _data(settings, settings["test_envs"][0])
    ids = build_meta_class_ids(data.class_names, settings["meta_classes"])
    if len(settings["meta_classes"]) != 4:
        parser.error("Exactly four OfficeHome meta-classes are required")
    class_to_idx = dict(zip(data.class_names, range(len(data.class_names))))
    if "class_to_idx" in settings and settings["class_to_idx"] != class_to_idx:
        parser.error("Class indices changed since this paired experiment was saved")
    settings.update(class_to_idx=class_to_idx, meta_class_ids=ids)
    return settings, root, data


def arm_recipe(settings, arm):
    return {**settings, "arm": arm,
            "meta_smoothing": 0.0 if arm == "without_smoothing" else settings["meta_smoothing"],
            "classification_objective": "ordinary_ce" if arm == "without_smoothing" else "within_meta_class_label_smoothing"}


def summarize_pair(reports, settings):
    arms = {arm: original.summarize([row for row in reports if row["arm"] == arm],
                                  arm_recipe(settings, arm)) for arm in ARMS}
    paired = []
    for seed in settings["seeds"]:
        per_domain = []
        for target in settings["test_envs"]:
            base, smooth = (next(row for row in reports if row["arm"] == arm and
                                row["seed"] == seed and row["target"] == target) for arm in ARMS)
            if base["initialization_sha256"] != smooth["initialization_sha256"]:
                raise ValueError("Paired initialization differs; this is not a matched loss comparison")
            if base["split_metadata_sha256"] != smooth["split_metadata_sha256"]:
                raise ValueError("Paired dataset splits differ")
            per_domain.append({"domain": base["domain"],
                               "accuracy_difference_pp": 100 * (smooth["accuracy"] - base["accuracy"]),
                               "ordinary_ce_difference": smooth["cross_entropy"] - base["cross_entropy"]})
        paired.append({"seed": seed, "domains": per_domain,
                       "mean_accuracy_difference_pp": statistics.mean(row["accuracy_difference_pp"] for row in per_domain),
                       "mean_ordinary_ce_difference": statistics.mean(row["ordinary_ce_difference"] for row in per_domain)})
    return {"kind": PAIR_KIND, "settings": settings, "arms": arms,
            "paired_with_minus_without_smoothing": paired,
            "mean_accuracy_difference_pp": statistics.mean(row["mean_accuracy_difference_pp"] for row in paired),
            "note": "Accuracy and evaluation CE always use original exact labels; training objectives are logged separately."}


def run_pair(settings, root):
    if settings["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu only for a small functional check")
    for arm in ARMS:
        recipe = arm_recipe(settings, arm)
        manifest = root / arm / "experiment.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8"))["settings"] != recipe:
                raise ValueError(f"Saved arm recipe differs: {manifest}")
        else:
            save_json(manifest, {"format_version": CHECKPOINT_VERSION, "settings": recipe,
                                 "environment": environment_metadata(settings["device"])})
    jobs = [(arm, seed, target) for arm in ARMS for seed in settings["seeds"] for target in settings["test_envs"]]
    reports = []
    pending = []
    for arm, seed, target in jobs:
        directory = root / arm / "B" / f"seed_{seed}" / f"TE{target}"
        metric_path = directory / "metrics.json"
        if metric_path.exists():
            report = json.loads(metric_path.read_text(encoding="utf-8"))
            child = {key: value for key, value in arm_recipe(settings, arm).items()
                     if key not in {"configurations", "seeds", "test_envs"}}
            child.update(configuration="B", seed=seed)
            if report.get("settings") != child or report.get("target") != target:
                raise ValueError(f"Saved completed model recipe differs: {metric_path}")
            reports.append(report)
        else:
            pending.append((arm, seed, target, directory))
    for arm, seed, target, directory in tqdm(pending, total=len(jobs), initial=len(reports),
            desc="OfficeHome B: CE vs meta smoothing", unit="model", dynamic_ncols=True, smoothing=0):
        child = {key: value for key, value in arm_recipe(settings, arm).items()
                 if key not in {"configurations", "seeds", "test_envs"}}
        child.update(configuration="B", seed=seed)
        reports.append(train_domain_metaclass(child, directory, target))
        completed_arm = [row for row in reports if row["arm"] == arm]
        if len(completed_arm) == len(settings["seeds"]) * len(settings["test_envs"]):
            save_json(root / arm / "summary.json", original.summarize(completed_arm, arm_recipe(settings, arm)))
    summary = summarize_pair(reports, settings)
    save_json(root / "summary.json", summary)
    for arm in ARMS:
        accuracy = summary["arms"][arm]["configurations"]["B"]["accuracy_across_seed_domain_means"]["mean"]
        print(f"{arm}: mean held-out exact-label accuracy {100 * accuracy:.2f}%", flush=True)
    print(f"Paired smoothed-minus-control: {summary['mean_accuracy_difference_pp']:+.2f} percentage points", flush=True)
    print(f"Results: {root}", flush=True)
    return summary


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    checks = run_loss_checks()
    if args.command == "check":
        print(json.dumps(checks, indent=2))
        return
    settings, root, data = resolve_pair_settings(args, parser)
    if args.command == "inspect":
        print(json.dumps({"settings": settings, "domain_indices": dict(enumerate(data.domain_names)),
                          "group_sizes": {key: len(value) for key, value in settings["meta_classes"].items()},
                          "singleton_groups": [key for key, value in settings["meta_classes"].items() if len(value) == 1],
                          "planned_models": 2 * len(settings["seeds"]) * len(settings["test_envs"]),
                          "run_dir": str(root), "loss_checks": checks}, indent=2))
        return
    if args.resume is None:
        if root.exists() and any(root.iterdir()):
            parser.error(f"Output directory already contains files: {root}. Use --resume or a new --output-dir")
        save_json(root / "experiment.json", {"format_version": CHECKPOINT_VERSION, "kind": PAIR_KIND,
                   "settings": settings, "environment": environment_metadata(settings["device"]),
                   "loss_checks": checks})
        save_json(root / "meta_classes.json", {"meta_classes": settings["meta_classes"],
                   "class_to_idx": settings["class_to_idx"], "meta_class_ids": settings["meta_class_ids"],
                   "meta_smoothing": settings["meta_smoothing"], "control_meta_smoothing": 0.0,
                   "taxonomy": "Custom four-group functional taxonomy documented in support/experiment_metaclass.py"})
    try:
        run_pair(settings, root)
    except KeyboardInterrupt:
        print(f'\nTraining interrupted. Resume with:\npython -m support.experiment_metaclass compare --resume "{root}"', flush=True)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
