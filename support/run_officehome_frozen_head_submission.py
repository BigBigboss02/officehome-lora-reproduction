"""Compare ordinary and hierarchical CE with top-2 cosine routing on OfficeHome."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

from .officehome_submission_reports import COSINE_RANK8_ARMS, DOMAINS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "runs" / "cosine_top2"
RECORDED = ROOT / "results" / "cosine_top2"
DEFAULT_FULL = ROOT / "datasets" / "OfficeHomeDataset_10072016"
BACKBONE_SHA256 = "1f16b1274ca25493b1f36225efe81d05f66a3f33c487acd1a07c5ba87920de6f"
FROZEN_HEAD_SHA256 = "0dd2f2180f9d1e302e74b353fd1631ea88e4fb4c76b489c88b7a7786a8915143"
KIND = "officehome_cosine_rank8_frozen_head_ablation_v1"
ARCHIVE_SPLITS = RECORDED / "provenance" / "splits"
DOMAIN_COUNTS = (2427, 4365, 4439, 4357)
PROMPT = "a photo of a {}."
SOURCES = (
    "train.py", "support/run_officehome_frozen_head_submission.py", "support/officehome_submission_models.py",
    "support/officehome_submission_training.py", "support/officehome_submission_reports.py",
    "support/data.py", "support/model.py", "support/model_clip_head.py",
    "support/experiment.py", "support/experiment_metaclass.py",
    "requirements.txt", "support/__init__.py",
)
REPORT_CORRECTION = (
    "Both arms use the same frozen OpenCLIP visual projection, pretrained logit scale "
    "and normalized text embeddings for the 65 OfficeHome class names. "
    "The fixed prompt is 'a photo of a {}.'. Preparing the classifier requires no fitting. "
    "Each arm starts from the archived ViT-B/16 and four rank-8 experts per adapted block. "
    "The top-2 token-wise cosine gate and adapters train on source images. Only the "
    "classification target differs between arms. Results describe seed 42."
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("dry-run", "smoke", "run"),
                        help="dry-run prints jobs, smoke checks short updates, run trains the selected queue")
    parser.add_argument("--test-env", choices=("all", "0", "1", "2", "3"), default="all",
                        help="Held-out domain: 0 Art, 1 Clipart, 2 Product, 3 Real-World, or all (default)")
    parser.add_argument("--resume", action="store_true", help="continue from the saved submission manifest")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--full-data-dir", type=Path, default=DEFAULT_FULL)
    parser.add_argument("--base-model-dir", type=Path, default=ROOT / "base_models")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args(argv)
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    return args


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@contextmanager
def exclusive_run(directory):
    """One writer per submission folder, with lock release on process exit."""
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".submission.lock"
    with lock.open("a+b") as stream:
        try:
            if sys.platform == "win32":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"A submission process is already using {directory}") from error
        yield


def archive_code(directory, source_hashes):
    provenance = directory / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        source = provenance / "source" / name
        source.parent.mkdir(parents=True, exist_ok=True)
        contents = (ROOT / name).read_bytes()
        if hashlib.sha256(contents).hexdigest() != source_hashes[name]:
            raise RuntimeError(f"Source file changed during preflight: {name}")
        source.write_bytes(contents)


def protected_path(directory):
    for protected in (ROOT / "results", ROOT / "datasets", ROOT / "base_models"):
        if directory == protected or directory in protected.parents or protected in directory.parents:
            raise ValueError(f"Choose a new output folder outside {protected}")


def fold_directory(directory, budget, method, target):
    return directory / budget / method / "seed_42" / f"TE{target}"


def settings_for(args, backbone, source_hashes, splits, head_hash):
    from .experiment_metaclass import META_CLASSES

    common = {
        "dataset": "OfficeHome", "base_model_dir": str(backbone),
        "backbone_sha256": BACKBONE_SHA256, "code_sha256": json_sha256(source_hashes),
        "device": args.device, "num_workers": args.num_workers,
        "seed": 42, "trial_seed": 0, "holdout_fraction": 0.2, "batch_size": 32,
        "eval_batch_size": 128, "save_freq": 50, "lr": 5e-5, "weight_decay": 0.0,
        "adapter_placement": "last_qkv", "budget": "full", "steps": 5001,
        "checkpoint_freq": 200, "data_dir": str(args.full_data_dir.resolve()),
        "meta_classes": {name: list(labels) for name, labels in META_CLASSES.items()},
        "prompt": PROMPT, "max_eval_batches": None,
        "frozen_head_source": "frozen_head.pth", "frozen_head_sha256": head_hash,
    }
    return [{**common, "class_names": split["class_names"], "split_metadata_sha256": json_sha256(split)}
            for split in splits]


def method_settings(base, method, smoke=False):
    top_k, smoothing = COSINE_RANK8_ARMS[method]
    settings = {**base, "method": method, "smoke": smoke, "adapter_ranks": [8] * 4,
                "top_k": top_k, "meta_smoothing": smoothing, "aux_weight": 0.01,
                "router_noise_std": 0.25, "renormalize_selected_weights": False}
    if smoke:
        settings.update(steps=4, checkpoint_freq=2, save_freq=1, batch_size=2, eval_batch_size=2, max_eval_batches=1)
    return settings


def verify_split(split, target, *, allow_subset=False):
    """Check the paper split, allowing smaller smoke datasets with the same class order."""
    archive = ARCHIVE_SPLITS / f"TE{target}.json"
    recorded = read_json(archive)
    counts = tuple(len(row["in_indices"]) + len(row["out_indices"]) for row in split["domains"].values())
    if split == recorded and counts == DOMAIN_COUNTS and len(split["class_names"]) == 65:
        return archive
    if (allow_subset and recorded is not None and split["class_names"] == recorded["class_names"]
            and counts != DOMAIN_COUNTS and all(count <= full for count, full in zip(counts, DOMAIN_COUNTS))):
        return None
    raise ValueError(f"Current OfficeHome dataset does not match the archived split for {DOMAINS[target]}: {archive}")


def verify_splits(args):
    from .data import OfficeHomeData

    splits, identifiers = [], []
    for target, name in enumerate(DOMAINS):
        data = OfficeHomeData(args.full_data_dir, target, trial_seed=0, holdout_fraction=0.2)
        split = data.split_metadata()
        archive = verify_split(split, target, allow_subset=args.command == "smoke")
        splits.append(split)
        identifiers.append({"target": target, "domain": name, "sha256": json_sha256(split),
                            "reference": str(archive.relative_to(ROOT)) if archive else None})
    return splits, identifiers


def prepare_head(path, backbone, class_names):
    """Install the exact saved fixed OpenCLIP tensors shared by the original folds."""
    import torch

    from .officehome_submission_models import classifier_state_sha256

    source = path if path.is_file() else RECORDED / "frozen_head.pth"
    saved = torch.load(source, map_location="cpu", weights_only=True)
    identity = {"kind": KIND, "backbone_sha256": BACKBONE_SHA256,
                "class_names": list(class_names), "prompt": PROMPT}
    head = saved["head_state"]
    digest = classifier_state_sha256(head)
    if saved["identity"] != identity or saved["sha256"] != digest or digest != FROZEN_HEAD_SHA256:
        raise ValueError(f"Frozen classifier provenance differs: {source}")
    if source != path:
        shutil.copyfile(source, path)
    return head, digest


def prepare_submission(args, directory, targets):
    import torch

    from .experiment import environment_metadata, save_json
    from .model import resolve_base_checkpoint

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select --device cpu to run on CPU.")
    backbone = resolve_base_checkpoint(args.base_model_dir)
    if file_sha256(backbone) != BACKBONE_SHA256:
        raise ValueError(f"The local weights do not match the archived LAION-2B ViT-B/16: {backbone}")
    path = directory / "submission_manifest.json"
    stored = read_json(path)
    if args.resume and not stored:
        raise FileNotFoundError(f"No submission manifest to resume in {directory}")
    if stored and stored["contract"]["kind"] != KIND:
        raise ValueError(f"Use a dedicated cosine ablation output folder: {directory}")

    splits, identifiers = verify_splits(args)
    class_names = splits[0]["class_names"]
    if any(split["class_names"] != class_names for split in splits):
        raise ValueError("OfficeHome class order differs across folds")
    head_path = directory / "frozen_head.pth"
    if stored and not head_path.is_file():
        raise FileNotFoundError(f"Restore the saved common classifier: {head_path}")
    head, head_hash = prepare_head(head_path, backbone, class_names)
    source_hashes = {name: file_sha256(ROOT / name) for name in SOURCES}
    resolved = settings_for(args, backbone, source_hashes, splits, head_hash)
    contract = {
        "kind": KIND, "format_version": 1,
        "resolved_fold_settings": resolved, "method_order": list(COSINE_RANK8_ARMS),
        "resolved_method_settings": {
            method: [method_settings(settings, method) for settings in resolved]
            for method in COSINE_RANK8_ARMS
        },
        "class_names": class_names, "split_identifiers": identifiers,
        "code_sha256": json_sha256(source_hashes), "source_sha256": source_hashes,
        "backbone": {"name": "laion/CLIP-ViT-B-16-laion2B-s34B-b88K", "path": str(backbone), "sha256": BACKBONE_SHA256},
        "classifier": {
            "construction": "pretrained OpenCLIP projection, text prototypes and logit scale",
            "scope": "one fixed classifier shared across all arms and folds",
            "prompt": PROMPT, "artifact": head_path.name, "sha256": head_hash,
        },
    }
    if stored:
        if stored["contract"] != contract:
            raise ValueError("The saved submission recipe, resources, or source code differs. Restore the archived inputs or use a fresh results folder.")
    else:
        archive_code(directory, source_hashes)
        for target, split in enumerate(splits):
            save_json(directory / "provenance" / "splits" / f"TE{target}.json", split)
        (directory / "report_correction.txt").write_text(REPORT_CORRECTION + "\n", encoding="utf-8")
        save_json(path, {"contract": contract})

    environment = environment_metadata(args.device)
    if args.device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        environment.update(gpu_memory_bytes=properties.total_memory,
                           gpu_compute_capability=[properties.major, properties.minor])
    stamp = datetime.now(timezone.utc)
    command = "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in [sys.executable, *sys.orig_argv[1:]])
    save_json(directory / "provenance" / "invocations" / f"{stamp:%Y%m%dT%H%M%S%fZ}.json", {
        "utc": stamp.isoformat(), "command_powershell": command, "working_directory": str(Path.cwd()),
        "environment": environment, "command": args.command, "resume": args.resume,
        "held_out_targets": list(targets),
    })
    return resolved, head


def planned_jobs(targets):
    return [(target, method) for target in targets for method in COSINE_RANK8_ARMS]


def run_queue(directory, resolved, head, targets, *, smoke):
    from .experiment import save_json
    from .officehome_submission_reports import write_cosine_ablation_bundle
    from .officehome_submission_training import SmokeInterruption, run_fold, validate_fold

    reports = {}
    jobs = planned_jobs(targets)
    if not smoke:
        # Keep verified results when a later invocation chooses another domain.
        for target, method in planned_jobs(range(len(DOMAINS))):
            fold = fold_directory(directory, "full", method, target)
            if target not in targets and (fold / "metrics.json").is_file():
                settings = method_settings(resolved[target], method)
                reports[target, method] = validate_fold(settings, fold, target, head)
    for target, method in jobs:
        settings = method_settings(resolved[target], method, smoke)
        fold = fold_directory(directory, "full", method, target)
        print(f"{method} TE{target} ({DOMAINS[target]})", flush=True)
        if smoke and not (fold / "latest.pth").exists() and not (fold / "metrics.json").exists():
            try:
                run_fold(settings, fold, target, head, smoke=True, interrupt_after=1)
            except SmokeInterruption:
                if not (fold / "latest.pth").is_file():
                    raise
        metrics = run_fold(settings, fold, target, head, smoke=smoke)
        expected_head = settings["frozen_head_sha256"]
        if not (metrics["initial_classifier_sha256"] == metrics["final_classifier_sha256"] == expected_head):
            raise ValueError(f"Classifier hash differs from the common frozen classifier: {fold}")
        reports[target, method] = metrics
        if not smoke and not metrics["reused_on_resume"]:
            write_cosine_ablation_bundle(directory, list(reports.values()))
    if smoke:
        save_json(directory / "smoke_checks.json", {
            "passed": True, "code_sha256": resolved[0]["code_sha256"],
            "backbone_sha256": BACKBONE_SHA256,
            "checks": [{"budget": m["budget"], "method": m["method"], "domain": m["domain"],
                        "provenance": m.get("smoke_checks"), "classifier_sha256": m.get("final_classifier_sha256")}
                       for m in reports.values()],
        })
        print(f"Verified smoke checks for {len(jobs)} jobs. Results: {directory}", flush=True)
    else:
        write_cosine_ablation_bundle(directory, list(reports.values()))
        print(f"Verified all {len(jobs)} selected jobs. Results: {directory}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    directory = args.output_dir.resolve()
    protected_path(directory)
    targets = tuple(range(len(DOMAINS))) if args.test_env == "all" else (int(args.test_env),)
    if args.command == "dry-run":
        jobs = planned_jobs(targets)
        print(f"{len(jobs)} training runs across {len(targets)} held-out domain(s)")
        for target, method in jobs:
            settings = method_settings({}, method)
            print(f"TE{target} {DOMAINS[target]:10s} {method:23s} "
                  f"ranks={settings['adapter_ranks']} top_k={settings['top_k']} alpha={settings['meta_smoothing']:.2f}")
        print(f"Output: {directory}")
        return
    with exclusive_run(directory):
        resolved, head = prepare_submission(args, directory, targets)
        smoke = args.command == "smoke"
        run_queue(directory / "smoke" if smoke else directory, resolved, head, targets, smoke=smoke)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command with --resume to continue.", file=sys.stderr)
        raise SystemExit(130) from None
