"""Evaluate selected cosine top-2 checkpoints on their held-out OfficeHome folds."""

from pathlib import Path

import torch

from .experiment import TRAIN_STEPS, _data, environment_metadata, evaluate_model
from .model import resolve_base_checkpoint
from .officehome_submission_models import build_model, head_sha256
from .officehome_submission_reports import COSINE_RANK8_ARMS
from .officehome_submission_training import _fold_identity, _verify_identity
from .run_officehome_frozen_head_submission import (
    BACKBONE_SHA256, file_sha256, fold_directory, prepare_head, read_json,
)


def evaluate_frozen(results_dir, data_dir, base_model_dir, device, targets=(0, 1, 2, 3),
                    num_workers=0, max_eval_batches=None):
    """Use local resources and verify the original split, backbone, readout and adapter identities."""
    directory = Path(results_dir)
    backbone = resolve_base_checkpoint(base_model_dir)
    if file_sha256(backbone) != BACKBONE_SHA256:
        raise ValueError(f"Wrong OpenCLIP backbone: {backbone}")
    device = torch.device(device)
    results = read_json(directory / "submission_results.json")
    if results is None:
        raise FileNotFoundError(directory / "submission_results.json")
    receipts = {(r["method"], r["target"]): r for r in results["fold_results"]}
    head_file = directory / "frozen_head.pth"
    if not head_file.is_file():
        raise FileNotFoundError(head_file)
    for target in targets:
        for method in COSINE_RANK8_ARMS:
            receipt = receipts[method, target]
            original = receipt["settings"]
            checkpoint = fold_directory(directory, "full", method, target) / "best.pth"
            if file_sha256(checkpoint) != receipt["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint differs from the recorded result: {checkpoint}")
            selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
            settings = {**original, "data_dir": str(data_dir), "base_model_dir": str(backbone)}
            data = _data(settings, target)
            identity = _fold_identity(original, data, target)
            _verify_identity(selected, identity, checkpoint)
            if identity["method"] != method or identity["backbone_sha256"] != BACKBONE_SHA256:
                raise ValueError(f"Unexpected method or pretrained backbone in {checkpoint}")
            head, digest = prepare_head(head_file, backbone, data.class_names)
            if digest != selected["classifier_sha256"]:
                raise ValueError(f"Classifier differs from selected checkpoint: {checkpoint}")
            model = build_model(settings, data, head)
            model.load_learned_state_dict(selected["learned_state"])
            if head_sha256(model) != digest:
                raise ValueError(f"Selected checkpoint changed the frozen classifier: {checkpoint}")
            metrics = evaluate_model(
                model.to(device), data.test, device, len(data.class_names),
                batch_size=settings["eval_batch_size"], num_workers=num_workers,
                max_batches=max_eval_batches, routing=True, progress_desc=f"{method} {identity['domain']}",
            )
            yield {
                "method": method, **metrics, "checkpoint": str(checkpoint.resolve()), "configuration": "C",
                "dataset": settings["dataset"], "architecture": model.architecture, "seed": settings["seed"],
                "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()
                                            if parameter.requires_grad),
                "target": target, "domain": identity["domain"], "class_names": list(data.class_names),
                "split": "test", "checkpoint_updates": selected["selected_step"], "debug": settings["smoke"],
                "short_run": settings["steps"] < TRAIN_STEPS, "planned_training_updates": settings["steps"],
                "environment": environment_metadata(device.type),
            }
            del model
