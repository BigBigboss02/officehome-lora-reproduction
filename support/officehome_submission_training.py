"""Per-fold training and verification for the frozen-head OfficeHome submission."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import signal
import statistics
import time

import torch
from tqdm.auto import tqdm

from experiment import (
    _data, environment_metadata, evaluate_model, restore_rng, rng_state,
    save_checkpoint, save_json, seed_everything, synchronize,
)
from experiment_metaclass import build_meta_class_ids
from support.officehome_submission_models import (
    HIERARCHY_METHODS, build_model, classifier_state_sha256, head_sha256,
    make_optimizer, update,
    verify_frozen_classifier,
)


KIND = "officehome_submission_frozen_head_v1"
FORMAT_VERSION = 1


class SmokeInterruption(RuntimeError):
    """A simulated interruption after a completed, saved optimizer update."""


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _settings(settings, smoke):
    return {**settings, "smoke": smoke, "max_eval_batches": 1 if smoke else None}


def _json_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fold_identity(settings, data, target):
    split = data.split_metadata()
    if target in data.source_domains or target in data.train or target in data.val:
        raise ValueError("Held-out domain is present in the source splits")
    if len(data.class_names) != 65 or len(data.source_domains) != 3:
        raise ValueError("The submission requires all 65 OfficeHome classes and three source domains")
    expected = settings.get("class_names")
    if expected is not None and list(expected) != data.class_names:
        raise ValueError("The loader's class order differs from the submission manifest")
    split_hash = _json_hash(split)
    if settings.get("split_metadata_sha256", split_hash) != split_hash:
        raise ValueError("Current split differs from the split declared in the submission manifest")
    return {
        "kind": KIND, "format_version": FORMAT_VERSION, "settings": settings,
        "method": settings["method"], "budget": settings["budget"], "target": target,
        "domain": data.domain_names[target], "class_names": data.class_names,
        "source_domains": list(data.source_domains), "split_metadata_sha256": split_hash,
        "backbone_sha256": settings["backbone_sha256"],
    }


def _verify_identity(payload, identity, path):
    for key, expected in identity.items():
        if payload.get(key) != expected:
            raise ValueError(f"{path} has different submission provenance for {key}")


def _load(path, *, optimizer=False):
    if not path.is_file():
        raise FileNotFoundError(f"Missing submission artifact {path}")
    return torch.load(path, map_location="cpu", weights_only=not optimizer)


def _artifact_hash(path, expected):
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"Missing or changed submission artifact {path}")


def _expected_updates(settings):
    # Retain the original checkpoint keys. All top-2 updates use Phase B.
    return {"A": 0, "B": settings["steps"]}


def _state_keys(optimizer_groups):
    return {name for group in optimizer_groups.values() for name in group}


def _verify_learned_state(state, groups, method):
    keys = _state_keys(groups)
    if set(state) != keys:
        raise ValueError("Checkpoint learned state differs from its optimizer membership")
    head_names = {"head.weight", "head.bias"}
    if head_names & keys or "classifier" in groups:
        raise ValueError("An adapter checkpoint records final classifier parameters as trainable")


def _verify_completed(directory, identity, *, frozen_head_hash=None):
    path = directory / "metrics.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    _verify_identity(report, identity, path)
    settings = identity["settings"]
    method = identity["method"]
    if report.get("completed") is not True or report.get("smoke") != settings["smoke"]:
        raise ValueError(f"Incomplete or invalid submission receipt {path}")
    if report.get("partial_evaluation") and not settings["smoke"]:
        raise ValueError(f"Full submission fold has partial evaluation in {path}")
    if not math.isfinite(report["cross_entropy"]) or not 0 <= report["accuracy"] <= 1:
        raise ValueError(f"Invalid accuracy or cross-entropy in {path}")
    counts = _expected_updates(settings)
    if (report["source_updates"], report["router_only_updates"], report["total_optimizer_updates"]) != (
        counts["B"], counts["A"], sum(counts.values())
    ):
        raise ValueError(f"Wrong update budget in {path}")
    split_path = directory / "split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if _json_hash(split) != identity["split_metadata_sha256"]:
        raise ValueError(f"Saved split differs in {split_path}")
    config_path = directory / "effective_configuration.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _verify_identity(config, identity, config_path)
    for key in ("architecture", "optimizer_groups", "initial_classifier_sha256"):
        if config[key] != report[key]:
            raise ValueError(f"Effective configuration disagrees with {path} for {key}")
    if config["planned_updates"] != counts:
        raise ValueError(f"Effective update budget differs in {config_path}")
    best_path = directory / "best.pth"
    latest_path = directory / "latest.pth"
    _artifact_hash(best_path, report["checkpoint_sha256"])
    _artifact_hash(latest_path, report["resume_state_sha256"])
    selected = _load(best_path)
    _verify_identity(selected, identity, best_path)
    if selected["selected_step"] != report["best_step"] or selected["optimizer_groups"] != report["optimizer_groups"]:
        raise ValueError(f"The selected checkpoint disagrees with {path}")
    _verify_learned_state(selected["learned_state"], selected["optimizer_groups"], method)
    if (selected["initial_classifier_sha256"] != report["initial_classifier_sha256"]
            or selected["classifier_sha256"] != report["final_classifier_sha256"]):
        raise ValueError(f"Classifier provenance differs in {best_path}")
    recovered = _load(latest_path, optimizer=True)
    _verify_identity(recovered, identity, latest_path)
    progress = recovered["progress"]
    _check_progress(progress, counts)
    if ((progress["a_completed"], progress["b_completed"], progress["last_validated"])
            != (counts["A"], counts["B"], counts["B"])
            or progress["best_step"] != selected["selected_step"]
            or progress["best_accuracy"] != report["best_source_validation_accuracy"]):
        raise ValueError(f"The durable training state disagrees with {path}")
    _verify_optimizer_state(recovered, config["optimizer_groups"], method)
    saved_best = recovered["best_learned_state"]
    _verify_learned_state(saved_best, config["optimizer_groups"], method)
    if any(not torch.equal(tensor, saved_best[name]) for name, tensor in selected["learned_state"].items()):
        raise ValueError(f"Resume state and selected tensors differ in {directory}")
    if (report["initial_classifier_sha256"] != report["final_classifier_sha256"]
          or not config["classifier_frozen_during_training"]
          or recovered["current_classifier_sha256"] != report["final_classifier_sha256"]
          or (frozen_head_hash is not None and report["final_classifier_sha256"] != frozen_head_hash)):
        raise ValueError(f"Fold does not match the common frozen classifier in {path}")
    if settings["smoke"] and not (report.get("smoke_checks") or {}).get("passed"):
        raise ValueError(f"Missing successful smoke evidence in {path}")
    return report


def _optimizer_names(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return {group["name"]: [names[id(parameter)] for parameter in group["params"]]
            for group in optimizer.param_groups}


def _verify_optimizer_state(checkpoint, groups, method):
    if checkpoint["optimizer_groups"] != groups:
        raise ValueError("Checkpoint optimizer name membership changed")
    _verify_learned_state(checkpoint["learned_state"], groups, method)
    stored_groups = [(group["name"], len(group["params"])) for group in checkpoint["optimizer"]["param_groups"]]
    if stored_groups != [(name, len(names)) for name, names in groups.items()]:
        raise ValueError("Checkpoint Adam groups differ from the resolved parameter membership")


def _parameter_counts(model, optimizer):
    verify_frozen_classifier(model, optimizer)
    active = {id(p) for p in model.parameters() if p.requires_grad}
    expected = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if active != expected:
        raise ValueError("Trainable parameters differ from the optimizer groups")
    phase_counts = {"A": 0, "B": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    return {
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": phase_counts["B"],
        "phase_trainable_parameters": phase_counts,
    }


def _eval(model, dataset, data, settings, device, name, routing=False):
    synchronize(device)
    started = time.perf_counter()
    metrics = evaluate_model(
        model, dataset, device, len(data.class_names), batch_size=settings["eval_batch_size"],
        num_workers=settings["num_workers"], max_batches=settings["max_eval_batches"],
        routing=routing, progress_desc=name,
    )
    synchronize(device)
    return metrics, time.perf_counter() - started


def _base_report(identity, model, settings, counts):
    return {
        **identity, **counts, "architecture": model.architecture,
        "seed": settings["seed"], "dataset": settings["dataset"],
        "smoke": settings["smoke"], "completed": True, "provenance": "newly run",
        "environment": environment_metadata(settings["device"]),
        "test_partition": "Held-out domain's fixed 80% partition",
    }


def _write_history(directory, history):
    path = directory / "history.jsonl"
    temporary = directory / "history.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row) + "\n" for row in history), encoding="utf-8")
    temporary.replace(path)


def _check_progress(state, expected):
    a = state["a_completed"]
    b = state["b_completed"]
    if not (0 <= a <= expected["A"] and 0 <= b <= expected["B"]
            and 0 <= state["last_validated"] <= b):
        raise ValueError("Invalid checkpoint update or validation count")


def _verify_smoke(state, groups, head_hash):
    evidence = state["changed_groups"]
    expected = {"A": set(), "B": set(groups)}
    for phase, names in expected.items():
        if set(evidence[phase]) != names:
            raise AssertionError(f"Smoke Phase {phase}: expected changes to {sorted(names)}, observed {evidence[phase]}")
    if not state["resume_classifier_hashes"]:
        raise AssertionError("Smoke fold must reconstruct a durable interrupted update before completion")
    if any(value != head_hash for value in state["resume_classifier_hashes"]):
        raise AssertionError("The frozen classifier changed when smoke training resumed")
    return {"passed": True, "changed_groups": evidence,
            "resume_classifier_hashes": state["resume_classifier_hashes"]}


def run_fold(settings, directory, target, frozen_head=None, *, smoke=False, interrupt_after=None):
    """Complete or resume one fold, then publish its verified target metrics.

    A smoke caller can interrupt after a given number of optimizer updates and
    catch SmokeInterruption. The durable snapshot is the same one used for Ctrl+C.
    """
    settings = _settings(settings, smoke)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    method = settings["method"]
    if frozen_head is None:
        raise ValueError("Adapter runs require the declared frozen classifier state")
    if interrupt_after is not None and (not smoke or interrupt_after < 1):
        raise ValueError("Synthetic interruption is available only for trained smoke folds")
    data = _data(settings, target)
    identity = _fold_identity(settings, data, target)
    expected_head_hash = classifier_state_sha256(frozen_head)
    if settings.get("frozen_head_sha256", expected_head_hash) != expected_head_hash:
        raise ValueError("The provided frozen classifier differs from the manifest")
    completed = _verify_completed(directory, identity, frozen_head_hash=expected_head_hash)
    if completed is not None:
        print(f"Verified and skipping {directory}", flush=True)
        return {**completed, "reused_on_resume": True}

    device = torch.device(settings["device"])
    seed_everything(settings["seed"])
    model = build_model(settings, data, frozen_head).to(device)
    optimizer = make_optimizer(model, settings)
    groups = _optimizer_names(model, optimizer)
    counts = _parameter_counts(model, optimizer)
    initial_hash = head_sha256(model)
    if initial_hash != expected_head_hash:
        raise ValueError("The adapter model did not install the exact common classifier state")
    initial_parameters = model.learned_state_dict()
    _verify_learned_state(initial_parameters, groups, method)
    del initial_parameters
    expected = _expected_updates(settings)
    meta_ids = None
    if method in HIERARCHY_METHODS:
        meta_ids = torch.tensor(build_meta_class_ids(data.class_names), device=device)
    config = {**identity, **counts, "architecture": model.architecture,
              "optimizer_groups": groups, "planned_updates": expected,
              "initial_classifier_sha256": initial_hash,
              "classifier_frozen_during_training": True}
    latest = directory / "latest.pth"
    state = {
        "a_completed": 0, "b_completed": 0, "last_validated": 0,
        "best_accuracy": -1.0, "best_step": None,
        "training_seconds": 0.0, "validation_seconds": 0.0,
        "last_losses": {}, "phase_a_losses": {}, "history": [],
        "changed_groups": {"A": [], "B": []}, "resume_classifier_hashes": [],
        "runtime_history": [environment_metadata(settings["device"])],
    }
    best_state = None
    if latest.is_file():
        recovered = _load(latest, optimizer=True)
        _verify_identity(recovered, identity, latest)
        if (recovered["initial_classifier_sha256"] != initial_hash
                or recovered["architecture"] != model.architecture
                or recovered["optimizer_groups"] != groups):
            raise ValueError(f"Recovery initialization, architecture, or optimizer differs in {latest}")
        _verify_optimizer_state(recovered, groups, method)
        model.load_learned_state_dict(recovered["learned_state"])
        optimizer.load_state_dict(recovered["optimizer"])
        state = recovered["progress"]
        _check_progress(state, expected)
        best_state = recovered["best_learned_state"]
        if best_state is not None:
            _verify_learned_state(best_state, groups, method)
        resumed_hash = head_sha256(model)
        if resumed_hash != recovered["current_classifier_sha256"] or resumed_hash != initial_hash:
            raise ValueError("Classifier state differs after restoring the training checkpoint")
        verify_frozen_classifier(model, optimizer)
        state["resume_classifier_hashes"].append(resumed_hash)
        state["runtime_history"].append(environment_metadata(settings["device"]))
        restore_rng(recovered["rng"])
        print(f"Resuming {directory} at A={state['a_completed']} B={state['b_completed']}", flush=True)
    save_json(directory / "split.json", data.split_metadata())
    save_json(directory / "effective_configuration.json", config)

    def assert_head():
        actual = head_sha256(model)
        verify_frozen_classifier(model, optimizer)
        if actual != initial_hash:
            raise ValueError("The frozen classifier changed during adapter training")
        return actual

    def snapshot():
        save_checkpoint(latest, {
            **config, "learned_state": model.learned_state_dict(), "best_learned_state": best_state,
            "progress": state, "optimizer": optimizer.state_dict(), "rng": rng_state(),
            "current_classifier_sha256": assert_head(),
        })

    def due_validation():
        step = state["b_completed"]
        return step > state["last_validated"] and (step % settings["checkpoint_freq"] == 0 or step == expected["B"])

    def validate():
        nonlocal best_state
        assert_head()
        metrics = {}
        for domain in data.source_domains:
            name = data.domain_names[domain]
            metrics[name], elapsed = _eval(model, data.val[domain], data, settings, device, f"Validate {name}")
            state["validation_seconds"] += elapsed
        accuracy = statistics.mean(row["accuracy"] for row in metrics.values())
        step = state["b_completed"]
        if accuracy > state["best_accuracy"]:
            state["best_accuracy"] = accuracy
            state["best_step"] = step
            best_state = model.learned_state_dict()
        state["last_validated"] = step
        state["history"].append({
            "classification_updates": step, "router_only_updates": state["a_completed"],
            "mean_source_validation_accuracy": accuracy, "source_validation": metrics,
            "phase_a_losses": state["phase_a_losses"], "phase_b_losses": state["last_losses"],
        })
        snapshot()
        _write_history(directory, state["history"])

    _write_history(directory, state["history"])
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        if due_validation():
            validate()
        stream = iter(data.training_batches(
            settings["batch_size"], settings["seed"], state["b_completed"], expected["B"], settings["num_workers"],
        ))
        description = f"{settings['budget']} {method} TE{target} {identity['domain']}"
        with tqdm(total=sum(expected.values()), initial=state["a_completed"] + state["b_completed"],
                  desc=description, unit="update", dynamic_ncols=True) as progress:
            while state["b_completed"] < expected["B"] and not stop_requested:
                phase = "B"
                synchronize(device)
                started = time.perf_counter()
                losses = update(model, optimizer, next(stream), settings, phase, meta_ids)
                synchronize(device)
                state["training_seconds"] += time.perf_counter() - started
                verify_frozen_classifier(model, optimizer)
                if smoke:
                    state["changed_groups"][phase] = sorted(set(state["changed_groups"][phase]) | set(losses.get("changed_groups", [])))
                    assert_head()
                state["b_completed"] += 1
                state["last_losses"] = losses
                total = state["a_completed"] + state["b_completed"]
                forced_stop = interrupt_after == total
                needs_validation = phase == "B" and due_validation()
                if stop_requested or forced_stop or needs_validation or total % settings["save_freq"] == 0:
                    snapshot()
                progress.update()
                progress.set_postfix(phase=phase, A=state["a_completed"], B=state["b_completed"],
                                     loss=f"{losses['total_loss']:.4f}", refresh=False)
                if forced_stop:
                    raise SmokeInterruption(f"Saved smoke interruption after update {total}")
                if needs_validation and not stop_requested:
                    validate()
        if stop_requested:
            snapshot()
            raise KeyboardInterrupt
    finally:
        signal.signal(signal.SIGINT, previous)

    if best_state is None or state["last_validated"] != expected["B"]:
        raise RuntimeError("No completed source-selected checkpoint is available")
    _check_progress(state, expected)
    if (state["a_completed"], state["b_completed"]) != (expected["A"], expected["B"]):
        raise ValueError("The fold did not reach its declared update budget")
    assert_head()
    smoke_checks = _verify_smoke(state, groups, initial_hash) if smoke else None
    model.load_learned_state_dict(best_state)
    selected_hash = assert_head()
    best_path = directory / "best.pth"
    save_checkpoint(best_path, {
        **config, "learned_state": best_state, "selected_step": state["best_step"],
        "classifier_sha256": selected_hash,
    })
    metrics, elapsed = _eval(model, data.test, data, settings, device, "Selected checkpoint target test", routing=True)
    if assert_head() != selected_hash:
        raise ValueError("Evaluation changed the selected classifier")
    report = {
        **_base_report(identity, model, settings, counts), **metrics,
        "optimizer_groups": groups, "source_updates": expected["B"], "router_only_updates": expected["A"],
        "total_optimizer_updates": sum(expected.values()),
        "training_seconds_excluding_validation": state["training_seconds"],
        "probe_training_seconds": 0.0,
        "validation_seconds": state["validation_seconds"], "evaluation_seconds": elapsed,
        "best_step": state["best_step"], "best_source_validation_accuracy": state["best_accuracy"],
        "initial_classifier_sha256": initial_hash, "final_classifier_sha256": selected_hash,
        "classifier_frozen_during_training": True,
        "resume_classifier_hashes": state["resume_classifier_hashes"], "runtime_history": state["runtime_history"],
        "head_artifact": None,
        "head_artifact_sha256": None,
        "checkpoint": str(best_path.resolve()), "checkpoint_sha256": sha256_file(best_path),
        "resume_state": str(latest.resolve()), "resume_state_sha256": sha256_file(latest),
        "selection": "Highest unweighted mean source-validation exact-label accuracy, with earlier-step ties",
        "smoke_checks": smoke_checks,
    }
    save_json(directory / "metrics.json", report)
    return {**report, "reused_on_resume": False}


def validate_fold(settings, directory, target, frozen_head=None, *, smoke=False):
    """Read-only verification of a completed fold receipt and its artifacts."""
    settings = _settings(settings, smoke)
    identity = _fold_identity(settings, _data(settings, target), target)
    head_hash = classifier_state_sha256(frozen_head) if frozen_head is not None else None
    return _verify_completed(Path(directory), identity, frozen_head_hash=head_hash)
