"""OfficeHome cosine top-2 models and objectives from the submission runner."""
from __future__ import annotations

import hashlib

import torch
from torch.nn import functional as F

from experiment_metaclass import meta_class_cross_entropy
from model import create_model
from model_clip_head import FrozenCLIPHead
from support.officehome_submission_reports import COSINE_RANK8_ARMS

HIERARCHY_METHODS = {method for method, (_, smoothing) in COSINE_RANK8_ARMS.items() if smoothing}


def classifier_description(model, method):
    return {
        "construction": "Frozen pretrained OpenCLIP visual projection and fixed text prototypes",
        "input_features": "768-dimensional pooled ViT CLS before the visual projection",
        "feature_dimension": int(model.head.text_features.shape[-1]),
        "normalization": "L2-normalized projected image and text features",
        "bias": False,
        "logit_scale_multiplier": float(model.head.logit_scale.exp()),
    }


def build_model(settings, data, frozen_head):
    method = settings["method"]
    top_k, smoothing = COSINE_RANK8_ARMS[method]
    if (settings["top_k"], settings["meta_smoothing"], settings["adapter_ranks"]) != (top_k, smoothing, [8] * 4):
        raise ValueError("Cosine ablation settings disagree with the selected arm")
    model = create_model(configuration="C", base_model_dir=settings["base_model_dir"],
                         adapter_placement="last_qkv", num_classes=len(data.class_names))
    if list(model.adapter_blocks) != [10, 11]:
        raise ValueError("The submission requires ViT-B/16 QKV adapters in blocks 10 and 11")
    model.head = FrozenCLIPHead(frozen_head["visual_projection"], frozen_head["text_features"],
                                frozen_head["logit_scale"])
    model.head.load_state_dict(frozen_head, strict=True)
    model.head.requires_grad_(False)
    verify_frozen_classifier(model)
    model.architecture.update(
        submission_method=method, class_names=list(data.class_names), adapter_blocks=list(model.adapter_blocks),
        final_classifier=classifier_description(model, method),
        classification_objective="within_superclass_label_smoothing" if smoothing else "ordinary_cross_entropy",
        hierarchy_alpha=smoothing, router_scope="token_cosine_per_layer", auxiliary_balance_weight=0.01,
        training_router_noise_std=0.25, renormalize_selected_weights=False,
    )
    return model


def head_state(model):
    """Return independent CPU tensors preserving the exact probe weight and bias."""
    return {name: tensor.detach().cpu().clone() for name, tensor in model.head.state_dict().items()}


def classifier_state_sha256(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def head_sha256(model):
    return classifier_state_sha256(head_state(model))


def verify_frozen_classifier(model, optimizer=None):
    head = list(model.head.parameters())
    state = (*head, *model.head.buffers())
    if not state or any(value.requires_grad or value.grad is not None for value in state):
        raise RuntimeError("The final classifier must retain fixed tensors without gradients")
    if optimizer is not None:
        classifier_ids = {id(p) for p in head}
        if any(id(p) in classifier_ids for group in optimizer.param_groups for p in group["params"]):
            raise RuntimeError("Frozen final classifier appears in an optimizer group")


def _optimizer_groups(model):
    groups = {"experts": [], "router": []}
    for _, layer in model.adapter_layers():
        groups["experts"].extend(layer.lora_down.parameters())
        groups["experts"].extend(layer.lora_up.parameters())
        groups["router"].extend(layer.router.parameters())
    return groups


def make_optimizer(model, settings):
    groups = _optimizer_groups(model)
    members = [id(parameter) for parameters in groups.values() for parameter in parameters]
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if len(members) != len(set(members)) or set(members) != trainable:
        raise RuntimeError("Optimizer membership differs from the intended Phase B parameters")
    optimizer = torch.optim.Adam(
        [{"params": parameters, "name": name} for name, parameters in groups.items()],
        lr=settings["lr"], weight_decay=settings["weight_decay"],
    )
    verify_frozen_classifier(model, optimizer)
    return optimizer


def _domain_loss(outputs, labels, loss):
    chunks = outputs.split([len(y) for y in labels])
    return torch.stack([loss(chunk, y) for chunk, y in zip(chunks, labels)]).mean()


def update(model, optimizer, batches, settings, phase, meta_ids):
    """Run one optimizer update while preserving each historical router objective."""
    method = settings["method"]
    if phase != "B":
        raise ValueError("The cosine arms perform classification updates in Phase B")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    verify_frozen_classifier(model, optimizer)
    for group in optimizer.param_groups:
        expected = phase == "B" or group["name"] == "router"
        if any(parameter.requires_grad != expected for parameter in group["params"]):
            raise RuntimeError(f"Unexpected gradient membership for {group['name']} in Phase {phase}")

    before = {}
    if settings.get("smoke", False):
        before = {group["name"]: [p.detach().clone() for p in group["params"]]
                  for group in optimizer.param_groups}
    device = torch.device(settings["device"])
    images = torch.cat([batch[0] for batch in batches]).to(device, non_blocking=True)
    labels = [batch[1].to(device, non_blocking=True) for batch in batches]
    outputs = model(images)
    if method in HIERARCHY_METHODS:
        classification = _domain_loss(outputs, labels,
                                      lambda out, y: meta_class_cross_entropy(out, y, meta_ids, 0.20))
        with torch.no_grad():
            ordinary_ce = _domain_loss(outputs, labels, F.cross_entropy)
    else:
        classification = _domain_loss(outputs, labels, F.cross_entropy)
        ordinary_ce = classification.detach()
    balance = model.auxiliary_loss()
    loss = classification + 0.01 * balance
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError(f"Nonfinite total loss in {method}, Phase {phase}")
    loss.backward()
    verify_frozen_classifier(model, optimizer)
    optimizer.step()
    changed_groups = []
    if before:
        for group in optimizer.param_groups:
            name = group["name"]
            if any(not torch.equal(parameter.detach(), initial)
                   for parameter, initial in zip(group["params"], before[name])):
                changed_groups.append(name)
    return {"classification_loss": float(classification.detach()), "ordinary_ce": float(ordinary_ce),
            "router_loss": 0.0, "router_fine_loss": 0.0,
            "balancing_loss": float(balance.detach()), "total_loss": float(loss.detach()),
            "changed_groups": changed_groups}
