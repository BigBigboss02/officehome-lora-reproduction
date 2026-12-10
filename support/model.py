"""Frozen OpenCLIP ViT with supervised single or sparsely routed LoRA adapters."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from timm.models.vision_transformer import checkpoint_filter_fn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "vit_base_patch16_clip_224.laion2b"
CONFIGURATIONS = {
    "B": {"name": "Single rank-8 LoRA baseline", "ranks": [8], "top_k": None},
    "C": {"name": "Proposed top-2 model", "ranks": [8, 8, 8, 8], "top_k": 2},
}


def resolve_architecture(configuration: str, architecture: Mapping | None = None) -> dict:
    """Validate a single rank-8 or top-2 architecture against the paper recipe."""
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Unknown paper configuration {configuration!r}.")
    expected = CONFIGURATIONS[configuration]
    recipe = expected if architecture is None else architecture
    if not isinstance(recipe, Mapping) or set(recipe) - {"name", "ranks", "top_k"}:
        raise ValueError("Architecture must contain only name, ranks, and top_k.")
    ranks = list(recipe.get("ranks", ()))
    top_k = recipe.get("top_k")
    if ranks != expected["ranks"] or top_k != expected["top_k"]:
        raise ValueError(f"Unsupported architecture for {configuration}: ranks={ranks}, top_k={top_k}")
    return {"name": recipe.get("name", expected["name"]), "ranks": ranks, "top_k": top_k}


def resolve_base_checkpoint(base_model_dir: str | Path | None = None) -> Path:
    """Resolve a local checkpoint file or the project's existing HF-style cache."""
    location = Path(base_model_dir or PROJECT_ROOT / "base_models").expanduser().resolve()
    if location.is_file():
        return location
    if not location.is_dir():
        raise FileNotFoundError(f"No local pretrained weights at {location}; set --base-model-dir.")
    repository = location / "hub" / "models--laion--CLIP-ViT-B-16-laion2B-s34B-b88K"
    reference = repository / "refs" / "main"
    if reference.is_file():
        candidate = repository / "snapshots" / reference.read_text(encoding="utf-8").strip() / "open_clip_pytorch_model.bin"
        if candidate.is_file():
            return candidate.resolve()
    candidates = sorted(location.rglob("open_clip_pytorch_model.bin"))
    if not candidates:
        raise FileNotFoundError(f"No open_clip_pytorch_model.bin under {location}; downloads are disabled.")
    if len(candidates) != 1:
        raise ValueError(f"Multiple local checkpoints under {location}; pass the intended file.")
    return candidates[0].resolve()


def load_local_clip_vit(base_model_dir: str | Path | None = None) -> nn.Module:
    """Load all pretrained visual weights strictly without making network requests."""
    checkpoint_path = resolve_base_checkpoint(base_model_dir)
    backbone = timm.create_model(MODEL_NAME, pretrained=False)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    backbone.load_state_dict(checkpoint_filter_fn(state, backbone), strict=True)
    backbone.base_checkpoint_path = str(checkpoint_path)
    return backbone


class CosineRouter(nn.Module):
    """Learned 256-dimensional cosine gate, initialized at temperature 0.5."""

    def __init__(self, in_features: int, num_experts: int = 4, projection_dim: int = 256):
        super().__init__()
        self.projection = nn.Linear(in_features, projection_dim)
        self.expert_embeddings = nn.Parameter(torch.empty(projection_dim, num_experts))
        nn.init.normal_(self.expert_embeddings, std=0.01)
        self.log_inverse_temperature = nn.Parameter(torch.tensor(math.log(2.0)))

    def forward(self, features: Tensor) -> Tensor:
        projected = F.normalize(self.projection(features), dim=-1)
        embeddings = F.normalize(self.expert_embeddings, dim=0)
        inverse_temperature = self.log_inverse_temperature.clamp(max=math.log(100.0)).exp()
        return (projected @ embeddings) * inverse_temperature


def load_importance_loss(clean_weights: Tensor, selected_noisy_weights: Tensor, noise_std: float = 0.25) -> Tensor:
    """Released importance/load calculation with the k-th noisy weight as cutoff.

    Both inputs contain softmax probabilities. The sample variance (correction=1),
    the probability-space cutoff, and sigma=1/4 deliberately match the proposal.
    The coefficient 0.01 is applied once by the training objective, not here.
    """
    importance = clean_weights.sum(dim=0)
    cutoff = selected_noisy_weights[:, -1:]
    standardized = (clean_weights.float() - cutoff.float()) / noise_std
    selection_probability = 0.5 * (1.0 + torch.erf(standardized / math.sqrt(2.0)))
    load = selection_probability.sum(dim=0)
    importance_cv = importance.float().var() / (importance.float().mean().square() + 1e-10)
    load_cv = load.var() / (load.mean().square() + 1e-10)
    return (importance_cv + load_cv) / 2.0


class RoutedLoRALinear(nn.Module):
    """Frozen projection plus top-k weighted low-rank branches, without renormalizing."""

    def __init__(self, linear: nn.Linear, ranks: Sequence[int], top_k: int):
        super().__init__()
        if tuple(ranks) != (8, 8, 8, 8) or top_k != 2:
            raise ValueError("The paper mixture uses four rank-8 experts and top-2 routing.")
        self.linear = linear.requires_grad_(False)
        self.ranks = tuple(ranks)
        self.top_k = top_k
        self.noise_std = 0.25
        self.router = CosineRouter(linear.in_features, len(ranks))
        self.lora_down = nn.ModuleList()
        self.lora_up = nn.ModuleList()
        for rank in ranks:
            down = nn.Linear(linear.in_features, rank, bias=False)
            up = nn.Linear(rank, linear.out_features, bias=False)
            nn.init.normal_(down.weight, std=1.0 / rank)
            nn.init.zeros_(up.weight)
            self.lora_down.append(down)
            self.lora_up.append(up)
        self.aux_loss: Tensor | None = None
        self.reset_routing_statistics(enabled=False)

    def forward(self, inputs: Tensor) -> Tensor:
        flattened = inputs.reshape(-1, inputs.shape[-1])
        scores = self.router(flattened)
        noisy_scores = scores + torch.randn_like(scores) * self.noise_std if self.training else scores
        weights = noisy_scores.softmax(dim=-1)
        selected_weights, selected_indices = weights.topk(self.top_k, dim=-1)
        self.aux_loss = load_importance_loss(scores.softmax(dim=-1), selected_weights, self.noise_std)

        # Dispatch to the two selected experts with their original softmax weights.
        updates = flattened.new_zeros((flattened.shape[0], self.linear.out_features))
        for expert, (down, up) in enumerate(zip(self.lora_down, self.lora_up)):
            token_indices, slots = (selected_indices == expert).nonzero(as_tuple=True)
            if token_indices.numel():
                branch = up(down(flattened.index_select(0, token_indices)))
                branch = branch * selected_weights[token_indices, slots].unsqueeze(-1)
                updates = updates.index_add(0, token_indices, branch)
        if self._collect_statistics:
            self._record_statistics(selected_indices.detach(), selected_weights.detach())
        return self.linear(inputs) + updates.reshape(*inputs.shape[:-1], self.linear.out_features)

    def reset_routing_statistics(self, enabled: bool = True) -> None:
        """Start a fresh collection; counters remain off the checkpoint state dict."""
        self._collect_statistics = enabled
        self._statistics: dict[str, Tensor] | None = None

    @torch.no_grad()
    def _record_statistics(self, indices: Tensor, weights: Tensor) -> None:
        # Accumulate on the active device, exporting only when requested.
        if self._statistics is None:
            self._statistics = {
                "tokens": weights.new_zeros((), dtype=torch.long),
                "expert_counts": weights.new_zeros(4, dtype=torch.long),
                "weight_sums": weights.new_zeros(self.top_k, dtype=torch.float64),
                "weight_square_sums": weights.new_zeros(self.top_k, dtype=torch.float64),
                "weight_min": weights.new_full((self.top_k,), float("inf"), dtype=torch.float64),
                "weight_max": weights.new_full((self.top_k,), float("-inf"), dtype=torch.float64),
                "weight_histogram": weights.new_zeros((self.top_k, 10), dtype=torch.long),
                "pair_counts": weights.new_zeros(16, dtype=torch.long),
                "pair_weight_sums": weights.new_zeros((16, self.top_k), dtype=torch.float64),
                "second_to_first_sum": weights.new_zeros((), dtype=torch.float64),
            }
        stats = self._statistics
        stats["tokens"] += indices.shape[0]
        stats["expert_counts"] += torch.bincount(indices.flatten(), minlength=4)
        precise_weights = weights.double()
        stats["weight_sums"] += precise_weights.sum(dim=0)
        stats["weight_square_sums"] += precise_weights.square().sum(dim=0)
        stats["weight_min"] = torch.minimum(stats["weight_min"], precise_weights.min(dim=0).values)
        stats["weight_max"] = torch.maximum(stats["weight_max"], precise_weights.max(dim=0).values)
        bins = (weights * 10).long().clamp(max=9)
        for slot in range(self.top_k):
            stats["weight_histogram"][slot] += torch.bincount(bins[:, slot], minlength=10)
        if self.top_k == 2:
            pair_indices, order = indices.sort(dim=-1)
            pair_codes = pair_indices[:, 0] * 4 + pair_indices[:, 1]
            stats["pair_counts"] += torch.bincount(pair_codes, minlength=16)
            # Pair weights are stored in expert-index order, independent of which
            # expert had the larger score on an individual token.
            stats["pair_weight_sums"].index_add_(0, pair_codes, precise_weights.gather(1, order))
            stats["second_to_first_sum"] += (precise_weights[:, 1] / precise_weights[:, 0]).sum()

    def routing_statistics(self) -> dict:
        """JSON-ready token counts, pair frequencies, and selected gate distributions."""
        if self._statistics is None:
            return {"top_k": self.top_k, "tokens": 0}
        stats = {name: value.cpu() for name, value in self._statistics.items()}
        tokens = int(stats["tokens"])
        means = stats["weight_sums"] / max(tokens, 1)
        variance = (stats["weight_square_sums"] / max(tokens, 1) - means.square()).clamp(min=0)
        result = {
            "top_k": self.top_k,
            "tokens": tokens,
            "expert_selection_counts": stats["expert_counts"].tolist(),
            "expert_selection_fraction": (stats["expert_counts"].double() / max(tokens, 1)).tolist(),
            "selected_weight_mean_descending": means.tolist(),
            "selected_weight_std_descending": variance.sqrt().tolist(),
            "selected_weight_min_descending": stats["weight_min"].tolist(),
            "selected_weight_max_descending": stats["weight_max"].tolist(),
            "selected_weight_histogram_descending": stats["weight_histogram"].tolist(),
            "histogram_bin_edges": [round(value / 10, 1) for value in range(11)],
            "mean_retained_gate_weight": float(means.sum()),
        }
        if self.top_k == 2:
            result["mean_second_to_first_weight_ratio"] = float(stats["second_to_first_sum"] / max(tokens, 1))
            result["pairs"] = {
                f"{first},{second}": {
                    "count": int(stats["pair_counts"][first * 4 + second]),
                    "fraction": float(stats["pair_counts"][first * 4 + second] / max(tokens, 1)),
                    "mean_weights_in_expert_order": (
                        stats["pair_weight_sums"][first * 4 + second]
                        / max(int(stats["pair_counts"][first * 4 + second]), 1)
                    ).tolist(),
                }
                for first in range(4) for second in range(first + 1, 4)
            }
        return result


class SingleLoRALinear(nn.Module):
    """Frozen projection plus one rank-8 LoRA update, with scale one.

    Every token uses the same adapter. There is no router, routing noise, gate
    weight, or load-balancing loss. Initialization matches one MoA branch.
    """

    def __init__(self, linear: nn.Linear, rank: int = 8):
        super().__init__()
        if rank != 8:
            raise ValueError("The single-adapter baseline uses rank 8.")
        self.linear = linear.requires_grad_(False)
        self.rank = rank
        self.ranks = (rank,)
        self.lora_down = nn.Linear(linear.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.normal_(self.lora_down.weight, std=1.0 / rank)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.linear(inputs) + self.lora_up(self.lora_down(inputs))


class MoELoRAClassifier(nn.Module):
    """Classify images with frozen visual weights and trainable adapters and routers."""

    def __init__(self, backbone: nn.Module, configuration: str = "C", adapter_placement: str = "last_qkv", num_classes: int = 65,
                 architecture: Mapping | None = None):
        super().__init__()
        self.configuration = configuration
        self.architecture = resolve_architecture(configuration, architecture)
        recipe = self.architecture
        self.base_checkpoint_path = getattr(backbone, "base_checkpoint_path", None)
        backbone.reset_classifier(0)
        backbone.requires_grad_(False)
        self.backbone = backbone
        depth = len(backbone.blocks)
        if adapter_placement != "last_qkv" or depth < 2:
            raise ValueError("The paper places adapters in the last two transformer QKV layers.")
        self.adapter_blocks = [depth - 2, depth - 1]
        self.adapter_placement = adapter_placement
        for block in self.adapter_blocks:
            projection = backbone.blocks[block].attn.qkv
            if not isinstance(projection, nn.Linear):
                raise TypeError(f"Attention QKV in block {block} must be an unmodified nn.Linear.")
            if recipe["top_k"] is None:
                backbone.blocks[block].attn.qkv = SingleLoRALinear(projection, recipe["ranks"][0])
            else:
                backbone.blocks[block].attn.qkv = RoutedLoRALinear(projection, recipe["ranks"], recipe["top_k"])
        # This initialization consumes the same RNG draws as the paper run
        # before the shared frozen classifier is installed.
        self.head = nn.Linear(backbone.num_features, num_classes).requires_grad_(False)

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.backbone(images))

    def adapter_layers(self):
        for block in self.adapter_blocks:
            yield f"blocks.{block}.attn.qkv", self.backbone.blocks[block].attn.qkv

    def routed_layers(self):
        for name, layer in self.adapter_layers():
            if isinstance(layer, RoutedLoRALinear):
                yield name, layer

    def auxiliary_loss(self) -> Tensor:
        losses = [layer.aux_loss for _, layer in self.routed_layers()]
        if not losses:
            return self.head.weight.new_zeros(())
        if any(loss is None for loss in losses):
            raise RuntimeError("Run a forward pass before requesting auxiliary_loss().")
        return torch.stack(losses).sum()

    def reset_routing_statistics(self, enabled: bool = True) -> None:
        for _, layer in self.routed_layers():
            layer.reset_routing_statistics(enabled)

    def routing_statistics(self) -> dict:
        return {name: layer.routing_statistics() for name, layer in self.routed_layers()}

    reset_routing_stats = reset_routing_statistics
    routing_stats = routing_statistics

    def learned_state_dict(self) -> dict[str, Tensor]:
        """Return independent CPU copies of trainable parameters only."""
        return {name: value.detach().cpu().clone() for name, value in self.named_parameters() if value.requires_grad}

    def load_learned_state_dict(self, state: Mapping[str, Tensor]) -> None:
        """Require the exact adapter/router/head keys; retain local frozen weights."""
        expected = {name: value for name, value in self.named_parameters() if value.requires_grad}
        if set(state) != set(expected):
            raise ValueError(f"Learned-state keys differ: missing={sorted(set(expected) - set(state))}, extra={sorted(set(state) - set(expected))}")
        with torch.no_grad():
            for name, parameter in expected.items():
                if parameter.shape != state[name].shape:
                    raise ValueError(f"Shape mismatch for {name}: expected {parameter.shape}, got {state[name].shape}")
                parameter.copy_(state[name])


def create_model(
    configuration: str = "C",
    base_model_dir: str | Path | None = None,
    adapter_placement: str = "last_qkv",
    num_classes: int = 65,
    backbone: nn.Module | None = None,
    architecture: Mapping | None = None,
) -> MoELoRAClassifier:
    """Build a real offline model, or inject a small timm ViT for functional tests."""
    if backbone is None:
        backbone = load_local_clip_vit(base_model_dir)
    return MoELoRAClassifier(backbone, configuration, adapter_placement, num_classes, architecture)
