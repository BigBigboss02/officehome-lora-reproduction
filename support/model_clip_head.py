"""Frozen OpenCLIP classifier for OfficeHome."""
from torch import nn
from torch.nn import functional as F

class FrozenCLIPHead(nn.Module):
    """768D pooled visual features -> original projection -> text similarities.

    Frozen parameters still allow derivatives with respect to input features.
    Never use no_grad in this forward: adapters need that derivative.
    """
    def __init__(self, visual_projection, text_features, logit_scale):
        super().__init__()
        self.register_buffer("visual_projection", visual_projection.detach().clone())
        self.register_buffer("text_features", F.normalize(text_features.detach().clone(), dim=-1))
        self.register_buffer("logit_scale", logit_scale.detach().clone())

    @property
    def weight(self):
        # Compatibility with the original baseline's zero auxiliary-loss helper.
        return self.visual_projection

    def forward(self, features):
        image_features = F.normalize(features @ self.visual_projection, dim=-1)
        return self.logit_scale.exp() * image_features @ self.text_features.T
