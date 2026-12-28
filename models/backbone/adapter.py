"""Adapt intermediate vision transformer tokens for anomaly detection."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .adapter_modules import SimpleAdapter, SimpleProj


def resolve_feature_layers(image_encoder, levels=None, num_stages=None):
    """Validate one-based feature layers or space them across the backbone depth."""
    num_layers = len(image_encoder.transformer.resblocks)
    if levels is None:
        count = min(num_layers, 4 if num_stages is None else num_stages)
        levels = [i * num_layers // count for i in range(1, count + 1)]
    if not isinstance(levels, (list, tuple)) or not levels:
        raise ValueError("feature_layers must be a non-empty sequence of layer numbers")
    if any(type(level) is not int or not 1 <= level <= num_layers for level in levels):
        raise ValueError(f"feature_layers must contain layer numbers from 1 to {num_layers}, got {levels}")
    if any(a >= b for a, b in zip(levels, levels[1:])):
        raise ValueError(f"feature_layers must be strictly increasing, got {levels}")
    return tuple(levels)

class AdaptedModel(nn.Module):
    """Equip a vision backbone with test-time trainable image adapters."""

    def __init__(
        self,
        model,
        image_adapt_weight: float = 0.1,
        image_adapt_until=None,
        levels=None,
        relu: bool = True,
        text_dim: int = 768,
        **kwargs,
    ):
        """Attach adapters and projection heads to the ViT exposed by model.visual."""
        super().__init__()
        self.model = model
        self.image_encoder = model.visual
        self.i_w = image_adapt_weight
        # Older callers can specify a stage count when no feature layers are supplied.
        self.levels = resolve_feature_layers(self.image_encoder, levels, image_adapt_until)
        # Convert one-based feature layers to zero-based block indices.
        self.adapter_indices = {layer - 1: index for index, layer in enumerate(self.levels)}
        width = self.image_encoder.class_embedding.shape[-1]
        layer_adapters = nn.ModuleList(
            [SimpleAdapter(width, width, text_dim) for _ in self.levels]
        )
        seg_proj = nn.ModuleList(
            [SimpleProj(width, text_dim, relu) for _ in self.levels]
        )
        det_proj = SimpleProj(width, text_dim, relu)
        self.image_adapter = nn.ModuleDict(
            {
                "layer_adapters": layer_adapters,
                "seg_proj": seg_proj,
            }
        )
        self.det_proj = det_proj
        self._init_weights_()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """Map legacy backbone keys when loading standalone or nested checkpoints."""
        old_prefix = prefix + "clipmodel."
        for key in list(state_dict):
            if key.startswith(old_prefix):
                new_key = prefix + "model." + key[len(old_prefix):]
                if new_key not in state_dict:
                    state_dict[new_key] = state_dict.pop(key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _init_weights_(self):
        """Initialize adapter and projection matrices with Xavier uniform weights."""
        for p in self.image_adapter.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for p in self.det_proj.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, Train_mode: bool = True):
        """Return normalized patch features and bottleneck tokens for hard-region mining."""
        x = self.image_encoder.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat(
            [
                self.image_encoder.class_embedding.to(x.dtype)
                + torch.zeros(
                    x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
                ),
                x,
            ],
            dim=1,
        )
        x = x + self.image_encoder.positional_embedding.to(x.dtype)
        x = self.image_encoder.patch_dropout(x)
        x = self.image_encoder.ln_pre(x)
        x = x.permute(1, 0, 2)
        tokens = []
        adapt_tokens = []
        global_tokens = []
        for i, block in enumerate(self.image_encoder.transformer.resblocks):
            x, _ = checkpoint(block, x, None, use_reentrant=False)
            if i not in self.adapter_indices:
                continue

            # Apply the adapter before collecting this layer's patch features.
            index = self.adapter_indices[i]
            x1, adapt_out = self.image_adapter["layer_adapters"][index](x)
            x1 = x1 * x.norm(dim=-1, keepdim=True) / x1.norm(dim=-1, keepdim=True)
            global_tokens.append(x1[1:, :, :])
            adapt_out = (
                adapt_out
                * x.norm(dim=-1, keepdim=True)
                / adapt_out.norm(dim=-1, keepdim=True)
            )
            if Train_mode:
                x = self.i_w * adapt_out + (1 - self.i_w) * x
            else:
                adapt_tokens.append(adapt_out[1:, :, :])
            tokens.append(x[1:, :, :])

        tokens = [t.permute(1, 0, 2) for t in tokens]
        global_tokens = [t.permute(1, 0, 2) for t in global_tokens]
        tokens = [self.image_encoder.ln_post(t) for t in tokens]

        seg_tokens = [
            self.image_adapter["seg_proj"][i](t) for i, t in enumerate(tokens)
        ]  # Project patch tokens into the text embedding space.
        seg_tokens = [F.normalize(t, dim=-1) for t in seg_tokens]
        global_tokens = [F.normalize(t, dim=-1) for t in global_tokens]

        if Train_mode:
            return seg_tokens, global_tokens
        else:
            adapt_tokens = [t.permute(1, 0, 2) for t in adapt_tokens]
            adapt_tokens = [self.image_encoder.ln_post(t) for t in adapt_tokens]
            adapt_tokens = [self.image_adapter["seg_proj"][i](t) for i, t in enumerate(adapt_tokens)]
            adapt_tokens = [F.normalize(t, dim=-1) for t in adapt_tokens]
            return adapt_tokens, global_tokens
