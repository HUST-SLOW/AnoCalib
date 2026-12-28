"""Mine and aggregate hard patches for image-level supervision."""

import torch
from torch.nn import functional as F


def weighted_aggregation(features, scores, invert_score=False, temperature=1.0):
    """Pool patch tokens with temperature-scaled scores, optionally favoring low scores."""
    if len(features) == 0:
        return None

    if isinstance(features, list):
        features = torch.stack(features)
    if isinstance(scores, list):
        scores = torch.stack(scores)

    # Lower temperatures concentrate the weights on the most extreme scores.
    weights = -scores if invert_score else scores
    weights = F.softmax(weights / temperature, dim=0)
    return torch.sum(weights.unsqueeze(1) * features, dim=0)


def token_aggregation(global_feature, text_feature, mask, label, temperature, k=28):
    """Return one hard-region token per stage for the image's active class."""
    if isinstance(label, torch.Tensor):
        label = label.item()
    mask = mask.cpu().squeeze(0)
    prompts = text_feature.cpu().double().permute(0, 2, 1)
    indices = (mask == label).nonzero(as_tuple=True)[0]
    normal = bool(label == 0)
    result_tokens = []

    for layer_features in global_feature:
        if label not in (0, 1) or len(indices) == 0:
            result_tokens.append(None)
            continue

        features = layer_features.cpu()
        similarity = torch.matmul(features.double(), prompts)
        scores = similarity[..., 1].squeeze(0)

        # Hard normals have high anomaly scores. Hard anomalies have low scores.
        order = torch.argsort(scores[indices], descending=normal, stable=True)
        selected = indices[order[:min(k, len(indices))]]
        # Restore patch order before pooling to keep reductions deterministic.
        selected = torch.sort(selected).values
        token = weighted_aggregation(
            features.squeeze(0)[selected],
            scores[selected],
            invert_score=normal,
            temperature=temperature,
        )
        result_tokens.append(token)

    return (result_tokens, None) if normal else (None, result_tokens)
