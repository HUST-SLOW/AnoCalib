"""Compute prompt alignment and anomaly separation losses."""

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F


# Adapted from https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py

class FocalLoss(nn.Module):
    """Downweight easy classifications with optional label smoothing."""

    def __init__(
        self,
        apply_nonlin=None,
        alpha=None,
        gamma=2,
        balance_index=0,
        smooth=1e-5,
        size_average=True,
    ):
        """Configure class weights, focusing strength, smoothing and reduction."""
        super(FocalLoss, self).__init__()
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = smooth
        self.size_average = size_average

        if self.smooth is not None:
            if self.smooth < 0 or self.smooth > 1.0:
                raise ValueError("smooth value should be in [0,1]")

    def forward(self, logit, target):
        """Compute the focal loss for class predictions and integer targets."""
        if self.apply_nonlin is not None:
            logit = self.apply_nonlin(logit)
        num_class = logit.shape[1]

        if logit.dim() > 2:
            # Flatten spatial dimensions while preserving the class axis.
            logit = logit.view(logit.size(0), logit.size(1), -1)
            logit = logit.permute(0, 2, 1).contiguous()
            logit = logit.view(-1, logit.size(-1))
        target = torch.squeeze(target, 1)
        target = target.view(-1, 1)
        alpha = self.alpha

        if alpha is None:
            alpha = torch.ones(num_class, 1)
        elif isinstance(alpha, (list, np.ndarray)):
            assert len(alpha) == num_class
            alpha = torch.FloatTensor(alpha).view(num_class, 1)
            alpha = alpha / alpha.sum()
        elif isinstance(alpha, float):
            alpha = torch.ones(num_class, 1)
            alpha = alpha * (1 - self.alpha)
            alpha[self.balance_index] = self.alpha

        else:
            raise TypeError("Not support alpha type")

        if alpha.device != logit.device:
            alpha = alpha.to(logit.device)

        idx = target.cpu().long()

        one_hot_key = torch.FloatTensor(target.size(0), num_class).zero_()
        one_hot_key = one_hot_key.scatter_(1, idx, 1)
        if one_hot_key.device != logit.device:
            one_hot_key = one_hot_key.to(logit.device)

        if self.smooth:
            one_hot_key = torch.clamp(
                one_hot_key, self.smooth / (num_class - 1), 1.0 - self.smooth
            )
        pt = (one_hot_key * logit).sum(1) + self.smooth
        logpt = pt.log()

        gamma = self.gamma

        alpha = alpha[idx]
        alpha = torch.squeeze(alpha)
        loss = -1 * alpha * torch.pow((1 - pt), gamma) * logpt

        if self.size_average:
            loss = loss.mean()
        return loss

class BinaryDiceLoss(nn.Module):
    """Measure the average Dice overlap loss for binary segmentation masks."""

    def __init__(self):
        """Initialize the binary overlap criterion."""
        super(BinaryDiceLoss, self).__init__()

    def forward(self, input, targets):
        """Average the smoothed Dice loss over the batch."""
        N = targets.size()[0]
        smooth = 1
        input_flat = input.view(N, -1)
        targets_flat = targets.view(N, -1)
        intersection = input_flat * targets_flat
        N_dice_eff = (2 * intersection.sum(1) + smooth) / (
            input_flat.sum(1) + targets_flat.sum(1) + smooth
        )
        loss = 1 - N_dice_eff.sum() / N
        return loss


focal_loss = FocalLoss()
dice_loss = BinaryDiceLoss()


def calculate_seg_loss(patch_preds, mask):
    """Combine focal loss with Dice losses for normal and anomalous patches."""
    loss = focal_loss(patch_preds, mask)
    loss += dice_loss(patch_preds[:, 1, :, :], mask)
    loss += dice_loss(patch_preds[:, 0, :, :], 1 - mask)
    return loss


def calculate_uniformity_loss(feature):
    """Separate abnormal features by maximizing their mean squared distance."""
    x = F.normalize(feature, dim=1)
    M = x.size(0)
    if M < 2:
        return feature.sum() * 0.0

    # Exclude self-pairs when averaging the squared distances.
    sq = x.pow(2).sum(1, keepdim=True)
    dist2 = sq + sq.t() - 2 * x @ x.t()
    dist2 = dist2.clamp(min=0.0)
    mask = ~torch.eye(M, device=x.device).bool()
    d2 = dist2[mask]
    loss = -d2.mean()
    return loss
