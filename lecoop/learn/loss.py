import torch
import torch.nn.functional as F

def prediction_loss(predicted, target):
    return F.mse_loss(predicted, target)

def sigreg(latents, target_std=1.0, eps=1e-4):
    # flatten batch and time together to measure spread across all latents at once
    latents = latents.reshape(-1, latents.shape[-1])
    std = torch.sqrt(latents.var(dim=0) + eps)
    # penalize std below target (collapse)
    return torch.mean(F.relu(target_std - std))

def total_loss(predicted, target, sigreg_weight=1.0):
    pred_loss = prediction_loss(predicted, target)
    reg_loss = sigreg(target)
    return pred_loss + sigreg_weight * reg_loss, pred_loss, reg_loss
