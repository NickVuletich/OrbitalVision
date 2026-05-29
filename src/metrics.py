import torch

def segmentation_metrics(preds, targets, eps=1e-7):
    """
    preds: binary predicted mask, shape [B, 1, H, W]
    targets: binary ground truth mask, shape [B, 1, H, W]
    """

    preds = preds.float()
    targets = targets.float()

    intersection = (preds * targets).sum()
    pred_sum = preds.sum()
    target_sum = targets.sum()

    union = ((preds + targets) > 0).float().sum()

    iou = (intersection + eps) / (union + eps)
    dice = (2 * intersection + eps) / (pred_sum + target_sum + eps)

    tp = ((preds == 1) & (targets == 1)).sum()
    fp = ((preds == 1) & (targets == 0)).sum()
    fn = ((preds == 0) & (targets == 1)).sum()

    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)

    return {
        "iou": iou.item(),
        "dice": dice.item(),
        "precision": precision.item(),
        "recall": recall.item(),
        "pred_positive_ratio": preds.mean().item(),
        "target_positive_ratio": targets.mean().item(),
    }
