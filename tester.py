import torch
import numpy as np
from scipy.ndimage import distance_transform_edt
from torch.nn.functional import one_hot

def compute_hd95(pred, gt):
    """
    Helper to calculate 95th percentile Hausdorff Distance using SciPy.
    Expects binary numpy arrays.
    """
    if np.count_nonzero(pred) == 0 or np.count_nonzero(gt) == 0:
        return 0.0 if np.count_nonzero(pred) == np.count_nonzero(gt) else 100.0

    # Distance from pred to gt
    dt_gt = distance_transform_edt(1 - gt)
    hd_pred_to_gt = dt_gt[pred != 0]

    # Distance from gt to pred
    dt_pred = distance_transform_edt(1 - pred)
    hd_gt_to_pred = dt_pred[gt != 0]

    return max(np.percentile(hd_pred_to_gt, 95), np.percentile(hd_gt_to_pred, 95))

def calculate_segmentation_metrics(pred_logits, gt_labels, num_classes):
    """
    Calculates Dice Score and HD95 for a batch of predictions.
    
    Args:
        pred_logits (torch.Tensor): (B, C, H, W) or (B, C, D, H, W)
        gt_labels (torch.Tensor):   (B, H, W) or (B, D, H, W) - Integer labels
        num_classes (int): Number of classes (including background)
        
    Returns:
        dict: Mean Dice and Mean HD95 across the batch and classes (excluding background)
    """
    # 1. Convert logits to class indices and then One-Hot
    pred_indices = torch.argmax(pred_logits, dim=1)
    pred_one_hot = one_hot(pred_indices, num_classes).permute(0, 3, 1, 2) if pred_logits.dim() == 4 \
                   else one_hot(pred_indices, num_classes).permute(0, 4, 1, 2, 3)
    
    gt_one_hot = one_hot(gt_labels, num_classes).permute(0, 3, 1, 2) if gt_labels.dim() == 3 \
                 else one_hot(gt_labels, num_classes).permute(0, 4, 1, 2, 3)

    batch_size = pred_logits.shape[0]
    dice_per_batch = []
    hd95_per_batch = []

    # 2. Iterate through batch and classes (skipping background class 0)
    for b in range(batch_size):
        dice_list = []
        hd95_list = []
        
        for c in range(1, num_classes):
            p = pred_one_hot[b, c].float()
            g = gt_one_hot[b, c].float()
            
            # --- Dice Calculation ---
            intersection = torch.sum(p * g)
            union = torch.sum(p) + torch.sum(g)
            dice = (2. * intersection) / (union + 1e-6)
            dice_list.append(dice.item())
            
            # --- HD95 Calculation ---
            # Move to CPU/Numpy for distance transform
            p_np = p.cpu().numpy().astype(bool)
            g_np = g.cpu().numpy().astype(bool)
            hd95_list.append(compute_hd95(p_np, g_np))
            
        dice_per_batch.append(np.mean(dice_list))
        hd95_per_batch.append(np.mean(hd95_list))

    return dice_per_batch, hd95_per_batch

# Example Usage:
# B=2, C=3, H=64, W=64
# preds = torch.randn(2, 3, 64, 64)
# targets = torch.randint(0, 3, (2, 64, 64))
# results = calculate_segmentation_metrics(preds, targets, num_classes=3)
# print(results)