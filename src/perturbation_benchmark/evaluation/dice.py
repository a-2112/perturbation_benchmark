"""
Dice coefficient scorer for incremental deletion evaluation.
 
Computes Dice of a perturbed prediction against the ground-truth label,
restricted to the attribution area (pixels the original model predicted as
the target class). Ignored pixels are excluded from the denominator.
"""
 
import torch
 
 
class DiceScore:
 
    def __init__(self, class_num=1, ignore_index=255):
        """
        Args:
            class_num: target class index for attribution evaluation
            ignore_index: label value marking pixels to exclude
        """
        self.class_num = class_num
        self.ignore_index = ignore_index
        self.__name__ = "Dice Coefficient"
 
    def __call__(self, new_pred, label, orig_pred):
        """
        Args:
            new_pred:  model output on the perturbed input (B, C, H, W)
            label:     ground-truth label (B, 1, H, W)
            orig_pred: model output on the original input (B, C, H, W)
 
        Returns:
            dice, fn_percent, fp_percent, recall, precision
        """
        n_classes = orig_pred.size(1) if orig_pred.dim() == 4 else orig_pred.size(0)
 
        if n_classes == 1:
            attribution_area = torch.where(torch.sigmoid(orig_pred) > 0.5, 1, 0)
            new_pred = torch.sigmoid(new_pred)
        else:
            attribution_area = torch.argmax(torch.softmax(orig_pred, dim=1), dim=1).unsqueeze(1)
            attribution_area = torch.where(attribution_area == self.class_num, 1, 0).float()
 
            gt_target = label.clone().float()
            gt_target[gt_target == self.ignore_index] = 0
 
            gt_ignore = torch.zeros_like(label, dtype=torch.float32)
            gt_ignore[label == self.ignore_index] = 1
 
            new_pred = torch.softmax(new_pred, dim=1)[:, self.class_num, :, :].unsqueeze(1)
 
        intersection = torch.sum(new_pred * gt_target * attribution_area)
        tp_fp = torch.sum(new_pred * attribution_area * (1 - gt_ignore)).item()
        tp_fn = torch.sum(gt_target * attribution_area).item()
 
        dice = (2.0 * intersection + 1) / (
            torch.sum(new_pred * attribution_area * (1 - gt_ignore))
            + torch.sum(gt_target * attribution_area) + 1)
 
        fp = tp_fp - intersection.item()
        fn = tp_fn - intersection.item()
 
        fn_percent = fn / (intersection.item() + fn + 1e-6) * 100
        fp_percent = fp / (intersection.item() + fp + 1e-6) * 100
        recall = intersection.item() / (intersection.item() + fn + 1e-6) * 100
        precision = intersection.item() / (intersection.item() + fp + 1e-6) * 100
 
        return dice.item(), fn_percent, fp_percent, recall, precision