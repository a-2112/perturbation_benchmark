import torch


IGNORE_INDEX = 255


def prepare_output_and_target(output, target):
    output = torch.argmax(output, dim=1).flatten()
    target = target.flatten()

    valid_mask = target.ne(IGNORE_INDEX)

    output = output.masked_select(valid_mask)
    target = target.masked_select(valid_mask)

    return output, target


def compute_iou(output, target):
    output, target = prepare_output_and_target(output, target)

    intersection = torch.sum(output * target)
    union = (torch.sum(target) + torch.sum(output) - intersection)

    iou = (intersection + 1e-7) / (union + 1e-7)

    if torch.isnan(iou):
        print("IoU calculation failed, replacing with 0.")

        iou = torch.tensor(0.0, device=output.device)

    return iou


def compute_accuracy(output, target):
    output, target = prepare_output_and_target(output, target)
    correct = torch.sum(output.eq(target))

    return correct.float() / max(len(target), 1)


def compute_balanced_accuracy(output, target):
    tp = true_positives(output, target)
    tn = true_negatives(output, target)
    fp = false_positives(output, target)
    fn = false_negatives(output, target)

    sensitivity = tp / (tp + fn + 1e-7)
    specificity = tn / (tn + fp + 1e-7)

    return (sensitivity + specificity) / 2


def true_positives(output, target):
    output, target = prepare_output_and_target(output, target)

    return torch.sum(output * target)


def true_negatives(output, target):
    output, target = prepare_output_and_target(output, target)

    output_negative = output == 0
    target_negative = target == 0

    return torch.sum(output_negative * target_negative)


def false_positives(output, target):
    output, target = prepare_output_and_target(output, target)

    output_positive = output == 1
    target_negative = target == 0

    return torch.sum(output_positive * target_negative)


def false_negatives(output, target):
    output, target = prepare_output_and_target(output, target)

    output_negative = output == 0
    target_positive = target == 1

    return torch.sum(output_negative * target_positive)