import torch
import numpy as np

from .metrics import compute_iou, compute_balanced_accuracy


def evaluate(network, eval_loader, criterion, device):
    network = network.to(device)
    network.eval()

    intermediate_loss = 0
    intermediate_iou = 0
    intermediate_bal_acc = 0
    count = 0
    outputs = []

    with torch.no_grad():
        for (images, labels) in eval_loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")

            output = network(images)

            if criterion is not None:
                intermediate_loss += criterion(output, labels.long()).item()

            intermediate_iou += compute_iou(output, labels).cpu()
            intermediate_bal_acc += compute_balanced_accuracy(output, labels).cpu()
            count += 1

            outputs.append(torch.softmax(output, dim=1).cpu().numpy())

    outputs = np.concatenate(outputs)

    metrics = {"loss": intermediate_loss / count if criterion is not None else None, 
               "iou": intermediate_iou / count, 
               "accuracy": intermediate_bal_acc / count}

    return metrics, outputs
