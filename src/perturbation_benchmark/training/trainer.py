import torch
 
from .metrics import compute_iou, compute_balanced_accuracy
from .evaluator import evaluate
 
 
def train_epoch(network, train_loader, epoch, n_epochs, criterion, optimizer, scheduler, base_lr, warmup_epochs, device):
    network = network.train()
 
    if epoch < warmup_epochs:
        warmup_lr = base_lr * (epoch + 1) / warmup_epochs
        for param_group in optimizer.param_groups:
            param_group['lr'] = warmup_lr
 
    intermediate_loss = 0
    intermediate_iou = 0
    intermediate_bal_acc = 0
    count = 0
 
    for (images, labels) in train_loader:
        print(f"Epoch {epoch + 1}/{n_epochs} - Batch {count + 1}", end="\r")
 
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
 
        optimizer.zero_grad()
        output = network(images)
        loss = criterion(output, labels.long())
        loss.backward()
        optimizer.step()
 
        intermediate_loss += loss.item()
        intermediate_iou += compute_iou(output, labels).cpu()
        intermediate_bal_acc += compute_balanced_accuracy(output, labels).cpu()
        count += 1
 
    # Only step the cosine scheduler after warmup is done
    if epoch >= warmup_epochs:
        scheduler.step()
 
    metrics = {"loss": intermediate_loss / count,
               "iou": intermediate_iou / count,
               "accuracy": intermediate_bal_acc / count}
 
    return metrics
 
 
def _prepare_training(model, train_params, device):
    class_weights = torch.tensor(train_params["weight"], dtype=torch.float32, device=device)

    criterion = train_params["criterion"](weight=class_weights, ignore_index=train_params["ignore_label_index"])
    optimizer = train_params["optimizer"](model.parameters(), lr=train_params["lr"], weight_decay=0.01)
    scheduler = train_params["scheduler"](optimizer, T_max=train_params["scheduler_T_0"])
 
    return criterion, optimizer, scheduler
 
 
def train(network, train_loader, val_loader, n_epochs, train_params, device, checkpoint_path=None):
    criterion, optimizer, scheduler = _prepare_training(network, train_params, device)
 
    base_lr = train_params["lr"]
    warmup_epochs = train_params.get("warmup_epochs", 10)
 
    train_statistics = {"losses": [], "ious": [], "accuracies": []}
    val_statistics = {"losses": [], "ious": [], "accuracies": []}
 
    best_val_iou = 0.0
 
    for epoch in range(n_epochs):
        train_metrics = train_epoch(network, train_loader, epoch, n_epochs, criterion, optimizer, scheduler, base_lr, warmup_epochs, device)
        val_metrics, _ = evaluate(network, val_loader, criterion, device)
 
        current_lr = optimizer.param_groups[0]['lr']
        val_iou = val_metrics['iou']
 
        # Save best model
        is_best = val_iou > best_val_iou
        if is_best:
            best_val_iou = val_iou
            if checkpoint_path is not None:
                best_path = checkpoint_path.replace(".pt", "_best.pt")
                torch.save(network.state_dict(), best_path)
 
        best_marker = " *" if is_best else ""
        print(f"Epoch {epoch + 1}/{n_epochs} "
              f"| LR {current_lr:.2e} "
              f"| Train IoU {train_metrics['iou']:.4f} "
              f"| Val Loss {val_metrics['loss']:.4f} "
              f"| Val IoU {val_iou:.4f} "
              f"| Val Bal.Acc {val_metrics['accuracy']:.4f}"
              f"{best_marker}")
 
        train_statistics["losses"].append(train_metrics["loss"])
        train_statistics["ious"].append(train_metrics["iou"])
        train_statistics["accuracies"].append(train_metrics["accuracy"])
        val_statistics["losses"].append(val_metrics["loss"])
        val_statistics["ious"].append(val_metrics["iou"])
        val_statistics["accuracies"].append(val_metrics["accuracy"])
 
    if checkpoint_path is not None:
        print(f"\nBest Val IoU: {best_val_iou:.4f} (saved to {best_path})")
 
    return train_statistics, val_statistics
