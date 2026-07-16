import os
os.environ["MKL_NUM_THREADS"] = str(5)
os.environ["NUMEXPR_NUM_THREADS"] = str(5)
os.environ["OMP_NUM_THREADS"] = str(5)
 
import argparse
 
import numpy as np
import torch
import torch.nn as nn
 
from perturbation_benchmark.data.sen1floods11 import load_flood_data
from perturbation_benchmark.data.preprocessing import InMemoryDataset, preprocess_train_data, preprocess_eval_data
from perturbation_benchmark.models.builder import create_model, load_model

from perturbation_benchmark.training.trainer import train
from perturbation_benchmark.training.evaluator import evaluate


def get_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", default="unet", type=str, choices=["unet", "segformer"])
    parser.add_argument("--variant", default="B2", type=str, choices=["B0", "B1", "B2", "B3", "B4", "B5"], help="SegFormer variant.",)

    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--lr", default=1e-5, type=float)

    parser.add_argument("--dataset-path")
    parser.add_argument("--gpu", default=1, type=int)
    parser.add_argument("--num-workers", default=1, type=int)
    parser.add_argument("--checkpoint-dir", default="checkpoints/")

    parser.add_argument("--pretrained",  action="store_true", help="Load an existing checkpoint instead of training.",)

    return parser.parse_args()


def main():
    args = get_arguments()

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        print(f"Using device: {device}")
    else:
        device = torch.device("cpu")
        print("CUDA is not available. Using CPU.")

    device = torch.device(f"cuda:{args.gpu}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
 
    model_name = f"{args.model}_{args.variant if args.model == 'segformer' else ''}_{args.epochs}epochs"
    checkpoint_path = os.path.join(args.checkpoint_dir, f"{model_name}.pt")
    stats_path = os.path.join(args.checkpoint_dir, f"{model_name}_stats.npy")
 
    # Load the data
    print("\nLoading data ...\n")
 
    train_data, _ = load_flood_data(args.dataset_path, "flood_train_data.csv", "Training")
    val_data,   _ = load_flood_data(args.dataset_path, "flood_valid_data.csv", "Validation")
    test_data, test_filenames = load_flood_data(args.dataset_path, "flood_test_data.csv", "Test")
 
    train_dataset = InMemoryDataset(train_data, preprocess_train_data)
    val_dataset   = InMemoryDataset(val_data,   preprocess_eval_data)
    test_dataset  = InMemoryDataset(test_data,  preprocess_eval_data)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
 

    # Train / load pre-trained model 
    train_params = {"criterion": nn.CrossEntropyLoss,
                    "optimizer": torch.optim.AdamW,
                    "scheduler": torch.optim.lr_scheduler.CosineAnnealingLR,          # or: torch.optim.lr_scheduler.CosineAnnealingLR 
                    "lr": args.lr,
                    "batch_size": args.batch_size,
                    "weight": [1, 2],                       # upweight the flood (positive) class
                    "ignore_label_index":255,
                    "scheduler_T_0": args.epochs - 10,      # or: args.epochs or len(train_loader) * 10 or 20
                    "scheduler_T_mult": 1,                  # or: 1 or 2
                    "warmup_epochs": 10,}         
 
    if not args.pretrained:
        model = create_model(model_name=args.model, variant=args.variant, inference=False).to(device)
        print(f"\nTraining {args.model} for "f"{args.epochs} epochs ...\n")

        train_stats, val_stats = train(model,
                                       train_loader,
                                       val_loader,
                                       args.epochs,
                                       train_params,
                                       checkpoint_path=checkpoint_path,)

        torch.save(model.state_dict(), checkpoint_path)

        np.save(stats_path,{"train": train_stats, "val": val_stats},)
        print(f"\nCheckpoint saved -> {checkpoint_path}")

    else:
        print(f"\nLoading checkpoint from {checkpoint_path} ...\n")
    
    model = load_model(model_name=args.model, variant=args.variant, checkpoint_path=checkpoint_path, device=device)
    
    # Evaluate
    print("\nEvaluating ...\n")
 
    train_eval_dataset = InMemoryDataset(train_data, preprocess_eval_data)
    train_eval_loader = torch.utils.data.DataLoader(train_eval_dataset, 
                                                    batch_size=args.batch_size, 
                                                    shuffle=False,
                                                    num_workers=args.num_workers, 
                                                    pin_memory=True)
 
    train_metrics, _ = evaluate(model, train_eval_loader, None)
    val_metrics, _ = evaluate(model, val_loader, None)
    test_metrics, _ = evaluate(model, test_loader, None)
 
    print(f"-> Train:      IoU {train_metrics['iou']:.4f} | Bal. Acc. {train_metrics['accuracy']:.4f}")
    print(f"-> Validation: IoU {val_metrics['iou']:.4f}   | Bal. Acc. {val_metrics['accuracy']:.4f}")
    print(f"-> Test:       IoU {test_metrics['iou']:.4f}   | Bal. Acc. {test_metrics['accuracy']:.4f}\n")
 
 
if __name__ == "__main__":
    main()
 