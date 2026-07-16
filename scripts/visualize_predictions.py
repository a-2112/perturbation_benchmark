import os
os.environ.setdefault("MKL_NUM_THREADS", "5")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "5")
os.environ.setdefault("OMP_NUM_THREADS", "5")

import numpy as np
import torch
import argparse
 
from perturbation_benchmark.data.sen1floods11 import load_flood_data
from perturbation_benchmark.data.preprocessing import InMemoryDataset, preprocess_eval_data
from perturbation_benchmark.models.builder import load_model
from perturbation_benchmark.training.evaluator import evaluate
from perturbation_benchmark.visualization.convergence import generate_convergence_plots
from perturbation_benchmark.visualization.predictions import  save_prediction_images

def get_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", default="unet", type=str, choices=["unet", "segformer"])
    parser.add_argument("--variant", default="B2", type=str, choices=["B0", "B1", "B2", "B3", "B4", "B5"],)

    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch-size", default=8, type=int)

    parser.add_argument("--dataset-path")
    parser.add_argument("--results-dir")
    parser.add_argument("--checkpoint-dir", default="checkpoints/")
    parser.add_argument("--gpu", default=1, type=int)
    parser.add_argument("--num-workers", default=1, type=int)

    return parser.parse_args()
 
def main():
    args = get_arguments()
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")
 
    # ── Paths ─────────────────────────────────────────────────────────────────
    model_name     = f"{args.model}_{args.variant if args.model == 'segformer' else ''}_{args.epochs}epochs"
    checkpoint_path = os.path.join(args.checkpoint_dir, f"{model_name}.pt")
    stats_path      = os.path.join(args.checkpoint_dir, f"{model_name}_stats.npy")
    results_dir     = args.results_dir
    pred_dir        = os.path.join(results_dir, "predictions")
 
    # ── Load model ────────────────────────────────────────────────────────────
    device = torch.device(f"cuda:{args.gpu}")
    model = load_model(model_name=args.model, variant=args.variant, checkpoint_path=args.checkpoint, device=device)

    print(f"Loaded checkpoint from {checkpoint_path}")
 
    # ── Load test data ────────────────────────────────────────────────────────
    print("\nLoading test data ...")
    test_data, test_filenames = load_flood_data(args.dataset_path, "flood_test_data.csv", "Test")
    test_dataset = InMemoryDataset(test_data, preprocess_eval_data)
    test_loader  = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
 
    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("Evaluating ...")
    test_metrics, test_outputs = evaluate(network=model, eval_loader=test_loader, criterion=None, device=device)
    print(f"Test IoU: {test_metrics['iou']:.4f} | Bal. Acc.: {test_metrics['accuracy']:.4f}")
 
    # ── Convergence plot ──────────────────────────────────────────────────────
    if os.path.exists(stats_path):
        stats = np.load(stats_path, allow_pickle=True).item()
        generate_convergence_plots(train_stats=stats["train"], 
                                   val_stats=stats["val"], 
                                   save_directory=results_dir, 
                                   run_name=model_name,)
    else:
        print(f"No training stats found at {stats_path} — skipping convergence plot.")
        print(f"(Stats are saved automatically during training in main.py)")
 
    # ── Save prediction images ────────────────────────────────────────────────
    test_preds = np.argmax(test_outputs, axis=1)
    save_prediction_images(test_data, test_preds,
                           save_directory=pred_dir,
                           save_sar=False,
                           save_label=False,
                           save_pred=True,)
 
 
if __name__ == "__main__":
    main()
 