import os

from plotly.subplots import make_subplots
import plotly.graph_objects as go
 
 # ── Convergence plot ──────────────────────────────────────────────────────────
 
def generate_convergence_plots(train_stats, val_stats, save_directory, run_name):
    """
    Save a 3-panel convergence plot (loss / IoU / balanced accuracy) as a PDF.
 
    Args:
        train_stats   : dict with keys 'losses', 'ious', 'accuracies'
        val_stats     : dict with keys 'losses', 'ious', 'accuracies'
        save_directory: folder to save the PDF
        run_name      : identifier added to filename, e.g. 'unet_100epochs'
    """
    os.makedirs(save_directory, exist_ok=True)
    figure = make_subplots(rows=3, cols=1)
 
    figure.add_trace(go.Scatter(y=val_stats["losses"],       name="Val Loss",
                                line=go.scatter.Line(color="#025464"), legendgroup="1"), row=1, col=1)
    figure.add_trace(go.Scatter(y=train_stats["losses"],     name="Train Loss",
                                line=go.scatter.Line(color="#025464"), opacity=0.5, legendgroup="1"), row=1, col=1)
    figure.add_trace(go.Scatter(y=val_stats["ious"],         name="Val IoU",
                                line=go.scatter.Line(color="#E57C23"), legendgroup="2"), row=2, col=1)
    figure.add_trace(go.Scatter(y=train_stats["ious"],       name="Train IoU",
                                line=go.scatter.Line(color="#E57C23"), opacity=0.5, legendgroup="2"), row=2, col=1)
    figure.add_trace(go.Scatter(y=val_stats["accuracies"],   name="Val Bal. Acc.",
                                line=go.scatter.Line(color="#917FB3"), legendgroup="3"), row=3, col=1)
    figure.add_trace(go.Scatter(y=train_stats["accuracies"], name="Train Bal. Acc.",
                                line=go.scatter.Line(color="#917FB3"), opacity=0.5, legendgroup="3"), row=3, col=1)
 
    figure.update_layout(
        title_text=f"Training Convergence — {run_name}",
        height=800, width=1200,
        yaxis1_title="Loss",
        yaxis2_title="IoU",
        yaxis3_title="Bal. Accuracy",
        xaxis3_title="Epoch",
        legend_tracegroupgap=190
    )
 
    path = os.path.join(save_directory, f"convergence_{run_name}.html")
    figure.write_html(path)
    print(f"Convergence plot saved -> {path}")
