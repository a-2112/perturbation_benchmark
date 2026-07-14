"""
Incremental Deletion evaluation for attribution maps.
 
Two classes:
  - PerturbationTester: finds the best imputation scale per image (optional, mainly for gaussian)
  - IncrementalDeletion: progressively deletes the most relevant pixels and measures Dice drop
 
Based on the Remove-and-Debias (RoAD) approach:
  Rong et al., "A Consistent and Efficient Evaluation Strategy for Attribution Methods", ICML 2022.
"""
 
import os
 
import numpy as np
import scipy as scp
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
 
 
class IncrementalDeletion:
    """
    Progressively delete the most important pixels (guided by attribution maps)
    and measure how the model's Dice score degrades.
    """
 
    def __init__(self, model, criterion, imputation_method, device="cuda"):
        self.model = model
        self.criterion = criterion
        self.imputation_method = imputation_method
        self.device = device
 
    def __call__(self, input_data, label, heatmaps,
                 percentage_range=(0, 1, 21), random_samples=10):
        """
        Run incremental deletion for one image.
 
        Args:
            input_data:  (1, C, H, W) tensor
            label:       (1, 1, H, W) tensor
            heatmaps:    dict {method_name: (1, 1, H, W) numpy array}
            percentage_range: (start, stop, n_steps) for deletion percentages
            random_samples:   number of random seeds for Monte Carlo averaging
 
        Returns:
            scores_dict: {method: (mean_scores, std_scores)}
            auc_dict:    {method: (auc_mean, auc_std)}
            percentages: 1-D numpy array
        """
        scores_dict = {}
 
        # Convert heatmaps to tensors on device
        heatmaps_tensor = {}
        for key, value in heatmaps.items():
            heatmaps_tensor[key] = torch.from_numpy(value).to(self.device)
 
        input_data = input_data.to(self.device)
        label = label.to(self.device)
 
        with torch.no_grad():
            original_prediction = self.model(input_data)
 
        for method_name, heatmap in heatmaps_tensor.items():
            scores = np.zeros((random_samples, percentage_range[2]))
 
            for j in range(random_samples):
                new_inputs, percentages = self._get_interpolated_inputs(
                    input_data, heatmap[0], percentage_range, label=label)
 
                for k, perturbed in enumerate(new_inputs):
                    with torch.no_grad():
                        pred = self.model(perturbed.unsqueeze(0))
 
                    score, _, _, _, _ = self.criterion(
                        pred, label, original_prediction)
                    scores[j, k] = score
 
            scores_dict[method_name] = scores
 
        scores_dict = self._calculate_means_and_stds(scores_dict)
        auc_dict = self._calculate_auc_dict(scores_dict, percentages)
 
        return scores_dict, auc_dict, percentages
 
    def _get_interpolated_inputs(self, input_data, heatmap, percentage_range, label=None):
        """Generate progressively obfuscated inputs guided by the heatmap."""
        percentages = torch.linspace(
            percentage_range[0], percentage_range[1], percentage_range[2])
        percentages = percentages.to(input_data.dtype).to(self.device)
        heatmap = heatmap.to(input_data.dtype).to(self.device)
 
        thresholds = torch.quantile(heatmap, 1 - percentages)
        percentages_np = percentages.cpu().numpy()
        thresholds = thresholds.view(-1, 1, 1, 1)
        masks = (heatmap > thresholds).to(self.device)
 
        if label is not None:
            interpolated = self.imputation_method(input_data, label=label.to(self.device))
        else:
            interpolated = self.imputation_method(input_data)
 
        interpolated = interpolated.to(self.device)
        new_inputs = torch.where(masks, interpolated, input_data)
 
        return new_inputs, percentages_np
 
    def plot_score_curve(self, percentages, scores_dict, auc_dict, plot_path):
        """Save a Dice-vs-deletion-percentage plot."""
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
 
        cmap = plt.get_cmap("tab20b")
        palette = cmap.colors
        color_ids = [0, 13, 17, 5, 9, 1, 14, 18, 6, 10]
        colors = [palette[i % len(palette)] for i in color_ids]
 
        fig, ax = plt.subplots(figsize=(12, 8))
 
        for (method, (scores_mean, scores_std)), color in zip(scores_dict.items(), colors):
            auc_mean, auc_std = auc_dict[method]
            label = f"{method} (AUC: {auc_mean:.3f} ± {auc_std:.3f})"
 
            ax.plot(percentages * 100, scores_mean, marker="x", color=color, label=label)
            ax.fill_between(percentages * 100,
                            scores_mean - scores_std,
                            scores_mean + scores_std,
                            color=color, alpha=0.1)
 
        ax.set_xlabel("Top x% of most relevant features perturbed [%]")
        ax.set_ylabel("Dice Coefficient")
        ax.set_xlim(0, percentages[-1] * 100)
        ax.set_ylim(0, 1)
        ax.grid(True)
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)
 
    @staticmethod
    def _calculate_means_and_stds(scores_dict):
        result = {}
        for method, scores in scores_dict.items():
            scores = np.asarray(scores)
            result[method] = (scores.mean(axis=0), scores.std(axis=0))
        return result
 
    def _calculate_auc_dict(self, scores_dict, percentages):
        auc_dict = {}
        for key, (scores_mean, scores_std) in scores_dict.items():
            auc_mean, auc_std = self._get_auc_with_uncertainty(
                percentages, scores_mean, scores_std)
            auc_dict[key] = (auc_mean, auc_std)
        return auc_dict
 
    @staticmethod
    def _get_auc_with_uncertainty(percentages, scores_mean, scores_std, n_samples=100):
        samples = np.random.normal(scores_mean, scores_std, (n_samples, len(scores_mean)))
        aucs = np.array([scp.integrate.trapezoid(s, percentages) for s in samples])
        aucs_normalized = aucs / (percentages[-1] - percentages[0])
        return float(np.mean(aucs_normalized)), float(np.std(aucs_normalized))
 
 
class PerturbationTester:
    """
    Test different imputation scales to find the one whose deletion curve
    best matches the ideal linear decay (score = 1 - percentage).
    Mainly useful for gaussian imputation; for class_conditional, scale=1.0 is fine.
    """
 
    def __init__(self, model, criterion, imputation_method, device="cuda"):
        self.model = model
        self.criterion = criterion
        self.imputation_method = imputation_method
        self.device = device
 
    def __call__(self, input_data, label,
                 scales=(0.5, 1, 2, 4, 7, 10),
                 percentage_points=15, num_samples=10):
        """
        Test multiple scales and return per-scale (mean, std) score curves.
 
        Returns:
            scores_dict: {scale: (means, stds)}
            percentages: 1-D tensor
        """
        scores_dict = {}
        percentages = torch.linspace(0, 1, percentage_points)
 
        input_data = input_data.to(self.device)
        label = label.to(self.device)
 
        with torch.no_grad():
            original_prediction = self.model(input_data)
 
        for scale in scales:
            scores = np.zeros((num_samples, percentage_points))
 
            for i in range(num_samples):
                new_inputs = self._get_interpolated_inputs(
                    input_data, percentages, scale, label=label)
 
                for j, batch in enumerate(new_inputs):
                    with torch.no_grad():
                        new_pred = self.model(batch.to(self.device))
                    scores[i, j], _, _, _, _ = self.criterion(
                        new_pred, label, original_prediction)
 
            scores_dict[scale] = (np.mean(scores, axis=0), np.std(scores, axis=0))
 
        return scores_dict, percentages
 
    def _get_interpolated_inputs(self, input_data, percentages, scale, label=None):
        input_cpu = input_data.cpu()
        random_heatmap = torch.rand_like(input_cpu).unsqueeze(0)
        percentages_f = percentages.to(torch.float32)
        thresholds = torch.quantile(random_heatmap, 1 - percentages_f)
        thresholds = thresholds.view(-1, 1, 1, 1, 1)
        masks = (random_heatmap > thresholds)
 
        self.imputation_method.scale = scale
        if label is not None:
            interpolated = self.imputation_method(input_cpu, label=label.cpu())
        else:
            interpolated = self.imputation_method(input_cpu)
 
        return torch.where(masks, interpolated, input_cpu)
 
    def get_best_scale(self, scores_dict, percentages):
        """Return the scale whose curve is closest (MSE) to the ideal linear decay."""
        if isinstance(percentages, torch.Tensor):
            percentages = percentages.cpu().numpy()
 
        perfect = 1 - percentages
        best_scale, best_mse = None, np.inf
 
        for scale, (means, _) in scores_dict.items():
            mse = np.mean((means - perfect) ** 2)
            if mse < best_mse:
                best_mse = mse
                best_scale = scale
 
        return best_scale
 
    def plot_score_curves(self, scores_dict, percentages, plot_path):
        """Plot calibration curves for all tested scales."""
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
 
        if isinstance(percentages, torch.Tensor):
            percentages = percentages.cpu().numpy()
 
        perfect = 1 - percentages
        best_scale = self.get_best_scale(scores_dict, percentages)
 
        colormap = plt.cm.viridis
        colors = [colormap(i) for i in np.linspace(0, 1, len(scores_dict))]
 
        fig, ax = plt.subplots(figsize=(9, 9))
 
        for (scale, (means, stds)), color in zip(scores_dict.items(), colors):
            ax.plot(percentages * 100, means, label=f"Scale: {scale}", color=color)
            ax.fill_between(percentages * 100, means - stds, means + stds,
                            alpha=0.3, color=color)
 
        ax.plot(percentages * 100, perfect, label="Ideal", linestyle="--",
                color="red", linewidth=2)
 
        ax.set_xlabel("Top x% of random heatmap regions obfuscated [%]")
        ax.set_ylabel("Dice Coefficient")
        ax.grid(True)
 
        legend = ax.legend(loc="lower left", ncol=2)
        for text in legend.get_texts():
            if text.get_text() == f"Scale: {best_scale}":
                text.set_bbox(dict(facecolor="white", edgecolor="red",
                                   boxstyle="round,pad=0.3"))
 
        fig.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)
 