import os

import numpy as np
from PIL import Image

 # ── Predictions ──────────────────────────────────────────────────────────

def apply_min_max_contrast_stretching(channel):
    """Stretch a single channel to [0, 255] for better visual contrast."""
    min_value = np.min(channel)
    max_value = np.max(channel)
    denom = (max_value - min_value) if max_value - min_value != 0 else 1
    return ((channel - min_value) / denom) * 255
 
 
def create_images_labels_predictions(data, outputs):
    """
    Convert SAR images, ground truth labels and model predictions to RGB arrays.
 
    Args:
        data   : list of (image_tensor, label_tensor)
        outputs: np.ndarray (N, H, W) — argmax predictions (0 or 1 per pixel)
 
    Returns:
        rgb_images             : list of (H, W, 3) uint8 arrays
        rgb_labels_ground_truth: list of (H, W, 3) uint8 arrays
        rgb_labels_prediction  : list of (H, W, 3) uint8 arrays
    """
    blue_color = np.array([116, 211, 250])
 
    rgb_images, rgb_labels_ground_truth = [], []
    for (sar_image, label) in data:
        sar_image = sar_image.numpy()
        label     = label.numpy()
 
        vv_channel   = apply_min_max_contrast_stretching(np.clip(sar_image[0] * 255, 128, 230))
        vh_channel   = apply_min_max_contrast_stretching(np.clip(sar_image[1] * 255, 77,  200))
        blue_channel = np.zeros_like(vv_channel)
        rgb_images.append(np.dstack((vv_channel, vh_channel, blue_channel)).astype(np.uint8))
 
        rgb_label = np.zeros((label.squeeze().shape[0], label.squeeze().shape[1], 3), dtype=np.uint8)
        rgb_label[label.squeeze() == 1]   = blue_color
        rgb_label[label.squeeze() == 255] = np.array([255, 255, 255])
        rgb_labels_ground_truth.append(rgb_label)
 
    rgb_labels_prediction = []
    for output in list(outputs):
        rgb_pred = np.zeros_like(rgb_images[0])
        rgb_pred[output == 1] = blue_color
        rgb_labels_prediction.append(rgb_pred)
 
    return rgb_images, rgb_labels_ground_truth, rgb_labels_prediction
 
 
def save_prediction_images(data, outputs, save_directory,
                           save_sar=True, save_label=True, save_pred=True):
    os.makedirs(save_directory, exist_ok=True)

    rgb_images, rgb_labels_gt, rgb_labels_pred = create_images_labels_predictions(data, outputs)

    for i in range(len(data)):
        if save_sar:
            Image.fromarray(rgb_images[i]).save(
                os.path.join(save_directory, f"image_{i}_sar.jpg"))
        if save_label:
            Image.fromarray(rgb_labels_gt[i]).save(
                os.path.join(save_directory, f"image_{i}_label.jpg"))
        if save_pred:
            Image.fromarray(rgb_labels_pred[i]).save(
                os.path.join(save_directory, f"image_{i}_pred.jpg"))

    print(f"Images saved -> {save_directory}/ ({len(data)} samples)")

