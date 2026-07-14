import torch
import kornia.augmentation as K

from perturbation_benchmark.config import SEN1FLOODS11_MEAN, SEN1FLOODS11_STD

"""
Create the InMemoryDataset and apply necessary proprocessing.
"""

def normalize_sar_batch(images):
    """
    Normalize a batch of Sen1Floods11 SAR images.
    """
    if images.ndim != 4:
        raise ValueError(
            "Expected images with shape (N, C, H, W), "
            f"but received {tuple(images.shape)}."
        )

    images = images.float()

    mean = torch.tensor(SEN1FLOODS11_MEAN, dtype=images.dtype, device=images.device).view(1, -1, 1, 1)
    std = torch.tensor(SEN1FLOODS11_STD, dtype=images.dtype, device=images.device).view(1, -1, 1, 1)

    return (images - mean) / std


def normalize_sar_image(image):
    """
    Normalize one Sen1Floods11 SAR image.
    """
    if image.ndim != 3:
        raise ValueError(
            "Expected image with shape (C, H, W), "
            f"but received {tuple(image.shape)}."
        )

    return normalize_sar_batch(image.unsqueeze(0)).squeeze(0)

class InMemoryDataset(torch.utils.data.Dataset):
    """
    Wraps a list of (image, label) tuples and applies a preprocessing function.
    """

    def __init__(self, data_list, preprocess_func):
        self.data_list = data_list
        self.preprocess_func = preprocess_func

    def __getitem__(self, i):
        return self.preprocess_func(self.data_list[i])

    def __len__(self):
        return len(self.data_list)


def further_process_labels(labels):
    """
    Rescale labels from [0, 1] float range to int class indices {0, 1, 255}.
    """

    if torch.sum(labels.gt(.003) * labels.lt(.004)):
        labels *= 255
    #labels = labels.round()
    
    return labels


def preprocess_train_data(data):
    """
    Preprocessing for training images (512x512).
        - Apply data augmnentation (random horizontal and vertical flips) to both images and labels consistenttly.
        - Normalize image channels.
        - Process labels to int class indices.
    """
    
    label = data[1]
    label = label.unsqueeze(0) if len(label.shape) == 2 else label
    
    image_and_label = torch.cat((data[0], label)).squeeze()

    image_and_label = K.RandomHorizontalFlip()(image_and_label).squeeze()
    image_and_label = K.RandomVerticalFlip()(image_and_label).squeeze()

    image = image_and_label[:2]
    image = normalize_sar_image(image)

    label = image_and_label[2:].squeeze()
    further_process_labels(label)

    return image, label


def preprocess_eval_data(data):
    """
    Preprocessing for validation and test images (512x512).
        - No data augmentation.
        - Normalize image channels.
        - Process label to int class indices.
    """
        
    image = data[0].clone()
    label = data[1].clone()
 
    image = normalize_sar_image(image)
    further_process_labels(label)
 
    return image, label

