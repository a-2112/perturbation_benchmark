import os

import numpy as np
import rasterio
import csv
import torch
from collections.abc import Sequence

from perturbation_benchmark.data.preprocessing import normalize_sar_batch


def get_flood_array(fname):
    return rasterio.open(fname).read()


def download_flood_water_data_from_list(l, desc_label):
    flood_data = []
    for (s1_image_path, label_path) in l:
        if not os.path.exists(s1_image_path):
            continue
        arr_x_s1 = np.nan_to_num(get_flood_array(s1_image_path))
        arr_x_s1 = np.clip(arr_x_s1, -50, 1)
        arr_x_s1 = (arr_x_s1 + 50) / 51

        arr_y = get_flood_array(label_path)
        arr_y[arr_y == -1] = 255

        if np.all(arr_y == 255):
            continue

        flood_data.append((torch.tensor(arr_x_s1), torch.tensor(arr_y).squeeze()))

    return flood_data


def load_flood_data(root_path, split_type_filename, desc_label):
    split_path = os.path.join(root_path, 'splits', 'flood_handlabeled', split_type_filename)
    s1_image_path = os.path.join(root_path, 'data', 'flood_events', 'HandLabeled', 'S1Hand/') #local: 'S1Hand\\', server: 'S1Hand/'
    label_path = os.path.join(root_path, 'data','flood_events', 'HandLabeled', 'LabelHand/') #local: LabelHand\\', server: 'LabelHand/'
    files = []
    with open(split_path) as f:
        for line in csv.reader(f):
            files.append(tuple((s1_image_path + line[0], label_path + line[1])))

    image_files_without_path = [file[0].split("/")[len(file[0].split("/")) - 1] for file in files]
    return download_flood_water_data_from_list(files, desc_label), image_files_without_path


def load_flood_split_tensors(
    root_path,
    split_filename,
    indices: Sequence[int] | None = None,
):
    """
    Load a Sen1Floods11 split as stacked tensors.
    """
    instances, filenames = load_flood_data(
        root_path,
        split_filename,
        split_filename,
    )

    if indices is not None:
        invalid_indices = [
            index
            for index in indices
            if index < 0 or index >= len(instances)
        ]

        if invalid_indices:
            raise IndexError(
                f"Invalid image indices: {invalid_indices}. "
                f"The split contains {len(instances)} images."
            )

        instances = [instances[index] for index in indices]
        filenames = [filenames[index] for index in indices]

    images = torch.stack(
        [image.float() for image, _ in instances]
    )

    labels = torch.stack(
        [label.long() for _, label in instances]
    )

    return images, labels, filenames


def load_normalized_flood_split(
    root_path,
    split_filename,
    indices: Sequence[int] | None = None,
):
    """
    Load and normalize a Sen1Floods11 split.
    """
    images, labels, filenames = load_flood_split_tensors(
        root_path=root_path,
        split_filename=split_filename,
        indices=indices,
    )

    images = normalize_sar_batch(images)

    return images, labels, filenames