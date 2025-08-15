# wildfire_tool/dataset.py

import torch
import numpy as np

from torch.utils.data import Dataset
from torch.utils.data import DataLoader, TensorDataset, random_split


class RollingWindowDataset(Dataset):
    """
    A custom dataset class for creating rolling window sequences
      from a collection of images.

    Parameters
    ----------
    images : np.ndarray
        Array of images.
    sequence_length : int
        Length of the sequences to be generated.
    step : int
        Step size between the start of each sequence.
    transform : callable, optional
        Optional transform to be applied on a sequence.

    Attributes
    ----------
    images : np.ndarray
        Array of images.
    sequence_length : int
        Length of the sequences to be generated.
    step : int
        Step size between the start of each sequence.
    transform : callable, optional
        Optional transform to be applied on a sequence.
    indices : list of list of int
        List of indices representing the start of each sequence.

    Methods
    -------
    _create_indices():
        Creates indices for the rolling window sequences.
    __len__():
        Returns the total number of sequences.
    __getitem__(idx):
        Returns a single sequence and its corresponding label.
    """

    def __init__(self, images, sequence_length, step, transform=None):
        self.images = images
        self.sequence_length = sequence_length
        self.step = step
        self.transform = transform
        self.indices = self._create_indices()

    def _create_indices(self):
        indices = []
        num_images = self.images.shape[0]
        # create indices in every 100 frames
        for block_start in range(0, num_images, 100):
            for start in range(self.step):
                for i in range(
                    start,
                    100 - (self.sequence_length - 1) * self.step,
                    self.step,
                ):
                    sequences = [
                        block_start + i + j * self.step
                        for j in range(self.sequence_length)
                    ]
                    if sequences[-1] < block_start + 100:
                        indices.append(sequences)
        return indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        indices = self.indices[idx]
        sequence = self.images[indices]
        sequence = torch.tensor(sequence, dtype=torch.float32)
        if self.transform:
            sequence = self.transform(sequence)
        X = sequence[:-1].unsqueeze(0)
        y = sequence[-1].unsqueeze(0)
        return X, y


# Prepare data loaders
def prepare_data_loaders(train, batch_size=16, val_split=0.2):
    """
    Prepares data loaders for training and validation datasets.

    Parameters
    ----------
    train : np.ndarray or torch.Tensor
        The training data.
    batch_size : int, optional
        The number of samples per batch. Defaults to 16.
    val_split : float, optional
        The fraction of the dataset to be used for validation. Defaults to 0.2.

    Returns
    -------
    tuple of DataLoader
        Data loaders for the training and validation datasets.
    """
    train_tensor = torch.Tensor(train).unsqueeze(1)
    dataset = TensorDataset(train_tensor)

    val_size = int(val_split * len(dataset))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def load_flatten_data(data_path):
    """
    Load data from a given file path and flatten it.

    Parameters
    ----------
    data_path : str
        The file path to the data file.

    Returns
    -------
    tuple of np.ndarray
        A tuple containing the original data and the flattened data.
    """
    # Load the data
    data = np.load(data_path)

    # Flatten the data
    data_flatten = data.reshape(data.shape[0], -1)

    return data, data_flatten
