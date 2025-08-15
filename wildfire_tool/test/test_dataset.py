import numpy as np
import wildfire_tool as wt
import torch


def test_RollingWindowDataset():
    # Test case 1: Basic functionality
    images = np.random.rand(
        200, 64, 64, 3
    )  # 200 images of size 64x64 with 3 channels
    dataset = wt.RollingWindowDataset(images, sequence_length=5, step=1)
    assert len(dataset) == (100 - (5 - 1)) * 2  # 2 blocks of 100 images each

    X, y = dataset[0]
    assert X.shape == (1, 4, 64, 64, 3)
    assert y.shape == (1, 64, 64, 3)

    # Test case 2: Different sequence length and step
    dataset = wt.RollingWindowDataset(images, sequence_length=10, step=2)
    assert len(dataset) == (100 - (10 - 1) * 2) * 2

    X, y = dataset[0]
    assert X.shape == (1, 9, 64, 64, 3)
    assert y.shape == (1, 64, 64, 3)

    # Test case 3: Applying a transform
    def transform(sequence):
        return sequence / 255.0  # Normalize sequence

    dataset = wt.RollingWindowDataset(
        images, sequence_length=5, step=1, transform=transform
    )
    X, y = dataset[0]
    assert torch.all(X <= 1.0)
    assert torch.all(y <= 1.0)


def test_prepare_data_loaders():
    # Test case 1: Basic functionality with default parameters
    train_data = np.random.rand(100, 10)
    train_loader, val_loader = wt.prepare_data_loaders(train_data)

    assert len(train_loader.dataset) == 80  # 80% of 100
    assert len(val_loader.dataset) == 20  # 20% of 100
    assert train_loader.batch_size == 16
    assert val_loader.batch_size == 16

    # Ensure data loaders return batches of the correct size
    for batch in train_loader:
        assert batch[0].shape[0] <= 16

    for batch in val_loader:
        assert batch[0].shape[0] <= 16

    # Test case 2: Custom batch size and validation split
    batch_size = 10
    val_split = 0.3
    train_loader, val_loader = wt.prepare_data_loaders(
        train_data, batch_size=batch_size, val_split=val_split
    )

    assert len(train_loader.dataset) == 70  # 70% of 100
    assert len(val_loader.dataset) == 30  # 30% of 100
    assert train_loader.batch_size == batch_size
    assert val_loader.batch_size == batch_size

    # Ensure data loaders return batches of the correct size
    for batch in train_loader:
        assert batch[0].shape[0] <= batch_size

    for batch in val_loader:
        assert batch[0].shape[0] <= batch_size
