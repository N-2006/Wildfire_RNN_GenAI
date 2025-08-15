import numpy as np
import wildfire_tool as wt
import torch
import torch.nn as nn
from unittest.mock import patch
import pytest


def test_set_device_cpu():
    assert wt.set_device() == "cpu"


@patch("torch.cuda.is_available", return_value=True)
@patch("torch.cuda.device_count", return_value=2)
@patch("torch.cuda.get_device_name", return_value="Fake GPU")
def test_set_device_gpu(
    mock_is_available, mock_device_count, mock_get_device_name
):
    assert wt.set_device("cuda", 1) == "cuda:1"


@patch("torch.cuda.is_available", return_value=False)
@patch("torch.cuda.device_count", return_value=0)
def test_set_device_no_gpu(mock_is_available, mock_device_count):
    assert wt.set_device("cuda") == "cpu"


@patch("torch.cuda.is_available", return_value=True)
@patch("torch.cuda.device_count", return_value=1)
@patch("torch.cuda.get_device_name", return_value="Fake GPU")
def test_set_device_invalid_index(
    mock_is_available, mock_device_count, mock_get_device_name
):
    assert wt.set_device("cuda", 2) == "cuda:0"


def test_mse():
    # Test case 1: Identical arrays should return 0
    a1 = np.array([1, 2, 3, 4, 5])
    b1 = np.array([1, 2, 3, 4, 5])
    assert wt.mse(a1, b1) == 0.0

    # Test case 2: Known difference between arrays
    a2 = np.array([1, 2, 3, 4, 5])
    b2 = np.array([2, 3, 4, 5, 6])
    expected_output2 = 1.0
    assert wt.mse(a2, b2) == expected_output2

    # Test case 3: Arrays with negative values
    a3 = np.array([-1, -2, -3, -4, -5])
    b3 = np.array([-2, -3, -4, -5, -6])
    expected_output3 = 1.0
    assert wt.mse(a3, b3) == expected_output3

    # Test case 4: Arrays with a mix of positive and negative values
    a4 = np.array([1, -2, 3, -4, 5])
    b4 = np.array([2, -3, 4, -5, 6])
    expected_output4 = 1.0
    assert wt.mse(a4, b4) == expected_output4

    # Test case 5: Larger arrays
    np.random.seed(0)
    a5 = np.random.randn(1000)
    b5 = a5 + np.random.normal(0, 1, 1000)
    expected_output5 = np.mean((a5 - b5) ** 2)
    assert np.allclose(wt.mse(a5, b5), expected_output5)


@pytest.fixture
def setup_decoder():
    output_shape = (1, 28, 28)
    return MockDecoder(output_shape)


def test_generate_new_images_basic(setup_decoder):
    decoder = setup_decoder
    device = torch.device("cpu")
    generated_images = wt.generate_new_images(
        decoder, 0.0, 1.0, device, num_images=10
    )

    assert generated_images.shape == (10, 1, 28, 28)
    assert isinstance(generated_images, np.ndarray)


class MockDecoder(nn.Module):
    def __init__(self, output_shape):
        super(MockDecoder, self).__init__()
        self.output_shape = output_shape

    def forward(self, z):
        batch_size = z.shape[0]
        return torch.randn(batch_size, *self.output_shape)


def test_generate_new_images_custom_mu_std(setup_decoder):
    decoder = setup_decoder
    device = torch.device("cpu")
    generated_images = wt.generate_new_images(
        decoder, 5.0, 2.0, device, num_images=10
    )

    assert generated_images.shape == (10, 1, 28, 28)
    assert isinstance(generated_images, np.ndarray)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is not available"
)
def test_generate_new_images_gpu(setup_decoder):
    decoder = setup_decoder
    device = torch.device("cuda")
    generated_images = wt.generate_new_images(
        decoder, 0.0, 1.0, device, num_images=10
    )

    assert generated_images.shape == (10, 1, 28, 28)
    assert isinstance(generated_images, np.ndarray)
