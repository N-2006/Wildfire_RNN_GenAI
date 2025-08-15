import numpy as np
import wildfire_tool as wt
import torch
import torch.nn as nn
import pytest
from unittest.mock import patch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


def test_convlstmcell_forward():
    batch_size = 8
    in_channels = 3
    out_channels = 16
    height, width = 64, 64

    cell = wt.ConvLSTMCell(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=3,
        padding=1,
        activation="tanh",
        frame_size=(height, width),
    )

    X = torch.randn(batch_size, in_channels, height, width)
    H_prev = torch.randn(batch_size, out_channels, height, width)
    C_prev = torch.randn(batch_size, out_channels, height, width)

    H, C = cell(X, H_prev, C_prev)

    assert H.shape == (batch_size, out_channels, height, width)
    assert C.shape == (batch_size, out_channels, height, width)


def test_seq2seq_initialization():
    model = wt.Seq2Seq(
        num_channels=1,
        num_kernels=16,
        kernel_size=3,
        padding=1,
        activation="tanh",
        frame_size=(256, 256),
        num_layers=3,
        seq_len=4,
    )
    assert isinstance(model, wt.Seq2Seq)
    assert len(model.sequential) == 6  # 3 ConvLSTM + 3 BatchNorm


def test_seq2seq_forward():
    model = wt.Seq2Seq(
        num_channels=1,
        num_kernels=16,
        kernel_size=3,
        padding=1,
        activation="tanh",
        frame_size=(256, 256),
        num_layers=3,
        seq_len=4,
    )
    input_tensor = torch.randn(
        1, 1, 4, 256, 256
    )  # (batch, channel, seq_len, H, W)
    output = model(input_tensor)
    assert output.shape == (1, 1, 256, 256)  # (batch, channel, H, W)


def test_seq2seq_prediction():
    model = wt.Seq2Seq(
        num_channels=1,
        num_kernels=16,
        kernel_size=3,
        padding=1,
        activation="tanh",
        frame_size=(256, 256),
        num_layers=3,
        seq_len=4,
    )
    input_seq = np.random.rand(4, 256, 256)
    prediction = model.predict_convlstm(input_seq)
    assert prediction.shape == (1, 1, 256, 256)


def test_seq2seq_load():
    model = wt.Seq2Seq(
        num_channels=1,
        num_kernels=16,
        kernel_size=3,
        padding=1,
        activation="tanh",
        frame_size=(256, 256),
        num_layers=3,
        seq_len=4,
    )
    # Mocking the torch.load function to avoid file I/O during the test
    with patch("torch.load", return_value=model.state_dict()):
        model.load("dummy_path")
        assert model.state_dict() is not None


def test_encoder_initialization():
    encoder = wt.Encoder()
    assert isinstance(encoder, wt.Encoder)


def test_decoder_initialization():
    decoder = wt.Decoder()
    assert isinstance(decoder, wt.Decoder)


def test_encoder_forward():
    encoder = wt.Encoder()
    input_tensor = torch.randn(
        8, 1, 256, 256
    )  # Batch size 8, 1 channel, 256x256 images
    z, mu, logvar = encoder(input_tensor)
    assert z.shape == (8, 128)
    assert mu.shape == (8, 128)
    assert logvar.shape == (8, 128)


def test_decoder_forward():
    decoder = wt.Decoder()
    z = torch.randn(8, 128)  # Batch size 8, 128-dimensional latent vector
    output = decoder(z)
    assert output.shape == (8, 1, 256, 256)


def test_reparameterization():
    encoder = wt.Encoder()
    mu = torch.zeros(8, 128)
    logvar = torch.zeros(8, 128)
    z = encoder.reparameterize(mu, logvar)
    assert z.shape == (8, 128)


def test_loss_function_edge_cases():
    x = torch.zeros(8, 1, 256, 256)  # Original input with zeros
    recon_x = torch.sigmoid(torch.randn(8, 1, 256, 256))  # Reconstructed input
    mu = torch.zeros(8, 128)
    logvar = torch.zeros(8, 128)

    loss = wt.loss_function(recon_x, x, mu, logvar)
    assert loss.item() > 0

    x = torch.ones(8, 1, 256, 256)  # Original input with ones
    recon_x = torch.sigmoid(torch.randn(8, 1, 256, 256))  # Reconstructed input
    mu = torch.ones(8, 128)
    logvar = torch.ones(8, 128)

    loss = wt.loss_function(recon_x, x, mu, logvar)
    assert loss.item() > 0


def test_train_vae():
    # Create a dummy dataset
    train_data = torch.zeros(100, 1, 256, 256)
    val_data = torch.zeros(20, 1, 256, 256)
    train_loader = DataLoader(
        TensorDataset(train_data), batch_size=10, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(val_data), batch_size=10, shuffle=False
    )

    # Initialize the model
    encoder = wt.Encoder()
    decoder = wt.Decoder()
    device = torch.device("cpu")

    # Train the VAE
    train_losses, val_losses = wt.train_vae(
        encoder,
        decoder,
        train_loader,
        val_loader,
        device,
        num_epochs=1,
        lr=1e-3,
    )

    # Check if losses are recorded for each epoch
    assert len(train_losses) == 1
    assert len(val_losses) == 1
    assert all(isinstance(loss, float) for loss in train_losses)
    assert all(isinstance(loss, float) for loss in val_losses)

    # Check if the losses decrease (not strictly required but
    # generally expected)
    assert train_losses[-1] <= train_losses[0]
    assert val_losses[-1] <= val_losses[0]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is not available"
)
def test_train_vae_gpu():
    # Create a dummy dataset
    train_data = torch.randn(100, 1, 256, 256)
    val_data = torch.randn(20, 1, 256, 256)
    train_loader = DataLoader(
        TensorDataset(train_data), batch_size=10, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(val_data), batch_size=10, shuffle=False
    )

    # Initialize the model
    encoder = wt.Encoder()
    decoder = wt.Decoder()
    device = torch.device("cuda")

    # Train the VAE
    train_losses, val_losses = wt.train_vae(
        encoder,
        decoder,
        train_loader,
        val_loader,
        device,
        num_epochs=1,
        lr=1e-3,
    )

    # Check if losses are recorded for each epoch
    assert len(train_losses) == 1
    assert len(val_losses) == 1
    assert all(isinstance(loss, float) for loss in train_losses)
    assert all(isinstance(loss, float) for loss in val_losses)

    # Check if the losses decrease (not strictly required
    # but generally expected)
    assert train_losses[-1] <= train_losses[0]
    assert val_losses[-1] <= val_losses[0]
