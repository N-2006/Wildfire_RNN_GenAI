# wildfire_tool/models.py

import numpy as np
import torch
import torch.nn as nn
from tqdm.notebook import tqdm
from livelossplot import PlotLosses
import matplotlib.pyplot as plt
import torch.nn.functional as F
from IPython.display import clear_output

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ConvLSTMCell(nn.Module):
    """
    A single ConvLSTM cell module.

    Parameters
    ----------
    in_channels : int
        Number of input channels.

    out_channels : int
        Number of output channels.

    kernel_size : int or tuple
        Size of the convolutional kernels.
        Can be an integer or a tuple of two integers.

    padding : int or tuple
        Padding added to the input data before applying convolution.
        Can be an integer
        or a tuple of two integers.

    activation : str
        Activation function to be used in the cell ("tanh" or "relu").

    frame_size : tuple
        Size of the input frames in the format (height, width).
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        padding,
        activation,
        frame_size,
    ):

        super(ConvLSTMCell, self).__init__()

        if activation == "tanh":
            self.activation = torch.tanh
        elif activation == "relu":
            self.activation = torch.relu

        # Idea adapted from https://github.com/ndrplz/ConvLSTM_pytorch
        self.conv = nn.Conv2d(
            in_channels=in_channels + out_channels,
            out_channels=4 * out_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

        # Initialize weights for Hadamard Products
        self.W_ci = nn.Parameter(torch.Tensor(out_channels, *frame_size))
        self.W_co = nn.Parameter(torch.Tensor(out_channels, *frame_size))
        self.W_cf = nn.Parameter(torch.Tensor(out_channels, *frame_size))

    def forward(self, X, H_prev, C_prev):
        """
        Performs forward pass through the ConvLSTM cell.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor of shape (batch_size, num_channels, height, width).
        H_prev : torch.Tensor
            Previous hidden state tensor of shape (batch_size, out_channels,
            height, width).
        C_prev : torch.Tensor
            Previous cell state tensor of shape (batch_size, out_channels,
            height, width).

        Returns
        -------
        tuple of torch.Tensor
            Current hidden state (H) and cell state (C) tensors, both of shape
            (batch_size, out_channels, height, width).

        """
        # Idea adapted from https://github.com/ndrplz/ConvLSTM_pytorch
        conv_output = self.conv(torch.cat([X, H_prev], dim=1))

        # Idea adapted from https://github.com/ndrplz/ConvLSTM_pytorch
        i_conv, f_conv, C_conv, o_conv = torch.chunk(
            conv_output, chunks=4, dim=1
        )

        input_gate = torch.sigmoid(i_conv + self.W_ci * C_prev)
        forget_gate = torch.sigmoid(f_conv + self.W_cf * C_prev)

        # Current Cell output
        C = forget_gate * C_prev + input_gate * self.activation(C_conv)

        output_gate = torch.sigmoid(o_conv + self.W_co * C)

        # Current Hidden State
        H = output_gate * self.activation(C)

        return H, C


class ConvLSTM(nn.Module):
    """
    Forward pass through the ConvLSTM cell for one time step.

    Parameters
    ----------
    X : torch.Tensor
        Input tensor for the current time step.

    H_prev : torch.Tensor
        Previous hidden state tensor.

    C_prev : torch.Tensor
        Previous cell state tensor.

    Returns
    -------
    torch.Tensor
        The current hidden state tensor.

    torch.Tensor
        The current cell state tensor.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        padding,
        activation,
        frame_size,
    ):

        super(ConvLSTM, self).__init__()

        self.out_channels = out_channels

        # We will unroll this over time steps
        self.convLSTMcell = ConvLSTMCell(
            in_channels,
            out_channels,
            kernel_size,
            padding,
            activation,
            frame_size,
        )

    def forward(self, X):
        """
        Performs forward pass through the ConvLSTM model.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor of shape (batch_size, num_channels, seq_len,
              height, width), representing a frame sequence.

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, out_channels, seq_len,
             height, width).
        """

        # Get the dimensions
        batch_size, _, seq_len, height, width = X.size()

        # Initialize output
        output = torch.zeros(
            batch_size,
            self.out_channels,
            seq_len,
            height,
            width,
            device=device,
        )

        # Initialize Hidden State
        H = torch.zeros(
            batch_size, self.out_channels, height, width, device=device
        )

        # Initialize Cell Input
        C = torch.zeros(
            batch_size, self.out_channels, height, width, device=device
        )

        # Unroll over time steps
        for time_step in range(seq_len):

            H, C = self.convLSTMcell(X[:, :, time_step], H, C)

            output[:, :, time_step] = H

        return output


class Seq2Seq(nn.Module):
    """
    A Seq2Seq neural network model for sequence-to-sequence
      tasks using ConvLSTM layers.

    Parameters
    ----------
    num_channels : int
        Number of input channels.

    num_kernels : int
        Number of ConvLSTM kernels (output channels) in each layer.

    kernel_size : int or tuple
        Size of the convolutional kernels. Can be an integer or a
          tuple of two integers.

    padding : int or tuple
        Padding added to the input data before applying convolution.
        Can be an integer
        or a tuple of two integers.

    activation : callable
        Activation function to be used in ConvLSTM layers.

    frame_size : tuple
        Size of the input frames in the format (height, width).

    num_layers : int
        Number of ConvLSTM layers in the model.
    """

    def __init__(
        self,
        num_channels,
        num_kernels,
        kernel_size,
        padding,
        activation,
        frame_size,
        num_layers,
        seq_len=4,
    ):

        super(Seq2Seq, self).__init__()
        self.sequential = nn.Sequential()
        self.seq_len = seq_len
        self.frames = frame_size

        # Add First layer (Different in_channels than the rest)
        self.sequential.add_module(
            "convlstm1",
            ConvLSTM(
                in_channels=num_channels,
                out_channels=num_kernels,
                kernel_size=kernel_size,
                padding=padding,
                activation=activation,
                frame_size=frame_size,
            ),
        )

        self.sequential.add_module(
            "batchnorm1", nn.BatchNorm3d(num_features=num_kernels)
        )

        # Add rest of the layers
        for layer in range(2, num_layers + 1):

            self.sequential.add_module(
                f"convlstm{layer}",
                ConvLSTM(
                    in_channels=num_kernels,
                    out_channels=num_kernels,
                    kernel_size=kernel_size,
                    padding=padding,
                    activation=activation,
                    frame_size=frame_size,
                ),
            )

            self.sequential.add_module(
                f"batchnorm{layer}", nn.BatchNorm3d(num_features=num_kernels)
            )

        # Add Convolutional Layer to predict output frame
        self.conv = nn.Conv2d(
            in_channels=num_kernels,
            out_channels=num_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

    def forward(self, X):
        """
        Forward pass through the Seq2Seq model.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor containing a sequence of frames.

        Returns
        -------
        torch.Tensor
            The predicted output frame after passing through the model.
        """
        # Forward propagation through all the layers
        output = self.sequential(X)

        # Return only the last output frame
        output = self.conv(output[:, :, -1])

        return nn.Sigmoid()(output)

    def train_convlstm(
        self, train_loader, val_loader, optim, criterion, device,
            num_epochs=10,
            saving_path="best_model.pth"
    ):
        """
        Train the Seq2Seq model for a specified number of epochs.

        Parameters
        ----------
        num_epochs : int
            The number of training epochs.

        train_loader : torch.utils.data.DataLoader
            DataLoader for the training dataset.

        val_loader : torch.utils.data.DataLoader
            DataLoader for the validation dataset.

        criterion : callable
            The loss function used for training and validation.

        optimizer : torch.optim.Optimizer
            The optimizer used for updating model parameters during training.

        device : torch.device
            The device (CPU or GPU) on which the training should be performed.

        Returns
        -------
        None
        """
        groups = {"Loss": ["train_loss", "val_Loss"]}
        liveloss = PlotLosses(groups=groups)
        best_val_loss = float('inf')

        for epoch in range(0, num_epochs):
            logs = {}

            train_loss = 0
            self.train()

            for input, target in tqdm(
                train_loader, unit="batch", total=len(train_loader)
            ):
                input, target = input.to(device), target.to(device)
                optim.zero_grad()
                output = self(input)
                # print(output.shape)
                loss = criterion(output, target)
                # print(loss)
                loss.backward()
                optim.step()
                train_loss += loss.item()
            train_loss /= len(train_loader.dataset)
            logs["train_loss"] = train_loss

            val_loss = 0
            self.eval()
            with torch.no_grad():
                for input, target in val_loader:
                    input, target = input.to(device), target.to(device)
                    output = self(input)
                    loss = criterion(output.flatten(), target.flatten())
                    val_loss += loss.item()
            val_loss /= len(val_loader.dataset)
            logs["val_Loss"] = val_loss
            liveloss.update(logs)
            liveloss.draw()

            # Save the model every 5 epochs
            if epoch % 5 == 0:
                torch.save(self.state_dict(), "model_{}.pth".format(epoch))
            # Save the model if the validation loss is the best seen so far
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.state_dict(), saving_path)

            print(
                "Epoch:{} Training Loss:{:.2f} \
                    Validation Loss:{:.2f}\n".format(
                    epoch, train_loss, val_loss
                )
            )

        print("Training Complete")

    def predict_convlstm(self, input_seq):
        """
        Predict using the ConvLSTM model for a given input sequence.

        Parameters
        ----------
        input_seq : np.ndarray or torch.Tensor
            The input sequence to the ConvLSTM model. It should be a NumPy
            array or a Torch tensor with the shape (seq_len, frames[0],
            frames[1]) or (1, 1, seq_len, frames[0], frames[1]).

        Returns
        -------
        np.ndarray
            The predicted observations from the ConvLSTM model.

        Raises
        ------
        ValueError
            If the input_seq is not a NumPy array or a Torch tensor.
            If the input_seq does not have the correct shape.
        """
        if type(input_seq) == np.ndarray:
            input_seq = torch.tensor(input_seq, dtype=torch.float32)
        elif type(input_seq) == torch.Tensor:
            input_seq = input_seq.type(torch.float32)
        else:
            raise ValueError("Input should be a numpy array or torch tensor")

        # Ensure input is in the correct shape (1, 1, 4, 256, 256)
        if input_seq.shape == (self.seq_len, self.frames[0], self.frames[1]):
            input_seq = input_seq.unsqueeze(0).unsqueeze(0)
        elif input_seq.shape == (
            1,
            1,
            self.seq_len,
            self.frames[0],
            self.frames[1],
        ):
            pass
        else:
            raise ValueError(
                f"Input should have shape ({self.seq_len}, {self.frames[0]},\
                      {self.frames[1]})"
            )

        input_seq = input_seq.to(device)

        with torch.no_grad():
            obs_pred = self(input_seq)
            obs_pred = obs_pred.cpu().numpy()

        return obs_pred

    def load(self, path):
        """
        Load the model state from a specified file path.

        Parameters
        ----------
        path : str
            The file path from which to load the model state.

        Returns
        -------
        None
        """
        self.load_state_dict(torch.load(path))
        print("Model Loaded Successfully")


# Define the Encoder class
class Encoder(nn.Module):
    """
    Encoder module for a Variational Autoencoder (VAE).

    Parameters
    ----------
    None

    Attributes
    ----------
    enc1 : nn.Conv2d
        First convolutional layer.
    enc2 : nn.Conv2d
        Second convolutional layer.
    enc3 : nn.Conv2d
        Third convolutional layer.
    fc1 : nn.Linear
        First fully connected layer.
    fc2 : nn.Linear
        Second fully connected layer.
    """

    def __init__(self):
        super(Encoder, self).__init__()
        self.enc1 = nn.Conv2d(1, 16, 4, stride=2, padding=1)
        self.enc2 = nn.Conv2d(16, 32, 4, stride=2, padding=1)
        self.enc3 = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.fc1 = nn.Linear(64 * 32 * 32, 128)
        self.fc2 = nn.Linear(64 * 32 * 32, 128)

    def reparameterize(self, mu, logvar):
        """
        Reparameterizes the input.

        Parameters
        ----------
        mu : torch.Tensor
            Mean of the input.
        logvar : torch.Tensor
            Log variance of the input.

        Returns
        -------
        torch.Tensor
            Reparameterized output.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        """
        Performs forward pass through the encoder.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        tuple
            Tuple containing the reparameterized output mean,
            and log variance.
        """
        x = F.relu(self.enc1(x))
        x = F.relu(self.enc2(x))
        x = F.relu(self.enc3(x))
        x = x.view(x.size(0), -1)
        mu = self.fc1(x)
        logvar = self.fc2(x)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar


class Decoder(nn.Module):
    """
    Decoder module for the VAE model.

    Parameters
    ----------
    None

    Attributes
    ----------
    fc : nn.Linear
        Fully connected layer for the decoder.
    dec1 : nn.ConvTranspose2d
        First convolutional transpose layer.
    dec2 : nn.ConvTranspose2d
        Second convolutional transpose layer.
    dec3 : nn.ConvTranspose2d
        Third convolutional transpose layer.
    """

    def __init__(self):
        super(Decoder, self).__init__()
        self.fc = nn.Linear(128, 64 * 32 * 32)
        self.dec1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.dec2 = nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1)
        self.dec3 = nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1)

    def forward(self, z):
        """
        Performs forward pass through the decoder.

        Parameters
        ----------
        z : torch.Tensor
            Input tensor of shape (batch_size, 128).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, 1, 32, 32).
        """
        x = F.relu(self.fc(z))
        x = x.view(z.size(0), 64, 32, 32)
        x = F.relu(self.dec1(x))
        x = F.relu(self.dec2(x))
        x = torch.sigmoid(self.dec3(x))
        return x


# Define the loss function
def loss_function(recon_x, x, mu, logvar):
    """
    Calculates the loss function for a variational autoencoder using the
    binary cross-entropy loss and the Kullback-Leibler divergence.

    Parameters
    ----------
    recon_x : torch.Tensor
        The reconstructed input.
    x : torch.Tensor
        The original input.
    mu : torch.Tensor
        The mean of the latent space distribution.
    logvar : torch.Tensor
        The logarithm of the variance of the latent space distribution.

    Returns
    -------
    torch.Tensor
        The calculated loss value.
    """
    BCE = F.binary_cross_entropy(recon_x, x, reduction="sum")
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD


# Define the plotting function
def update_plot(epoch, train_losses, val_losses):
    """
    Update the plot with the training and validation losses.

    Parameters
    ----------
    epoch : int
        The current epoch number.
    train_losses : list of float
        List of training losses for each epoch.
    val_losses : list of float
        List of validation losses for each epoch.

    Returns
    -------
    None
    """
    clear_output(wait=True)
    plt.figure(figsize=(10, 5))
    plt.title("Training and Validation Loss")
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Validation")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


# Training function
def train_vae(
    encoder, decoder, train_loader, val_loader, device, num_epochs=50, lr=1e-3
):
    """
    Trains a Variational Autoencoder (VAE) model.

    Parameters
    ----------
    encoder : nn.Module
        The encoder module of the VAE.
    decoder : nn.Module
        The decoder module of the VAE.
    train_loader : DataLoader
        The data loader for the training dataset.
    val_loader : DataLoader
        The data loader for the validation dataset.
    device : torch.device
        The device to run the training on (e.g., 'cuda' or 'cpu').
    num_epochs : int, optional
        The number of training epochs. Defaults to 50.
    lr : float, optional
        The learning rate for the optimizer. Defaults to 1e-3.

    Returns
    -------
    tuple of lists
        Two lists containing the training and validation losses for each epoch.
    """
    encoder.to(device)
    decoder.to(device)
    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        encoder.train()
        decoder.train()
        train_loss = 0
        for data in train_loader:
            img = data[0].to(device)
            optimizer.zero_grad()
            z, mu, logvar = encoder(img)
            recon_img = decoder(z)
            loss = loss_function(recon_img, img, mu, logvar)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()

        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)

        encoder.eval()
        decoder.eval()
        val_loss = 0
        with torch.no_grad():
            for data in val_loader:
                img = data[0].to(device)
                z, mu, logvar = encoder(img)
                recon_img = decoder(z)
                loss = loss_function(recon_img, img, mu, logvar)
                val_loss += loss.item()

        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        update_plot(epoch, train_losses, val_losses)
        print(
            f"Epoch {epoch+1}, Train Loss: {train_loss},\
                  Validation Loss: {val_loss}"
        )

    return train_losses, val_losses
