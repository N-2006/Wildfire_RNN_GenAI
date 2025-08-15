# wildfire_tool/utils.py

import os
import torch
import numpy as np
import matplotlib.pyplot as plt


def set_device(device="cpu", idx=0):
    """
    Sets the device for PyTorch operations.

    Parameters
    ----------
    device : str, optional
        The desired device ('cpu' or 'cuda'). Defaults to 'cpu'.
    idx : int, optional
        The index of the GPU to use if 'cuda' is selected. Defaults to 0.

    Returns
    -------
    str
        The device string ('cpu' or 'cuda:{idx}').

    """
    if device != "cpu":
        if torch.cuda.device_count() > idx and torch.cuda.is_available():
            print(
                "Cuda installed! Running on GPU {} {}!".format(
                    idx, torch.cuda.get_device_name(idx)
                )
            )
            device = "cuda:{}".format(idx)

        elif torch.cuda.device_count() > 0 and torch.cuda.is_available():
            print(
                "Cuda installed but only {} GPU(s) available! \
                Running on GPU 0 {}!".format(
                    torch.cuda.device_count(), torch.cuda.get_device_name()
                )
            )
            device = "cuda:0"

        else:
            device = "cpu"
            print("No GPU available! Running on CPU")

    return device


def plot_sequence(raw_data, pred_data, figsize=(20, 10)):
    """
    Plots the sequence of raw data frames and the predicted frame.

    Parameters
    ----------
    raw_data : list of np.ndarray or torch.Tensor
        List of raw data frames to be plotted.
    pred_data : np.ndarray or torch.Tensor
        The predicted data frame to be plotted.
    figsize : tuple of int, optional
        Size of the figure. Defaults to (20, 10).

    Returns
    -------
    None
    """
    num_iter = len(raw_data) + 1
    fig, axs = plt.subplots(1, num_iter, figsize=figsize)
    for i in range(num_iter):
        if i == 4:
            axs[i].imshow(pred_data.squeeze())
            axs[i].axis("off")
            axs[i].set_title("Predicted Frame {}".format(i))
        else:
            axs[i].imshow(raw_data[i].squeeze())
            axs[i].axis("off")
            axs[i].set_title("Background Frame {}".format(i))
    plt.tight_layout()


def plot_compare(raw_data, pred_data, figsize=(20, 10)):
    """
    Plots a comparison between a raw data frame and a predicted data frame.

    Parameters
    ----------
    raw_data : np.ndarray or torch.Tensor
        The raw data frame to be plotted.
    pred_data : np.ndarray or torch.Tensor
        The predicted data frame to be plotted.
    figsize : tuple of int, optional
        Size of the figure. Defaults to (20, 10).

    Returns
    -------
    None
    """
    fig, axs = plt.subplots(1, 2, figsize=figsize)
    axs[0].imshow(raw_data.squeeze())
    axs[0].axis("off")
    axs[0].set_title("Background Frame")

    axs[1].imshow(pred_data.squeeze())
    axs[1].axis("off")
    axs[1].set_title("Predicted Frame")

    plt.tight_layout()


def mse(a, b):
    """
    Computes the mean squared error (MSE) between two arrays.

    Parameters
    ----------
    a : np.ndarray
        The first input array.
    b : np.ndarray
        The second input array.

    Returns
    -------
    float
        The mean squared error between the two arrays.
    """
    return np.mean((a - b) ** 2)


def generate_new_images(decoder, mu_value, std_value, device, num_images=100):
    """
    Generates new images using the decoder of a Variational Autoencoder (VAE).

    Parameters
    ----------
    decoder : nn.Module
        The decoder module of the VAE.
    mu_value : float
        The mean value for the latent space.
    std_value : float
        The standard deviation value for the latent space.
    device : torch.device
        The device to run the decoder on (e.g., 'cuda' or 'cpu').
    num_images : int, optional
        The number of images to generate. Defaults to 100.

    Returns
    -------
    np.ndarray
        An array of generated images.
    """
    decoder.to(device)
    mu = torch.full((num_images, 128), mu_value).to(device)
    std = torch.full((num_images, 128), std_value).to(device)
    eps = torch.randn_like(std)
    z = mu + eps * std
    with torch.no_grad():
        generated_images = decoder(z)
    return generated_images.cpu().numpy()


# Generate images
def visualize_lowest_mse_images(generated_images_background, background_data):
    """
    Visualize the top 5 generated images with the lowest mean squared error
    (MSE) compared to the original images.

    Parameters
    ----------
    generated_images_background : np.ndarray
        Array of generated images.
    background_data : np.ndarray
        Array of original images.

    Returns
    -------
    None
    """
    # Calculate MSE
    mse_bkg = np.mean(
        (generated_images_background - background_data) ** 2, axis=(1, 2, 3)
    )

    print("MSE between original and generated images:")
    print("Bkg:", mse_bkg)

    # Get indices of the top 5 images with the lowest MSE
    min_mse_5_index_bkg = np.argsort(mse_bkg)[:5]

    # Visualize the top 5 images with the lowest MSE
    plt.figure(figsize=(15, 5))
    for i in range(5):
        plt.subplot(1, 5, i + 1)
        plt.imshow(
            generated_images_background[min_mse_5_index_bkg[i], 0], cmap="hot"
        )
        plt.title(f"MSE: {mse_bkg[min_mse_5_index_bkg[i]]:.5f}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def save_lowest_mse_images(
    generated_images_background,
    background_data,
    output_dir="./images",
    numpy_file="./images/generated_bkg.npy",
):
    """
    Save the top 5 generated images with the lowest mean squared error (MSE)
    compared to the original images.

    Parameters
    ----------
    generated_images_background : np.ndarray
        Array of generated images.
    background_data : np.ndarray
        Array of original images.
    output_dir : str, optional
        Directory to save the images. Defaults to "./images".
    numpy_file : str, optional
        File path to save the numpy array of the top 5 images.
        Defaults to "./images/generated_bkg.npy".

    Returns
    -------
    None
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Calculate MSE
    mse_bkg = np.mean(
        (generated_images_background - background_data) ** 2, axis=(1, 2, 3)
    )

    # Get indices of the top 5 images with the lowest MSE
    min_mse_5_index_bkg = np.argsort(mse_bkg)[:5]

    # Save the top 5 images
    for i in range(5):
        plt.imsave(
            f"{output_dir}/generated_bkg_{i}.png",
            generated_images_background[min_mse_5_index_bkg[i], 0],
            cmap="hot",
        )

    # Save the top 5 images as a numpy array
    np.save(numpy_file, generated_images_background[min_mse_5_index_bkg])
    print("Top 5 images saved successfully!")


def plot_da_results(original, observation, assimilated):
    """
    Plot the original image, the observation, and the assimilated image
    side by side.

    Parameters
    ----------
    original : np.ndarray
        The original image.
    observation : np.ndarray
        The observed image.
    assimilated : np.ndarray
        The assimilated image.

    Returns
    -------
    None
    """
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(original, vmin=0, vmax=1)
    axs[0].set_title("Original Image")
    axs[1].imshow(observation, vmin=0, vmax=1)
    axs[1].set_title("Observation")
    axs[2].imshow(assimilated, vmin=0, vmax=1)
    axs[2].set_title("Assimilated Image")
    plt.tight_layout()
    plt.show()
