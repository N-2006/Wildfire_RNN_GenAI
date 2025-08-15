# wildfire_tool/da.py
import numpy as np
from numpy.linalg import inv


def covariance_matrix(X):
    """
    Calculate the covariance matrix for a given dataset.

    Parameters
    ----------
    X : np.ndarray
        A 2D array where each row represents a different variable, and each
        column represents a different observation.

    Returns
    -------
    np.ndarray
        Covariance matrix of the input data.
    """
    means = np.array([np.mean(X, axis=1)]).transpose()
    dev_matrix = X - means
    res = np.dot(dev_matrix, dev_matrix.transpose()) / (X.shape[1] - 1)
    return res


def update_prediction(x, K, H, y):
    """
    Update the prediction based on the Kalman filter update equations.

    Parameters
    ----------
    x : np.ndarray
        The prior state estimate.
    K : np.ndarray
        The Kalman gain.
    H : np.ndarray
        The observation model matrix.
    y : np.ndarray
        The observed measurement.

    Returns
    -------
    np.ndarray
        The updated state estimate.
    """
    res = x + np.dot(K, (y - np.dot(H, x)))
    return res


def KalmanGain(B, H, R):
    """
    Calculate the Kalman Gain.

    Parameters
    ----------
    B : np.ndarray
        The prior error covariance matrix.
    H : np.ndarray
        The observation model matrix.
    R : np.ndarray
        The observation noise covariance matrix.

    Returns
    -------
    np.ndarray
        The Kalman Gain matrix.
    """
    tempInv = inv(R + np.dot(H, np.dot(B, H.transpose())))
    res = np.dot(B, np.dot(H.transpose(), tempInv))
    return res


def mse(y_obs, y_pred):
    """
    Calculate the mean squared error (MSE) between observed
      and predicted values.

    Parameters
    ----------
    y_obs : np.ndarray
        Array of observed values.
    y_pred : np.ndarray
        Array of predicted values.

    Returns
    -------
    float
        The mean squared error.
    """
    return np.square(np.subtract(y_obs, y_pred)).mean()


def update_background_covariance(model_data, window_size=4):
    """
    Calculate the background error covariance matrix based on data from the
    past window_size time points.

    Parameters
    ----------
    model_data : list of np.ndarray
        Each element is the model data at a specific time point.
    window_size : int, optional
        The sliding window size for covariance calculation (default is 4).

    Returns
    -------
    np.ndarray
        The calculated background error covariance matrix.

    Raises
    ------
    ValueError
        If there are not enough data points to calculate the covariance.
    """
    if len(model_data) < window_size:
        raise ValueError("Not enough data points to calculate covariance")
    # use the past window_size time points to calculate the covariance matrix
    data_window = np.array(model_data[-window_size:])
    B = np.cov(data_window.T)
    return B


def perform_da(B, H, R, pred_compr, obs_compr):
    """
    Perform data assimilation using the Kalman filter update equations.

    Parameters
    ----------
    B : np.ndarray
        The prior error covariance matrix.
    H : np.ndarray
        The observation model matrix.
    R : np.ndarray
        The observation noise covariance matrix.
    pred_compr : list of np.ndarray
        List of prior state estimates.
    obs_compr : list of np.ndarray
        List of observed measurements.

    Returns
    -------
    np.ndarray
        Array of updated state estimates.
    """
    K = KalmanGain(B, H, R)
    updated_data_list = []
    for _ in range(len(pred_compr)):
        updated_data = update_prediction(pred_compr[0], K, H, obs_compr[-1])
        updated_data_list.append(updated_data)
    updated_data_array = np.array(updated_data_list)
    return updated_data_array


def param_search(R_lst, B_lst, bg_compr, pred_compr, obs_compr):
    """
    Perform parameter search to find the best scaling factors for the
    observation noise covariance matrix (R) and the
    background error covariance matrix (B).

    Parameters
    ----------
    R_lst : list of float
        List of scaling factors for the observation noise covariance matrix.
    B_lst : list of float
        List of scaling factors for the background error covariance matrix.
    bg_compr : list of np.ndarray
        List of background model data used to compute the background error
        covariance matrix.
    pred_compr : np.ndarray
        Array of prior state estimates.
    obs_compr : np.ndarray
        Array of observed measurements.

    Returns
    -------
    tuple
        The best (r, b) scaling factors based on the maximum MSE reduction.
    dict
        Dictionary containing the MSE reduction for each (r, b) pair.
    """
    mse_diff = {}
    H = np.identity(pred_compr.shape[1])
    for r in R_lst:
        for b in B_lst:
            R = r * np.cov(obs_compr.T)
            B = b * update_background_covariance(bg_compr, window_size=4)
            K = KalmanGain(B, H, R)
            updated_data_list = []
            for i in range(len(pred_compr)):
                updated_data = update_prediction(pred_compr[i],
                                                 K,
                                                 H,
                                                 obs_compr[-1])
                updated_data_list.append(updated_data)
            updated_data_array = np.array(updated_data_list)

            mse_before_DA_reduced = mse(obs_compr[-1], pred_compr)
            mse_after_DA_reduced = mse(obs_compr[-1], updated_data_array)
            mse_diff[(r, b)] = mse_before_DA_reduced - mse_after_DA_reduced

    best_params = max(mse_diff, key=mse_diff.get)
    return best_params, mse_diff
