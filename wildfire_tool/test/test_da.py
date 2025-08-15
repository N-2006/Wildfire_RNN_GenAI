import numpy as np
import wildfire_tool as wt
from numpy.linalg import inv
import pytest


def test_covariance_matrix():
    # Test case 1:
    X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    expected_output = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    assert np.allclose(wt.covariance_matrix(X), expected_output)

    # Test case 2:
    X = np.array([[1, 2], [3, 4]])
    expected_output = np.array([[0.5, 0.5], [0.5, 0.5]])
    assert np.allclose(wt.covariance_matrix(X), expected_output)


def test_update_prediction():
    # Test case 1: Simple values
    x1 = np.array([1, 2])
    K1 = np.array([[0.5, 0], [0, 0.5]])
    H1 = np.array([[1, 0], [0, 1]])
    y1 = np.array([2, 3])
    expected_output1 = np.array([1.5, 2.5])
    assert np.allclose(wt.update_prediction(x1, K1, H1, y1), expected_output1)

    # Test case 2: Larger matrices and vectors
    x2 = np.array([1, 2, 3])
    K2 = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])
    H2 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    y2 = np.array([4, 5, 6])
    expected_output2 = np.array([2.8, 6.5, 10.2])
    assert np.allclose(wt.update_prediction(x2, K2, H2, y2), expected_output2)


def test_KalmanGain():
    # Test case 1: Simple values
    B1 = np.array([[1, 0], [0, 1]])
    H1 = np.array([[1, 0], [0, 1]])
    R1 = np.array([[1, 0], [0, 1]])
    expected_output1 = np.array([[0.5, 0], [0, 0.5]])
    assert np.allclose(wt.KalmanGain(B1, H1, R1), expected_output1)

    # Test case 2: Larger matrices with random values
    B2 = np.array([[2, 0.5], [0.5, 1]])
    H2 = np.array([[1, 0], [0, 1]])
    R2 = np.array([[1, 0.1], [0.1, 1]])
    expected_output2 = np.dot(
        B2,
        np.dot(
            H2.transpose(), inv(R2 + np.dot(H2, np.dot(B2, H2.transpose())))
        ),
    )
    assert np.allclose(wt.KalmanGain(B2, H2, R2), expected_output2)


def test_mse():
    # Test case 1: Identical arrays should return 0
    y_obs1 = np.array([1, 2, 3, 4, 5])
    y_pred1 = np.array([1, 2, 3, 4, 5])
    expected_output1 = 0.0
    assert wt.mse(y_obs1, y_pred1) == expected_output1

    # Test case 2: Different arrays with known MSE
    y_obs2 = np.array([1, 2, 3, 4, 5])
    y_pred2 = np.array([2, 3, 4, 5, 6])
    expected_output2 = 1.0
    assert wt.mse(y_obs2, y_pred2) == expected_output2

    # Test case 3: Arrays with negative values
    y_obs3 = np.array([-1, -2, -3, -4, -5])
    y_pred3 = np.array([-2, -3, -4, -5, -6])
    expected_output3 = 1.0
    assert wt.mse(y_obs3, y_pred3) == expected_output3


def test_update_background_covariance():
    # Test case 1: Sufficient data points
    model_data1 = [
        np.array([1, 2, 3]),
        np.array([2, 3, 4]),
        np.array([3, 4, 5]),
        np.array([4, 5, 6]),
    ]
    window_size1 = 4
    expected_output1 = np.cov(np.array(model_data1).T)
    assert np.allclose(
        wt.update_background_covariance(model_data1, window_size1),
        expected_output1,
    )

    # Test case 2: Insufficient data points
    model_data2 = [np.array([1, 2, 3]), np.array([2, 3, 4])]
    window_size2 = 4
    with pytest.raises(
        ValueError, match="Not enough data points to calculate covariance"
    ):
        wt.update_background_covariance(model_data2, window_size2)

    # Additional test case: Different window size
    model_data3 = [
        np.array([1, 2, 3]),
        np.array([2, 3, 4]),
        np.array([3, 4, 5]),
        np.array([4, 5, 6]),
        np.array([5, 6, 7]),
    ]
    window_size3 = 3
    expected_output3 = np.cov(np.array(model_data3[-window_size3:]).T)
    assert np.allclose(
        wt.update_background_covariance(model_data3, window_size3),
        expected_output3,
    )


def test_perform_da():
    # Test case 1: Simple example
    B1 = np.array([[1, 0], [0, 1]])
    H1 = np.array([[1, 0], [0, 1]])
    R1 = np.array([[1, 0], [0, 1]])
    pred_compr1 = [np.array([1, 2]), np.array([2, 3])]
    obs_compr1 = [np.array([1, 1]), np.array([2, 2])]
    expected_output1 = np.array([[1.5, 2.0], [1.5, 2.0]])
    assert np.allclose(
        wt.perform_da(B1, H1, R1, pred_compr1, obs_compr1), expected_output1
    )

    # Test case 2: More complex example
    B2 = np.array([[2, 0.5], [0.5, 1]])
    H2 = np.array([[1, 0], [0, 1]])
    R2 = np.array([[1, 0.1], [0.1, 1]])
    pred_compr2 = [np.array([1, 2]), np.array([3, 4]), np.array([5, 6])]
    obs_compr2 = [np.array([2, 1]), np.array([4, 3]), np.array([6, 5])]
    K2 = wt.KalmanGain(B2, H2, R2)
    expected_output2 = np.array(
        [
            wt.update_prediction(pred_compr2[0], K2, H2, obs_compr2[-1]),
            wt.update_prediction(pred_compr2[0], K2, H2, obs_compr2[-1]),
            wt.update_prediction(pred_compr2[0], K2, H2, obs_compr2[-1]),
        ]
    )
    assert np.allclose(
        wt.perform_da(B2, H2, R2, pred_compr2, obs_compr2), expected_output2
    )


def test_param_search():
    # Test case 1: Basic functionality
    R_lst = [0.1, 0.5, 1.0]
    B_lst = [0.1, 0.5, 1.0]
    bg_compr = [
        np.array([1, 2]),
        np.array([2, 3]),
        np.array([3, 4]),
        np.array([4, 5]),
    ]
    pred_compr = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    obs_compr = np.array([[1.1, 1.9], [2.2, 2.8], [3.3, 3.7], [4.4, 4.6]])

    best_params, mse_diff = wt.param_search(
        R_lst, B_lst, bg_compr, pred_compr, obs_compr
    )

    assert best_params == (
        1.0,
        0.1,
    )  # This is a hypothetical expected best parameter
    assert isinstance(mse_diff, dict)
    assert len(mse_diff) == len(R_lst) * len(B_lst)
