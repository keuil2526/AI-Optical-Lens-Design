import numpy as np
import pytest

from src.deep_learning.regression_mlp import (
    fit_standardizer,
    inverse_standardizer,
    predict_regression_mlp,
    split_dataset,
    train_regression_mlp,
    transform_standardizer
)


#Dataset_Splitting_Test
def test_split_dataset_uses_expected_sample_counts():
    x = np.arange(100).reshape(20, 5)
    y = np.arange(80).reshape(20, 4)

    result = split_dataset(x, y)

    x_train, x_validation, x_test, y_train, y_validation, y_test = result

    assert len(x_train) == 14
    assert len(x_validation) == 3
    assert len(x_test) == 3
    assert len(y_train) == 14
    assert len(y_validation) == 3
    assert len(y_test) == 3


def test_split_dataset_is_reproducible():
    x = np.arange(100).reshape(20, 5)
    y = np.arange(80).reshape(20, 4)

    first = split_dataset(x, y, random_state=7)
    second = split_dataset(x, y, random_state=7)

    for first_array, second_array in zip(first, second):
        assert np.array_equal(first_array, second_array)


#Standardization_Test
def test_standardizer_can_restore_original_values():
    data = np.array([
        [1.0, 10.0],
        [2.0, 20.0],
        [3.0, 30.0]
    ])

    standardizer = fit_standardizer(data)
    normalized = transform_standardizer(data, standardizer)
    restored = inverse_standardizer(normalized, standardizer)

    assert np.allclose(np.mean(normalized, axis=0), 0.0)
    assert np.allclose(np.std(normalized, axis=0), 1.0)
    assert np.allclose(restored, data)


#Regression_MLP_Test
def test_regression_mlp_learns_simple_multi_output_relationship():
    x = np.linspace(-1.0, 1.0, 100).reshape(-1, 1)
    y = np.column_stack([
        2.0 * x[:, 0] + 1.0,
        -3.0 * x[:, 0] + 0.5
    ])

    x_standardizer = fit_standardizer(x)
    y_standardizer = fit_standardizer(y)

    x_normalized = transform_standardizer(x, x_standardizer)
    y_normalized = transform_standardizer(y, y_standardizer)

    w1, b1, w2, b2, history = train_regression_mlp(
        x_normalized,
        y_normalized,
        hidden_size=8,
        epochs=500,
        batch_size=32,
        random_state=42,
        verbose=False
    )

    predictions = predict_regression_mlp(
        x_normalized,
        w1,
        b1,
        w2,
        b2
    )

    assert len(history["train"]) == 500
    assert np.mean((predictions - y_normalized) ** 2) < 0.01


def test_split_dataset_rejects_invalid_ratios():
    x = np.ones((10, 2))
    y = np.ones((10, 1))

    with pytest.raises(ValueError):
        split_dataset(x, y, train_ratio=0.8, validation_ratio=0.2)
