import numpy as np

from src.deep_learning.inverse_mlp import (
    cross_entropy,
    predict_class,
    softmax,
    train_inverse_classifier
)


#Softmax_Rows_Sum_To_One
def test_softmax_rows_sum_to_one():
    probability = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, -1000.0]]))

    assert np.allclose(probability.sum(axis=1), 1.0)
    assert np.all(np.isfinite(probability))


#Cross_Entropy_Is_Small_For_Correct_Confident_Prediction
def test_cross_entropy_is_small_for_correct_prediction():
    one_hot = np.eye(3)[[0, 2]]

    assert cross_entropy(np.array([[0.98, 0.01, 0.01], [0.01, 0.01, 0.98]]), one_hot) < 0.05
    assert cross_entropy(np.array([[0.01, 0.98, 0.01], [0.98, 0.01, 0.01]]), one_hot) > 3.0


#Classifier_Learns_Separable_Classes
def test_classifier_learns_separable_classes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 2))
    classes = (x[:, 0] > 0).astype(int) + (x[:, 1] > 0).astype(int)

    w1, b1, w2, b2, history = train_inverse_classifier(
        x, classes, class_count=3, hidden_size=16, epochs=200, verbose=False
    )

    assert history["train"][-1] < history["train"][0]
    assert history["validation"] == []
    assert history["best_epoch"] == 200
    assert np.mean(predict_class(x, w1, b1, w2, b2) == classes) > 0.9


#Validation_Loss_Is_Recorded_Every_Epoch
def test_classifier_records_validation_loss():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 2))
    classes = (x[:, 0] > 0).astype(int)

    history = train_inverse_classifier(
        x[:40], classes[:40], class_count=2, epochs=30, verbose=False,
        validation_data=(x[40:], classes[40:])
    )[4]

    assert len(history["train"]) == 30
    assert len(history["validation"]) == 30
    assert history["validation"][history["best_epoch"] - 1] == min(history["validation"])
