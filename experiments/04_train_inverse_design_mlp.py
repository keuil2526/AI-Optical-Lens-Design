import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.deep_learning.inverse_mlp import predict_class, train_inverse_classifier
from src.deep_learning.regression_mlp import fit_standardizer, printer, transform_standardizer


#Project_Path_Setting
project_directory = Path(__file__).resolve().parents[1]
dataset_path = project_directory / "datasets" / "processed" / "unicac_lens_dataset.csv"
inverse_weight_path = project_directory / "web" / "inverse_weights.js"
result_directory = project_directory / "results" / "inverse_design"

#Inverse_Design_Question
#Given the camera specification and the aberrations we want, how many lens elements are needed?
input_features = ["fov", "fnum", "ttl", "rms_spot", "distortion", "relative_illumination"]
piece_counts = [1, 2, 3, 4, 5, 6]


#Dataset_Loading
def load_split(file_path, split):
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset was not found: {file_path}\n"
            "Build it first with 'python -m experiments.02_build_unicac_dataset'."
        )

    with open(file_path, newline="", encoding="utf-8") as csv_file:
        rows = [row for row in csv.DictReader(csv_file) if row["split"] == split]

    x = np.asarray([[float(row[name]) for name in input_features] for row in rows])
    piece_class = np.asarray([piece_counts.index(int(row["piece"])) for row in rows])

    return x, piece_class


x_train, class_train = load_split(dataset_path, "train")
x_validation, class_validation = load_split(dataset_path, "val")
x_test, class_test = load_split(dataset_path, "test")

printer("Element Count Distribution")
print("pieces      " + "".join(f"{count:6d}" for count in piece_counts))
print("train       " + "".join(f"{value:6d}" for value in np.bincount(class_train, minlength=6)))
print("test        " + "".join(f"{value:6d}" for value in np.bincount(class_test, minlength=6)))


#Standardization
x_standardizer = fit_standardizer(x_train)


#Network_Training
#Up to 500 epochs; the weights with the lowest validation cross entropy are kept (early stopping)
w1, b1, w2, b2, history = train_inverse_classifier(
    transform_standardizer(x_train, x_standardizer),
    class_train,
    class_count=len(piece_counts),
    hidden_size=16,
    learning_rate=0.05,
    epochs=500,
    batch_size=32,
    random_state=42,
    validation_data=(transform_standardizer(x_validation, x_standardizer), class_validation)
)


#Evaluation
def evaluate(x, true_class):
    predicted = predict_class(transform_standardizer(x, x_standardizer), w1, b1, w2, b2)
    exact = np.mean(predicted == true_class)
    near = np.mean(np.abs(predicted - true_class) <= 1)
    return predicted, exact, near


_, validation_exact, validation_near = evaluate(x_validation, class_validation)
test_predicted, test_exact, test_near = evaluate(x_test, class_test)

#Baseline: always answer the most common element count in the training set
majority_class = np.argmax(np.bincount(class_train))
majority_exact = np.mean(class_test == majority_class)

printer("Inverse Design Accuracy")
print(f"Early stopping: weights from epoch {history['best_epoch']} (lowest validation cross entropy)")
print(f"Validation exact = {validation_exact * 100:.1f}%   within 1 element = {validation_near * 100:.1f}%")
print(f"Test exact       = {test_exact * 100:.1f}%   within 1 element = {test_near * 100:.1f}%")
print(f"Baseline (always {piece_counts[majority_class]} elements) test exact = {majority_exact * 100:.1f}%")


#Confusion_Matrix_Plot
confusion = np.zeros((len(piece_counts), len(piece_counts)), dtype=int)

for true_value, predicted_value in zip(class_test, test_predicted):
    confusion[true_value, predicted_value] += 1

result_directory.mkdir(parents=True, exist_ok=True)

#Learning_Curve
figure, axis = plt.subplots(figsize=(6, 4))
axis.plot(range(1, len(history["train"]) + 1), history["train"], label="Training cross entropy")
axis.plot(range(1, len(history["validation"]) + 1), history["validation"], label="Validation cross entropy")
axis.axvline(history["best_epoch"], color="gray", linestyle="--", label=f"Best epoch {history['best_epoch']}")
axis.set_xlabel("Epoch")
axis.set_ylabel("Cross entropy")
axis.set_title("Inverse MLP learning curve")
axis.legend()
figure.tight_layout()
figure.savefig(result_directory / "learning_curve.png", dpi=150)

figure, axis = plt.subplots(figsize=(5.5, 4.5))
axis.imshow(confusion, cmap="Blues")

for row in range(len(piece_counts)):
    for column in range(len(piece_counts)):
        axis.text(column, row, confusion[row, column], ha="center", va="center")

axis.set_xticks(range(len(piece_counts)), piece_counts)
axis.set_yticks(range(len(piece_counts)), piece_counts)
axis.set_xlabel("Predicted element count")
axis.set_ylabel("Real element count")
axis.set_title(f"Inverse MLP on UniCAC test lenses (exact {test_exact * 100:.1f}%)")
figure.tight_layout()
figure.savefig(result_directory / "piece_confusion.png", dpi=150)

print(f"Confusion matrix = {result_directory / 'piece_confusion.png'}")


#Weight_Export_For_Web
model = {
    "input_features": input_features,
    "piece_counts": piece_counts,
    "x_mean": x_standardizer["mean"][0].tolist(),
    "x_std": x_standardizer["std"][0].tolist(),
    "w1": w1.tolist(),
    "b1": b1[0].tolist(),
    "w2": w2.tolist(),
    "b2": b2[0].tolist(),
    "test_exact": test_exact,
    "test_near": test_near
}

with open(inverse_weight_path, "w", encoding="utf-8") as js_file:
    js_file.write("const INVERSE_MODEL = ")
    json.dump(model, js_file)
    js_file.write(";\n")

printer("Export Completed")
print(f"Weight file = {inverse_weight_path}")
