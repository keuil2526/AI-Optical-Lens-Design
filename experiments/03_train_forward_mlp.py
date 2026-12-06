import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.deep_learning.regression_mlp import (
    fit_standardizer,
    inverse_standardizer,
    predict_regression_mlp,
    printer,
    train_regression_mlp,
    transform_standardizer
)
from src.optics.unicac import feature_names, label_names


#Project_Path_Setting
project_directory = Path(__file__).resolve().parents[1]
dataset_path = project_directory / "datasets" / "processed" / "unicac_lens_dataset.csv"
web_directory = project_directory / "web"
weight_path = web_directory / "mlp_weights.js"
result_directory = project_directory / "results" / "forward_mlp"

#Hyperparameter_Candidates
hidden_candidates = [16, 32, 64]
epoch_candidates = [300, 1000, 3000]


#Dataset_Loading
#The official UniCAC train / val / test split is kept
def load_split(file_path, split):
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset was not found: {file_path}\n"
            "Build it first with 'python -m experiments.02_build_unicac_dataset'."
        )

    with open(file_path, newline="", encoding="utf-8") as csv_file:
        rows = [row for row in csv.DictReader(csv_file) if row["split"] == split]

    x = np.asarray([[float(row[name]) for name in feature_names] for row in rows])
    y = np.asarray([[float(row[name]) for name in label_names] for row in rows])

    return x, y


#R2_Score
def r2_score(target, prediction):
    residual = np.sum((target - prediction) ** 2, axis=0)
    total = np.sum((target - np.mean(target, axis=0)) ** 2, axis=0)
    return 1.0 - residual / total


x_train, y_train = load_split(dataset_path, "train")
x_validation, y_validation = load_split(dataset_path, "val")
x_test, y_test = load_split(dataset_path, "test")

printer("Dataset Splitting")
print(f"Training samples = {len(x_train)}")
print(f"Validation samples = {len(x_validation)}")
print(f"Test samples = {len(x_test)}")


#Standardization
x_standardizer = fit_standardizer(x_train)
y_standardizer = fit_standardizer(y_train)

x_train_scaled = transform_standardizer(x_train, x_standardizer)
y_train_scaled = transform_standardizer(y_train, y_standardizer)


#Linear_Regression_Baseline
design = np.c_[x_train_scaled, np.ones(len(x_train))]
linear_weight = np.linalg.lstsq(design, y_train_scaled, rcond=None)[0]

linear_prediction = inverse_standardizer(
    np.c_[transform_standardizer(x_test, x_standardizer), np.ones(len(x_test))] @ linear_weight,
    y_standardizer
)


#Hyperparameter_Search_On_Validation_Data
#The test data is not used until the final model is chosen
def predict_with(weights, x):
    return inverse_standardizer(
        predict_regression_mlp(transform_standardizer(x, x_standardizer), *weights),
        y_standardizer
    )


search_r2 = np.zeros((len(hidden_candidates), len(epoch_candidates)))

printer("Hyperparameter Search (mean validation R2)")

for row, hidden_size in enumerate(hidden_candidates):
    for column, epochs in enumerate(epoch_candidates):
        weights = train_regression_mlp(
            x_train_scaled, y_train_scaled,
            hidden_size=hidden_size, learning_rate=0.001, epochs=epochs,
            batch_size=32, random_state=42, verbose=False
        )[:4]
        search_r2[row, column] = np.mean(r2_score(y_validation, predict_with(weights, x_validation)))
        print(f"hidden {hidden_size:3d} | epochs {epochs:5d} | validation R2 = {search_r2[row, column]:.4f}")

best_row, best_column = np.unravel_index(np.argmax(search_r2), search_r2.shape)
best_hidden = hidden_candidates[best_row]
best_epochs = epoch_candidates[best_column]
print(f"Selected: hidden {best_hidden}, epochs {best_epochs}")


#Network_Training (selected hyperparameters, validation loss recorded every epoch)
w1, b1, w2, b2, history = train_regression_mlp(
    x_train_scaled,
    y_train_scaled,
    hidden_size=best_hidden,
    learning_rate=0.001,
    epochs=best_epochs,
    batch_size=32,
    random_state=42,
    validation_data=(
        transform_standardizer(x_validation, x_standardizer),
        transform_standardizer(y_validation, y_standardizer)
    )
)


#Evaluation
def predict(x):
    return predict_with((w1, b1, w2, b2), x)


test_prediction = predict(x_test)
validation_r2 = r2_score(y_validation, predict(x_validation))
test_r2 = r2_score(y_test, test_prediction)
linear_r2 = r2_score(y_test, linear_prediction)

printer("R2 (external UniCAC labels)")
print(f"{'label':<24}{'linear test':>12}{'MLP val':>10}{'MLP test':>10}")

for index, name in enumerate(label_names):
    print(f"{name:<24}{linear_r2[index]:12.4f}{validation_r2[index]:10.4f}{test_r2[index]:10.4f}")


#Permutation_Feature_Importance
#Shuffle one input feature on the test data and measure how much the mean R2 drops
rng = np.random.default_rng(42)
base_r2 = np.mean(test_r2)
importance = np.zeros(len(feature_names))

for index in range(len(feature_names)):
    drops = []

    for _ in range(10):
        shuffled = x_test.copy()
        shuffled[:, index] = rng.permutation(shuffled[:, index])
        drops.append(base_r2 - np.mean(r2_score(y_test, predict(shuffled))))

    importance[index] = np.mean(drops)

printer("Permutation Importance (top 5)")

for index in np.argsort(importance)[::-1][:5]:
    print(f"{feature_names[index]:<22} mean R2 drop = {importance[index]:.4f}")


#Result_Plots
result_directory.mkdir(parents=True, exist_ok=True)

#Learning_Curve
figure, axis = plt.subplots(figsize=(6, 4))
axis.plot(history["train"], label="Training loss")
axis.plot(history["validation"], label="Validation loss")
axis.set_xlabel("Epoch")
axis.set_ylabel("MSE (standardized)")
axis.set_title(f"Forward MLP learning curve (hidden {best_hidden})")
axis.legend()
figure.tight_layout()
figure.savefig(result_directory / "learning_curve.png", dpi=150)

#Hyperparameter_Heatmap
figure, axis = plt.subplots(figsize=(5, 4))
axis.imshow(search_r2, cmap="Blues")

for row in range(len(hidden_candidates)):
    for column in range(len(epoch_candidates)):
        axis.text(column, row, f"{search_r2[row, column]:.3f}", ha="center", va="center")

axis.set_xticks(range(len(epoch_candidates)), epoch_candidates)
axis.set_yticks(range(len(hidden_candidates)), hidden_candidates)
axis.set_xlabel("Epochs")
axis.set_ylabel("Hidden units")
axis.set_title("Mean validation R2")
figure.tight_layout()
figure.savefig(result_directory / "hyperparameter_search.png", dpi=150)

#Prediction_Versus_Label_On_Test_Data
figure, axes = plt.subplots(1, 3, figsize=(12, 4))

for index, axis in enumerate(axes):
    low = min(y_test[:, index].min(), test_prediction[:, index].min())
    high = max(y_test[:, index].max(), test_prediction[:, index].max())
    axis.scatter(y_test[:, index], test_prediction[:, index], s=12, alpha=0.7)
    axis.plot([low, high], [low, high], color="black", linewidth=1)
    axis.set_xlabel("UniCAC label")
    axis.set_ylabel("MLP prediction")
    axis.set_title(f"{label_names[index]} (test R2 {test_r2[index]:.3f})")

figure.tight_layout()
figure.savefig(result_directory / "test_prediction.png", dpi=150)

#Feature_Importance_Bar
order = np.argsort(importance)
figure, axis = plt.subplots(figsize=(6, 5))
axis.barh([feature_names[index] for index in order], importance[order])
axis.set_xlabel("Mean test R2 drop when shuffled")
axis.set_title("Permutation feature importance")
figure.tight_layout()
figure.savefig(result_directory / "feature_importance.png", dpi=150)

print(f"Plots = {result_directory}")


#Weight_Export_For_Web
#Save_As_JS_So_The_Page_Works_Without_A_Server
model = {
    "input_features": feature_names,
    "target_values": label_names,
    "x_mean": x_standardizer["mean"][0].tolist(),
    "x_std": x_standardizer["std"][0].tolist(),
    "y_mean": y_standardizer["mean"][0].tolist(),
    "y_std": y_standardizer["std"][0].tolist(),
    "w1": w1.tolist(),
    "b1": b1[0].tolist(),
    "w2": w2.tolist(),
    "b2": b2[0].tolist(),
    "test_r2": test_r2.tolist(),
    "final_loss": history["train"][-1]
}

web_directory.mkdir(parents=True, exist_ok=True)

with open(weight_path, "w", encoding="utf-8") as js_file:
    js_file.write("const MLP_MODEL = ")
    json.dump(model, js_file)
    js_file.write(";\n")

printer("Export Completed")
print(f"Weight file = {weight_path}")
