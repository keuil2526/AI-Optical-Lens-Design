import numpy as np


#Text_Print_With_Line
def printer(text):
    print()
    print('=' * 10, text, '=' * 10)
    print()


#Tanh_Function
def tanh(z):
    return np.tanh(z)


#Forward_Pass
def forward_regression(x, w1, b1, w2, b2):
    hidden_result = np.dot(x, w1) + b1
    hidden_output = tanh(hidden_result)

    #Linear_Output
    output = np.dot(hidden_output, w2) + b2

    return hidden_output, output


#Mean_Squared_Error
def mean_squared_error(target, output):
    return np.mean((target - output) ** 2)


#Data_Splitting
def split_dataset(x, y, train_ratio=0.7, validation_ratio=0.15, random_state=42):
    if len(x) != len(y):
        raise ValueError("Input and target sample counts must match.")

    if len(x) < 3:
        raise ValueError("At least three samples are required.")

    if train_ratio <= 0 or validation_ratio <= 0:
        raise ValueError("Train and validation ratios must be positive.")

    if train_ratio + validation_ratio >= 1:
        raise ValueError("Train and validation ratios must sum to less than 1.")

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(x))

    train_end = int(len(x) * train_ratio)
    validation_end = train_end + int(len(x) * validation_ratio)

    train_indices = indices[:train_end]
    validation_indices = indices[train_end:validation_end]
    test_indices = indices[validation_end:]

    return (
        x[train_indices],
        x[validation_indices],
        x[test_indices],
        y[train_indices],
        y[validation_indices],
        y[test_indices]
    )


#Standardization
def fit_standardizer(data):
    mean = np.mean(data, axis=0, keepdims=True)
    std = np.std(data, axis=0, keepdims=True)

    #Prevent_Division_By_Zero
    std = np.where(std < 1e-12, 1.0, std)

    return {
        "mean": mean,
        "std": std
    }


def transform_standardizer(data, standardizer):
    return (data - standardizer["mean"]) / standardizer["std"]


def inverse_standardizer(data, standardizer):
    return data * standardizer["std"] + standardizer["mean"]


#Initialize_Network
def initialize_network(input_size, hidden_size, output_size, random_state=42):
    rng = np.random.default_rng(random_state)

    #Xavier_Initialization
    w1_limit = np.sqrt(6.0 / (input_size + hidden_size))
    w2_limit = np.sqrt(6.0 / (hidden_size + output_size))

    w1 = rng.uniform(
        -w1_limit,
        w1_limit,
        size=(input_size, hidden_size)
    )

    b1 = np.zeros((1, hidden_size))

    w2 = rng.uniform(
        -w2_limit,
        w2_limit,
        size=(hidden_size, output_size)
    )

    b2 = np.zeros((1, output_size))

    return w1, b1, w2, b2


#Train_Regression_MLP
def train_regression_mlp(
    x_train,
    y_train,
    hidden_size=64,
    learning_rate=0.001,
    epochs=1500,
    batch_size=128,
    random_state=42,
    verbose=True,
    validation_data=None
):
    x_train = np.asarray(x_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    if x_train.ndim != 2 or y_train.ndim != 2:
        raise ValueError("Training data must be two-dimensional arrays.")

    if len(x_train) != len(y_train) or len(x_train) == 0:
        raise ValueError("Input and target data must have matching non-zero samples.")

    if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(y_train)):
        raise ValueError("Training data must contain only finite values.")

    if hidden_size <= 0 or epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("Network and training parameters must be positive.")

    sample_count, input_size = x_train.shape
    output_size = y_train.shape[1]

    w1, b1, w2, b2 = initialize_network(
        input_size,
        hidden_size,
        output_size,
        random_state
    )

    #Adam_Optimizer_Setting
    beta_1 = 0.9
    beta_2 = 0.999
    epsilon = 1e-8

    parameters = [w1, b1, w2, b2]
    first_moments = [np.zeros_like(parameter) for parameter in parameters]
    second_moments = [np.zeros_like(parameter) for parameter in parameters]

    rng = np.random.default_rng(random_state)

    #Loss_History (validation loss is recorded only when validation data is given)
    history = {"train": [], "validation": []}

    if verbose:
        printer("Regression MLP Training")
        print(f"Network: {input_size} - {hidden_size} - {output_size}")
        print(f"Learning Rate = {learning_rate}")
        print(f"Epochs = {epochs}")
        print(f"Batch Size = {batch_size}")
        print()

    #Learn
    for epoch in range(epochs):
        shuffled_indices = rng.permutation(sample_count)
        epoch_loss = 0.0

        for start_index in range(0, sample_count, batch_size):
            batch_indices = shuffled_indices[
                start_index:start_index + batch_size
            ]

            x_batch = x_train[batch_indices]
            y_batch = y_train[batch_indices]

            #Forward_Pass
            hidden_output, output = forward_regression(
                x_batch,
                w1,
                b1,
                w2,
                b2
            )

            batch_loss = mean_squared_error(y_batch, output)
            epoch_loss += batch_loss * len(x_batch)

            #Backpropagation
            output_error = (
                2.0 * (output - y_batch)
                / (len(x_batch) * output_size)
            )

            w2_gradient = np.dot(hidden_output.T, output_error)
            b2_gradient = np.sum(output_error, axis=0, keepdims=True)

            hidden_error = np.dot(output_error, w2.T) * (
                1.0 - hidden_output ** 2
            )

            w1_gradient = np.dot(x_batch.T, hidden_error)
            b1_gradient = np.sum(hidden_error, axis=0, keepdims=True)

            gradients = [
                w1_gradient,
                b1_gradient,
                w2_gradient,
                b2_gradient
            ]

            #Adam_Weight_Update
            step = epoch * int(np.ceil(sample_count / batch_size))
            step += start_index // batch_size + 1

            for index, (parameter, gradient) in enumerate(
                zip(parameters, gradients)
            ):
                first_moments[index] = (
                    beta_1 * first_moments[index]
                    + (1.0 - beta_1) * gradient
                )

                second_moments[index] = (
                    beta_2 * second_moments[index]
                    + (1.0 - beta_2) * gradient ** 2
                )

                corrected_first = (
                    first_moments[index] / (1.0 - beta_1 ** step)
                )

                corrected_second = (
                    second_moments[index] / (1.0 - beta_2 ** step)
                )

                parameter -= (
                    learning_rate
                    * corrected_first
                    / (np.sqrt(corrected_second) + epsilon)
                )

        epoch_loss /= sample_count
        history["train"].append(epoch_loss)

        if validation_data is not None:
            _, validation_output = forward_regression(validation_data[0], w1, b1, w2, b2)
            history["validation"].append(mean_squared_error(validation_data[1], validation_output))

        if verbose and (epoch + 1) % max(100, epochs // 5) == 0:
            message = f"Epoch {epoch + 1:5d} | Training Loss = {epoch_loss:.6f}"

            if validation_data is not None:
                message += f" | Validation Loss = {history['validation'][-1]:.6f}"

            print(message)

    return w1, b1, w2, b2, history


#Predict_Regression_MLP
def predict_regression_mlp(x, w1, b1, w2, b2):
    x = np.asarray(x, dtype=float)

    if x.ndim == 1:
        x = x.reshape(1, -1)

    _, output = forward_regression(
        x,
        w1,
        b1,
        w2,
        b2
    )

    return output
