import numpy as np

from src.deep_learning.regression_mlp import initialize_network, tanh


#Softmax_Function
def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


#Classifier_Forward_Pass
def forward_classifier(x, w1, b1, w2, b2):
    hidden = tanh(x @ w1 + b1)
    return hidden, softmax(hidden @ w2 + b2)


#Cross_Entropy_Loss
def cross_entropy(probability, one_hot):
    return -np.mean(np.sum(one_hot * np.log(probability + 1e-12), axis=1))


#Train_Inverse_Classifier
#Target aberrations + lens specification -> number of lens elements
def train_inverse_classifier(
    x_train,
    class_train,
    class_count,
    hidden_size=16,
    learning_rate=0.05,
    epochs=500,
    batch_size=32,
    random_state=42,
    verbose=True,
    validation_data=None
):
    x_train = np.asarray(x_train, dtype=float)
    one_hot = np.eye(class_count)[np.asarray(class_train)]

    w1, b1, w2, b2 = initialize_network(x_train.shape[1], hidden_size, class_count, random_state)
    rng = np.random.default_rng(random_state)

    #Loss_History (validation loss is recorded only when validation data is given)
    history = {"train": [], "validation": [], "best_epoch": epochs}
    best_weights = None

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x_train))

        for start in range(0, len(x_train), batch_size):
            batch = order[start:start + batch_size]
            x_batch = x_train[batch]
            y_batch = one_hot[batch]

            hidden, probability = forward_classifier(x_batch, w1, b1, w2, b2)

            #Softmax_And_Cross_Entropy_Gradient
            output_delta = (probability - y_batch) / len(batch)
            hidden_delta = (output_delta @ w2.T) * (1.0 - hidden ** 2)

            w2 -= learning_rate * hidden.T @ output_delta
            b2 -= learning_rate * np.sum(output_delta, axis=0, keepdims=True)
            w1 -= learning_rate * x_batch.T @ hidden_delta
            b1 -= learning_rate * np.sum(hidden_delta, axis=0, keepdims=True)

        loss = cross_entropy(forward_classifier(x_train, w1, b1, w2, b2)[1], one_hot)
        history["train"].append(loss)
        message = f"Epoch {epoch:5d} | Training Cross Entropy = {loss:.6f}"

        if validation_data is not None:
            validation_one_hot = np.eye(class_count)[np.asarray(validation_data[1])]
            validation_probability = forward_classifier(validation_data[0], w1, b1, w2, b2)[1]
            history["validation"].append(cross_entropy(validation_probability, validation_one_hot))
            message += f" | Validation Cross Entropy = {history['validation'][-1]:.6f}"

            #Early_Stopping_Checkpoint: keep the weights with the lowest validation loss
            if history["validation"][-1] <= min(history["validation"]):
                best_weights = [w1.copy(), b1.copy(), w2.copy(), b2.copy()]
                history["best_epoch"] = epoch

        if verbose and epoch % 100 == 0:
            print(message)

    if best_weights is not None:
        w1, b1, w2, b2 = best_weights

    return w1, b1, w2, b2, history


#Predict_Class
def predict_class(x, w1, b1, w2, b2):
    return np.argmax(forward_classifier(x, w1, b1, w2, b2)[1], axis=1)
