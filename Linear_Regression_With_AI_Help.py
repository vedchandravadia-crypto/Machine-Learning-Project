import numpy as np
import pandas as pd
import sys


def train_model(x, y, learning_rate):
    rows, columns = x.shape
    w = np.zeros(columns)
    b = 0.0
    iterations = 0
    tolerance = 0.000001
    max_iterations = 100000

    while iterations < max_iterations:
        errors = np.dot(x, w) + b - y
        dw = (2 / rows) * np.dot(x.T, errors)
        db = 2 * np.mean(errors)

        if np.linalg.norm(dw) < tolerance and abs(db) < tolerance:
            return w, b, iterations

        old_loss = np.mean(errors ** 2)
        w = w - learning_rate * dw
        b = b - learning_rate * db
        iterations = iterations + 1

        new_errors = np.dot(x, w) + b - y
        new_loss = np.mean(new_errors ** 2)

        if not np.isfinite(new_loss) or new_loss > old_loss + 1e-12 * max(1, old_loss):
            return None, None, iterations

    return None, None, iterations


def main():
    if len(sys.argv) != 4:
        print("Usage: python multiple_regression.py training.csv test.csv learning_rate")
        sys.exit(1)

    try:
        learning_rate = float(sys.argv[3])
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be a positive finite number.")

        training = pd.read_csv(sys.argv[1])
        test = pd.read_csv(sys.argv[2])

        if training.empty or test.empty or training.shape[1] < 2:
            raise ValueError("Training needs features and a target, and both files need rows.")

        features = list(training.columns[:-1])
        target = training.columns[-1]
        if not all(feature in test.columns for feature in features):
            raise ValueError("The test file must contain all training feature columns.")

        training = training.astype(float)
        test = test[features].astype(float)
        test_inputs = test.to_numpy()
        if not np.isfinite(training.to_numpy()).all() or not np.isfinite(test_inputs).all():
            raise ValueError("The data must contain only finite numbers.")

        correlations = training.corr()[target]
        selected = [feature for feature in features if correlations[feature] >= 0.7]
        x = training[selected].to_numpy()
        y = training[target].to_numpy()

        means = np.mean(x, axis=0)
        scales = np.std(x, axis=0)
        scales[scales == 0] = 1
        x = (x - means) / scales

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                w, b, iterations = train_model(x, y, learning_rate)
            except FloatingPointError:
                w, b, iterations = None, None, 0

        if w is None:
            print("Training diverged or did not converge. Retry with a different learning rate.")
            sys.exit(1)

        print("Selected features:", selected)
        print("w:", w)
        print("b:", b)
        print("Iterations:", iterations)

        selected_test = test[selected].to_numpy()
        scaled_test = (selected_test - means) / scales
        predictions = np.dot(scaled_test, w) + b
        results = np.column_stack((test_inputs, predictions))
        table = pd.DataFrame(results, columns=features + ["Prediction"])
        print(table.to_string(index=False))

    except (ValueError, OSError) as error:
        print("Error:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
