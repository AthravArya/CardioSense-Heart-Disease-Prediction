import csv
import math
import random
import json
import os


DATA_PATH = "../data/heart.csv"
MODEL_PATH = "model.json"


NUMERIC_COLUMNS = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

CATEGORICAL_COLUMNS = {
    "sex": [0, 1],
    "cp": [0, 1, 2, 3],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [0, 1, 2],
    "ca": [0, 1, 2, 3],
    "thal": [0, 1, 2]
}


class NeuralNetwork:
    def __init__(self, input_size, hidden_size_1, hidden_size_2, output_size):
        self.input_size = input_size
        self.hidden_size_1 = hidden_size_1
        self.hidden_size_2 = hidden_size_2
        self.output_size = output_size

        self.w1 = self.create_matrix(hidden_size_1, input_size)
        self.b1 = self.create_vector(hidden_size_1)

        self.w2 = self.create_matrix(hidden_size_2, hidden_size_1)
        self.b2 = self.create_vector(hidden_size_2)

        self.w3 = self.create_matrix(output_size, hidden_size_2)
        self.b3 = self.create_vector(output_size)

    def create_matrix(self, rows, cols):
        matrix = []
        limit = math.sqrt(6 / (rows + cols))

        for _ in range(rows):
            row = []
            for _ in range(cols):
                row.append(random.uniform(-limit, limit))
            matrix.append(row)

        return matrix

    def create_vector(self, size):
        return [0.0 for _ in range(size)]

    def sigmoid(self, x):
        if x < -500:
            return 0.0
        if x > 500:
            return 1.0
        return 1 / (1 + math.exp(-x))

    def sigmoid_derivative(self, activated_value):
        return activated_value * (1 - activated_value)

    def relu(self, x):
        return max(0.0, x)

    def relu_derivative(self, x):
        return 1.0 if x > 0 else 0.0

    def dot(self, weights, inputs, bias):
        total = bias
        for i in range(len(inputs)):
            total += weights[i] * inputs[i]
        return total

    def forward(self, x):
        z1 = []
        a1 = []

        for i in range(self.hidden_size_1):
            value = self.dot(self.w1[i], x, self.b1[i])
            z1.append(value)
            a1.append(self.relu(value))

        z2 = []
        a2 = []

        for i in range(self.hidden_size_2):
            value = self.dot(self.w2[i], a1, self.b2[i])
            z2.append(value)
            a2.append(self.relu(value))

        z3 = []
        a3 = []

        for i in range(self.output_size):
            value = self.dot(self.w3[i], a2, self.b3[i])
            z3.append(value)
            a3.append(self.sigmoid(value))

        cache = {
            "x": x,
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
            "z3": z3,
            "a3": a3
        }

        return a3, cache

    def train_one_sample(self, x, y, learning_rate):
        prediction, cache = self.forward(x)

        dz3 = []
        for i in range(self.output_size):
            error = prediction[i] - y[i]
            dz3.append(error)

        dw3 = []
        db3 = dz3[:]

        for i in range(self.output_size):
            row = []
            for j in range(self.hidden_size_2):
                row.append(dz3[i] * cache["a2"][j])
            dw3.append(row)

        da2 = []
        for j in range(self.hidden_size_2):
            total = 0.0
            for i in range(self.output_size):
                total += self.w3[i][j] * dz3[i]
            da2.append(total)

        dz2 = []
        for i in range(self.hidden_size_2):
            dz2.append(da2[i] * self.relu_derivative(cache["z2"][i]))

        dw2 = []
        db2 = dz2[:]

        for i in range(self.hidden_size_2):
            row = []
            for j in range(self.hidden_size_1):
                row.append(dz2[i] * cache["a1"][j])
            dw2.append(row)

        da1 = []
        for j in range(self.hidden_size_1):
            total = 0.0
            for i in range(self.hidden_size_2):
                total += self.w2[i][j] * dz2[i]
            da1.append(total)

        dz1 = []
        for i in range(self.hidden_size_1):
            dz1.append(da1[i] * self.relu_derivative(cache["z1"][i]))

        dw1 = []
        db1 = dz1[:]

        for i in range(self.hidden_size_1):
            row = []
            for j in range(self.input_size):
                row.append(dz1[i] * x[j])
            dw1.append(row)

        for i in range(self.output_size):
            for j in range(self.hidden_size_2):
                self.w3[i][j] -= learning_rate * dw3[i][j]
            self.b3[i] -= learning_rate * db3[i]

        for i in range(self.hidden_size_2):
            for j in range(self.hidden_size_1):
                self.w2[i][j] -= learning_rate * dw2[i][j]
            self.b2[i] -= learning_rate * db2[i]

        for i in range(self.hidden_size_1):
            for j in range(self.input_size):
                self.w1[i][j] -= learning_rate * dw1[i][j]
            self.b1[i] -= learning_rate * db1[i]

        loss = self.binary_cross_entropy(prediction[0], y[0])
        return loss

    def binary_cross_entropy(self, prediction, actual):
        epsilon = 1e-12
        prediction = max(min(prediction, 1 - epsilon), epsilon)
        return -(actual * math.log(prediction) + (1 - actual) * math.log(1 - prediction))

    def predict_probability(self, x):
        output, _ = self.forward(x)
        return output[0]

    def predict_class(self, x):
        probability = self.predict_probability(x)
        return 1 if probability >= 0.5 else 0

    def save(self, path, preprocessing_data):
        model_data = {
            "input_size": self.input_size,
            "hidden_size_1": self.hidden_size_1,
            "hidden_size_2": self.hidden_size_2,
            "output_size": self.output_size,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
            "w3": self.w3,
            "b3": self.b3,
            "preprocessing": preprocessing_data
        }

        with open(path, "w") as file:
            json.dump(model_data, file, indent=4)


def read_csv(path):
    rows = []

    with open(path, "r") as file:
        reader = csv.DictReader(file)

        for row in reader:
            cleaned = {}
            for key, value in row.items():
                cleaned[key.strip()] = value.strip()
            rows.append(cleaned)

    return rows


def train_test_split(data, test_ratio=0.2):
    shuffled = data[:]
    random.shuffle(shuffled)

    test_size = int(len(shuffled) * test_ratio)

    test_data = shuffled[:test_size]
    train_data = shuffled[test_size:]

    return train_data, test_data


def calculate_min_max(data):
    stats = {}

    for column in NUMERIC_COLUMNS:
        values = [float(row[column]) for row in data]
        stats[column] = {
            "min": min(values),
            "max": max(values)
        }

    return stats


def normalize_value(value, min_value, max_value):
    value = float(value)

    if max_value == min_value:
        return 0.0

    return (value - min_value) / (max_value - min_value)


def one_hot_encode(value, possible_values):
    value = int(float(value))
    encoded = []

    for possible in possible_values:
        encoded.append(1.0 if value == possible else 0.0)

    return encoded


def row_to_features(row, stats):
    features = []

    for column in NUMERIC_COLUMNS:
        value = normalize_value(
            row[column],
            stats[column]["min"],
            stats[column]["max"]
        )
        features.append(value)

    for column, possible_values in CATEGORICAL_COLUMNS.items():
        encoded = one_hot_encode(row[column], possible_values)
        features.extend(encoded)

    return features


def prepare_dataset(rows, stats):
    x_data = []
    y_data = []

    for row in rows:
        features = row_to_features(row, stats)
        target = float(row["target"])

        x_data.append(features)
        y_data.append([target])

    return x_data, y_data


def accuracy(model, x_data, y_data):
    correct = 0

    for x, y in zip(x_data, y_data):
        prediction = model.predict_class(x)
        actual = int(y[0])

        if prediction == actual:
            correct += 1

    return correct / len(x_data)


def confusion_matrix(model, x_data, y_data):
    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for x, y in zip(x_data, y_data):
        prediction = model.predict_class(x)
        actual = int(y[0])

        if prediction == 1 and actual == 1:
            tp += 1
        elif prediction == 0 and actual == 0:
            tn += 1
        elif prediction == 1 and actual == 0:
            fp += 1
        elif prediction == 0 and actual == 1:
            fn += 1

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    }


def main():
    random.seed(42)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, DATA_PATH)
    model_path = os.path.join(base_dir, MODEL_PATH)

    rows = read_csv(data_path)

    if len(rows) == 0:
        print("Dataset is empty.")
        return

    train_rows, test_rows = train_test_split(rows, test_ratio=0.2)

    stats = calculate_min_max(train_rows)

    x_train, y_train = prepare_dataset(train_rows, stats)
    x_test, y_test = prepare_dataset(test_rows, stats)

    input_size = len(x_train[0])

    model = NeuralNetwork(
        input_size=input_size,
        hidden_size_1=16,
        hidden_size_2=8,
        output_size=1
    )

    epochs = 1000
    learning_rate = 0.03

    for epoch in range(1, epochs + 1):
        total_loss = 0.0

        combined = list(zip(x_train, y_train))
        random.shuffle(combined)

        for x, y in combined:
            loss = model.train_one_sample(x, y, learning_rate)
            total_loss += loss

        avg_loss = total_loss / len(x_train)

        if epoch % 50 == 0:
            train_accuracy = accuracy(model, x_train, y_train)
            test_accuracy = accuracy(model, x_test, y_test)

            print(
                "Epoch:",
                epoch,
                "| Loss:",
                round(avg_loss, 4),
                "| Train Accuracy:",
                round(train_accuracy * 100, 2),
                "%",
                "| Test Accuracy:",
                round(test_accuracy * 100, 2),
                "%"
            )

    final_train_accuracy = accuracy(model, x_train, y_train)
    final_test_accuracy = accuracy(model, x_test, y_test)
    matrix = confusion_matrix(model, x_test, y_test)

    print()
    print("Final Training Accuracy:", round(final_train_accuracy * 100, 2), "%")
    print("Final Testing Accuracy:", round(final_test_accuracy * 100, 2), "%")
    print("Confusion Matrix:")
    print(matrix)

    preprocessing_data = {
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "stats": stats
    }

    model.save(model_path, preprocessing_data)

    print()
    print("Model saved at:", model_path)


if __name__ == "__main__":
    main()