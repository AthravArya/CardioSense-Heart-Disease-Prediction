import json
import math
import os


MODEL_PATH = "model.json"


class LoadedNeuralNetwork:
    def __init__(self, model_data):
        self.input_size = model_data["input_size"]
        self.hidden_size_1 = model_data["hidden_size_1"]
        self.hidden_size_2 = model_data["hidden_size_2"]
        self.output_size = model_data["output_size"]

        self.w1 = model_data["w1"]
        self.b1 = model_data["b1"]

        self.w2 = model_data["w2"]
        self.b2 = model_data["b2"]

        self.w3 = model_data["w3"]
        self.b3 = model_data["b3"]

        self.preprocessing = model_data["preprocessing"]

    def sigmoid(self, x):
        if x < -500:
            return 0.0

        if x > 500:
            return 1.0

        return 1 / (1 + math.exp(-x))

    def relu(self, x):
        return max(0.0, x)

    def dot(self, weights, inputs, bias):
        total = bias

        for i in range(len(inputs)):
            total += weights[i] * inputs[i]

        return total

    def forward(self, x):
        a1 = []

        for i in range(self.hidden_size_1):
            value = self.dot(self.w1[i], x, self.b1[i])
            activated_value = self.relu(value)
            a1.append(activated_value)

        a2 = []

        for i in range(self.hidden_size_2):
            value = self.dot(self.w2[i], a1, self.b2[i])
            activated_value = self.relu(value)
            a2.append(activated_value)

        output = []

        for i in range(self.output_size):
            value = self.dot(self.w3[i], a2, self.b3[i])
            activated_value = self.sigmoid(value)
            output.append(activated_value)

        return output

    def predict_probability(self, x):
        output = self.forward(x)
        return output[0]

    def predict_class(self, x):
        probability = self.predict_probability(x)

        if probability >= 0.5:
            return 1

        return 0


def normalize_value(value, min_value, max_value):
    value = float(value)
    min_value = float(min_value)
    max_value = float(max_value)

    if max_value == min_value:
        return 0.0

    return (value - min_value) / (max_value - min_value)


def one_hot_encode(value, possible_values):
    value = int(float(value))
    encoded = []

    for possible in possible_values:
        possible = int(possible)

        if value == possible:
            encoded.append(1.0)
        else:
            encoded.append(0.0)

    return encoded


def patient_to_features(patient, preprocessing):
    features = []

    numeric_columns = preprocessing["numeric_columns"]
    categorical_columns = preprocessing["categorical_columns"]
    stats = preprocessing["stats"]

    for column in numeric_columns:
        normalized_value = normalize_value(
            patient[column],
            stats[column]["min"],
            stats[column]["max"]
        )

        features.append(normalized_value)

    for column, possible_values in categorical_columns.items():
        encoded_values = one_hot_encode(patient[column], possible_values)
        features.extend(encoded_values)

    return features


def load_model(path):
    if not os.path.exists(path):
        print("Error: model.json not found.")
        print()
        print("First train the model by running:")
        print("python train_ann.py")
        print()
        print("Expected model path:")
        print(path)
        exit()

    with open(path, "r") as file:
        model_data = json.load(file)

    return LoadedNeuralNetwork(model_data)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, MODEL_PATH)

    model = load_model(model_path)

    patient = {
        "age": 32,
        "sex": 1,
        "cp": 0,
        "trestbps": 125,
        "chol": 120,
        "fbs": 0,
        "restecg": 1,
        "thalach": 120,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 2,
        "thal": 2
    }

    features = patient_to_features(patient, model.preprocessing)

    probability = model.predict_probability(features)
    prediction = model.predict_class(features)

    print()
    print("Input Patient Data:")
    print(patient)
    print()

    print("Heart Disease Risk Probability:", round(probability * 100, 2), "%")

    if prediction == 1:
        print("Prediction: High Risk")
    else:
        print("Prediction: Low Risk")


if __name__ == "__main__":
    main()