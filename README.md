# Heart Disease Prediction

CardioSense is an academic heart-disease classification demo using the Cleveland heart dataset. It uses Scikit-learn for data preparation and TensorFlow/Keras only for its binary artificial neural network (ANN). It is not a medical diagnostic tool.

## Setup and run

From the project directory in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\train_ann.py
.\.venv\Scripts\python.exe src\app.py
```

Python 3.10 is required for the TensorFlow runtime used on native Windows.
Open <http://127.0.0.1:8000>. Train the model before starting the local web app. The trainer saves the Keras model, preprocessing transformer, and held-out evaluation metrics under `artifacts\`.

If you open the page with VS Code Live Server, start `src\app.py` in a separate terminal first. The page sends API requests to the Python service on port 8000; localhost Live Server origins are supported.

## Data preparation and training

- The dataset is split into training and test sets with an 80/20 stratified split.
- `MinMaxScaler` scales numeric features; `OneHotEncoder` encodes categorical features. Both are fit only on the training data.
- The ANN has 64-, 32-, and 16-unit ReLU hidden layers and a one-unit sigmoid output, with batch normalization, dropout, and L2 regularization to reduce overfitting.
- The training partition is split again, stratified, to create a validation set. The scaler and encoder are fit only on the model-fitting partition; the held-out test set is used only for final evaluation.
- Keras trains with binary cross-entropy and Adam (initial learning rate 0.001), using early stopping on validation AUC and learning-rate reduction on validation loss.
- Test-set accuracy, precision, recall, F1, ROC AUC, confusion matrix, validation AUC, and epoch count are printed and saved in `artifacts\metrics.json`.
- The web form sends patient measurements to the local Python API, which applies the saved preprocessing and model to return the probability and predicted class.

TensorFlow must be able to load its native runtime to train or run predictions. If Windows Application Control blocks a TensorFlow DLL, ask your administrator to allow the approved runtime or use an approved environment where TensorFlow is available.
