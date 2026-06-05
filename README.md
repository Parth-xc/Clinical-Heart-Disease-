# Clinical-Heart-Disease-
An End-to-End Medical Machine Learning Pipeline using Pandas, Seaborn, and a Keras Artificial Neural Network (ANN) to classify heart disease datasets.
# Binary Classification of Clinical Heart Disease using Multi-Layer Keras ANNs

This repository contains a clean implementation of a feedforward Artificial Neural Network (ANN) trained on the classic UCI Cleveland Heart Disease dataset. The project focuses on handling non-standard missing values, exploring clinical feature correlations, and optimizing a dense neural network to evaluate patient diagnostics.

## Dataset & Preprocessing Pipeline

The pipeline uses the Cleveland clinic dataset (303 records, 14 attributes). Because raw clinical data is frequently unformatted, the following data engineering steps were performed:

* **Anomaly Rectification:** The dataset marks missing values with a string character (`'?'`) instead of a standard null value. The script programmatically identifies these strings, converts them to NumPy NaN flags, and handles the gaps using median imputation.
* **Target Mapping:** The original dataset contains multi-class diagnostic labels ranging from 0 (Normal) to 4 (Severe). To frame this as a binary classification task, the labels were mapped to `0` (Healthy) and `1` (Heart Disease Presence).
* **Feature Standardization:** Because continuous variables like cholesterol (`chol`) and resting blood pressure (`trestbps`) scale significantly higher than categorical attributes, `StandardScaler` was applied exclusively to the training split to optimize gradient descent performance without data leakage.

## Model Architecture

The network is built sequentially using TensorFlow and Keras:

* **Layer 1 (Input/Hidden):** 32 units, ReLU activation function.
* **Regularization:** 20% Dropout to reduce dependency on specific nodes and control overfitting.
* **Layer 2 (Hidden):** 16 units, ReLU activation function.
* **Regularization:** 20% Dropout.
* **Layer 3 (Output):** 1 unit with a Sigmoid activation function to map the network output to a classification probability between 0.0 and 1.0.

The model is compiled using the **Adam optimizer** and evaluates loss via **Binary Crossentropy**.

## Primary Findings & Diagnostics

* **Accuracy:** The model consistently converges to an out-of-sample validation accuracy of approximately 82–86% over 50 epochs.
* **Clinical Insight:** Exploratory analysis highlights a strong negative correlation between the maximum heart rate achieved during exercise (`thalach`) and positive heart disease diagnoses, particularly as the patient's age advances.

---
Developed by Parth Bhagat
