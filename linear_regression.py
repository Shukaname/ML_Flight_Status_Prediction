import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, mean_squared_error, mean_absolute_error
import separate_data as sd



def call_data_preparation(data, size = 1.0):
    """data preparation"""
    X_train_final, X_test_final, y_train_reg, y_test_reg, y_train_class, y_test_class = sd.separate_data(data, size)
    return X_train_final, X_test_final, y_train_reg, y_test_reg, y_train_class, y_test_class


def featureNormalize(X):
    """data normalisation"""
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    # to avoid division by zero if a column is constant
    sigma[sigma == 0] = 1 
    # Vectorised normalisation 
    X_norm = (X - mu) / sigma

    return X_norm, mu, sigma

def normalisation(X_train, X_test):
    """normalisation of train and test data"""
    X_train_norm, mu, sigma = featureNormalize(X_train)
    X_test_norm = (X_test - mu) / sigma

    # intercept term
    X_train_final = np.c_[np.ones(X_train_norm.shape[0]), X_train_norm]
    X_test_final = np.c_[np.ones(X_test_norm.shape[0]), X_test_norm]

    return X_train_final, X_test_final

def computeCostMulti(X, y, theta):
    """Compute cost for linear regression with multiple variables"""
    m = len(y)
    diff = X @ theta - y
    J = (1 / (2 * m)) * np.dot(diff, diff)
    return J

def gradientDescentMulti(X, y, theta, alpha, num_iters):
    """Performs gradient descent to learn theta. Updates theta by taking num_iters gradient steps with learning rate alpha"""
    m = len(y)
    theta = theta.copy()
    J_history = []
    for i in range(num_iters):
        theta -= alpha * (X.T @ (X @ theta - y)) / m
        J_history.append(computeCostMulti(X, y, theta))
    return theta, J_history

def visualisation_conv(J_history):
    """visualisation of the convergence of the gradient descent"""
    plt.figure(figsize=(10, 5))
    plt.plot(J_history, '-b', lw=2)
    plt.title("Convergence of the gradient descent")
    plt.xlabel('Number of iterations')
    plt.ylabel('Cost J')
    plt.grid(True)
    plt.show()

def predict_and_evaluate(X_test, y_test_reg, theta_final, seuil=5):
    """prediction and evaluation of the regression and classification results"""
    predictions = X_test @ theta_final
    
    print(f"\n" + "="*60)
    print(f"EVALUATION LINEAR REGRESSION (threshold {seuil} min)")
    print("="*60)

    #-------------------------Regression------------------------------------
    print(f"\n--- EVALUATION REGRESSION (Threshold {seuil} min) ---")

    # Creation of the small comparison table (first 5 values)
    comparaison_reg = pd.DataFrame({
        'Prediction (min)': predictions[:5],
        'Reality (min)': y_test_reg[:5]
    })
    print(f"\n--- Comparison Regression (Threshold {seuil} min) ---")
    print(comparaison_reg)

    rmse = np.sqrt(mean_squared_error(y_test_reg, predictions))
    mae = mean_absolute_error(y_test_reg, predictions)
    accuracy_reg = np.mean(np.abs(predictions - y_test_reg) <= seuil) * 100

    print(f"Accuracy of the regression for a threshold of {seuil} minutes: {accuracy_reg:.2f} %")
    print(f"Mean Absolute Error (MAE) : {mae:.2f} min | Root Mean Square Error (RMSE) : {rmse:.2f} min")

    #-------------------------Classification------------------------------------

    pred_is_delay = (predictions > seuil).astype(int)
    true_is_delay = (y_test_reg > seuil).astype(int)
    accuracy_class = np.mean(pred_is_delay == true_is_delay) * 100
    
    print(f"\n--- EVALUATION CLASSIFICATION (Threshold {seuil} min) ---")

    # Creation of the comparison table for classification
    comparaison_class = pd.DataFrame({
        'Prediction': pred_is_delay[:5],
        'Reality': true_is_delay[:5],
        'Correct ?': (pred_is_delay[:5] == true_is_delay[:5])
    })

    # replace 0 and 1 by "On Time" and "Late" for better readability
    comparaison_class['Prediction'] = comparaison_class['Prediction'].replace({1: "Late", 0: "On Time"})
    comparaison_class['Reality'] = comparaison_class['Reality'].replace({1: "Late", 0: "On Time"})

    print(f"\n--- Comparison Classification (threshold of {seuil} min) ---")
    print(comparaison_class)
    
    cm = confusion_matrix(true_is_delay, pred_is_delay)
    print("\nConfusion matrix :")
    print(f"True Negatives (On Time) : {cm[0,0]} | False Positives : {cm[0,1]}")
    print(f"False Negatives : {cm[1,0]} | True Positives (Delays detected) : {cm[1,1]}")

    print(f"\nAccuracy of the classification for a threshold of {seuil} minutes: {accuracy_class:.2f} %")
    
    
    return predictions