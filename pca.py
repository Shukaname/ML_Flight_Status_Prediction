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
    # To avoid division by zero if a column is constant
    sigma[sigma == 0] = 1 
    # Vectorized normalization
    X_norm = (X - mu) / sigma
    return X_norm, mu, sigma

def normalisation(X_train, X_test):
    """normalisation of train and test data"""
    X_train_norm, mu, sigma = featureNormalize(X_train)
    X_test_norm = (X_test - mu) / sigma

    # add intercept term
    X_train_final = np.c_[np.ones(X_train_norm.shape[0]), X_train_norm]
    X_test_final = np.c_[np.ones(X_test_norm.shape[0]), X_test_norm]

    return X_train_final, X_test_final


def pca(X):

    #PCA Run principal component analysis on the dataset X
    #U, S = pca(X) computes eigenvectors of the covariance matrix of X
    #Returns the eigenvectors U, the eigenvalues (on diagonal) in S

    # Useful values
    m, n = X.shape

    U = np.zeros((n, n))
    S = np.zeros((n, n))
 
    S=(1/m)* (X.T @ X)
    U= np.linalg.svd(S)[0]
    
    return U, S

def projectData(X, U, K):
    """Computes the reduced data representation when projecting only on to the top k eigenvectors"""
    #   Z = projectData(X, U, K) computes the projection of 
    #   the normalized inputs X into the reduced dimensional space spanned by
    #   the first K columns of U. It returns the projected examples in Z.

    Z = np.zeros((X.shape[0], K)) 
    U_reduit = U[:, :K]
    Z = X @ U_reduit
    return Z

def recoverData(Z, U, K):
    """Recovers an approximation of the original data when using the projected data"""
    #   X_rec = recoverData(Z, U, K) recovers an approximation the 
    #   original data that has been reduced to K dimensions. It returns the
    #   approximate reconstruction in X_rec.

    X_rec = np.zeros((Z.shape[0], U.shape[0]));
    U_reduit = U[:, :K]
    X_rec= Z @ U_reduit.T
   
    return X_rec

def visualisation_variance(S):
    """show the cumulative explained variance to help choose K"""
    variance_expliquee = np.cumsum(S) / np.sum(S)
    plt.figure(figsize=(8, 4))
    plt.plot(variance_expliquee, 'o-')
    plt.title("Cumulative Explained Variance by PCA Components")
    plt.xlabel("Number of Components")
    plt.ylabel("Variance Ratio")
    plt.grid(True)
    plt.show()

def visualisation_conv(J_history):
    """visualisation of the convergence of the gradient descent"""
    plt.figure(figsize=(10, 5))
    plt.plot(J_history, '-b', lw=2)
    plt.title("Convergence of Gradient Descent")
    plt.xlabel('Number of Iterations')
    plt.ylabel('Cost J')
    plt.grid(True)
    plt.show()
    

def computeCostMulti(X, y, theta):
    """Compute cost for linear regression with multiple variables"""
    m = len(y)
    J = (1 / (2 * m)) * np.sum((X @ theta - y) ** 2)
    return J

def gradientDescentMulti(X, y, theta, alpha, num_iters):
    """Performs gradient descent to learn theta. Updates theta by taking num_iters gradient steps with learning rate alpha"""
    m = len(y)
    theta = theta.copy()
    J_history = []
    for i in range(num_iters):
        # On ajuste theta en fonction de l'erreur de prédiction
        theta -= alpha * (X.T @ (X @ theta - y)) / m
        J_history.append(computeCostMulti(X, y, theta))
    return theta, J_history


def run(X_train, X_test, y_train, K, alpha=0.1, num_iters=100):
    """ encapsulates the entire PCA process: normalization, PCA computation, projection, and regression training"""
    # Normalisation
    X_train_norm, mu, sigma = featureNormalize(X_train)
    X_test_norm = (X_test - mu) / sigma

    # computation of PCA
    U, S = pca(X_train_norm)

    # Projection into K dimensions
    Z_train = projectData(X_train_norm, U, K)
    Z_test = projectData(X_test_norm, U, K)

    # intercept term addition
    Z_train_final = np.c_[np.ones(Z_train.shape[0]), Z_train]
    Z_test_final = np.c_[np.ones(Z_test.shape[0]), Z_test]

   
    theta_init = np.zeros(Z_train_final.shape[1])
    theta_f, J_hist = gradientDescentMulti(Z_train_final, y_train, theta_init, alpha, num_iters)

    return Z_test_final, theta_f, J_hist, S



def predict_and_evaluate(X_test, y_test_reg, theta_final, K, seuil=5):
    """Predicts and evaluates the PCA regression model, providing both regression and classification insights based on a specified threshold """
    # prediction of the regression model
    predictions = X_test @ theta_final
    
    print(f"\n" + "="*60)
    print(f"EVALUATION ACP (K = {K} components, threshold {seuil} min)")
    print("="*60)

    # ------------------------- REGRESSION -------------------------
    print(f"\n--- Comparison Regression (threshold {seuil}min) ---")
    
    # Creation of the small comparison table (first 5 values)
    comparaison_reg = pd.DataFrame({
        'Prediction (min)': predictions[:5],
        'Reality (min)': y_test_reg[:5],
    })
    print(comparaison_reg.to_string(index=True))

    rmse = np.sqrt(mean_squared_error(y_test_reg, predictions))
    mae = mean_absolute_error(y_test_reg, predictions)
    accuracy_reg = np.mean(np.abs(predictions - y_test_reg) <= seuil) * 100

    print(f"\nAccuracy of the regression (margin ±{seuil}min) : {accuracy_reg:.2f} %")
    print(f"MAE Error : {mae:.2f} min | RMSE Error : {rmse:.2f} min")

    # ------------------------- CLASSIFICATION -------------------------
    print(f"\n--- Comparison Classification (Threshold {seuil}min) ---")

    pred_is_delay = (predictions > seuil).astype(int)
    true_is_delay = (y_test_reg > seuil).astype(int)
    
    # Creation of the comparison table for classification
    comparaison_class = pd.DataFrame({
        'Prediction': pred_is_delay[:5],
        'Reality': true_is_delay[:5],
        'Correct ?': (pred_is_delay[:5] == true_is_delay[:5])
    })

    # Mapping
    comparaison_class['Prediction'] = comparaison_class['Prediction'].replace({1: "Late", 0: "On Time"})
    comparaison_class['Reality'] = comparaison_class['Reality'].replace({1: "Late", 0: "On Time"})
    
    print(comparaison_class.to_string(index=True))

    accuracy_class = np.mean(pred_is_delay == true_is_delay) * 100
    cm = confusion_matrix(true_is_delay, pred_is_delay)

    print("\nConfusion Matrix :")
    print(f"True Negatives (On Time) : {cm[0,0]} | False Positives : {cm[0,1]}")
    print(f"False Negatives : {cm[1,0]} | True Positives (Delays) : {cm[1,1]}")

    print(f"\nAccuracy of the classification : {accuracy_class:.2f} %")
    
    return predictions