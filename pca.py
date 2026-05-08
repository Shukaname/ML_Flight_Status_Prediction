import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, mean_squared_error, mean_absolute_error
import separate_data as sd


def call_data_preparation(data, size = 1.0):
    """Prépare les données"""
    X_train_final, X_test_final, y_train_reg, y_test_reg, y_train_class, y_test_class = sd.separate_data(data, size)
    return X_train_final, X_test_final, y_train_reg, y_test_reg, y_train_class, y_test_class


def featureNormalize(X):
    """Normalise les données"""
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    # Pour éviter la division par zéro si une colonne est constante
    sigma[sigma == 0] = 1 
    # Normalisation vectorisée
    X_norm = (X - mu) / sigma
    return X_norm, mu, sigma

def normalisation(X_train, X_test):
    X_train_norm, mu, sigma = featureNormalize(X_train)
    X_test_norm = (X_test - mu) / sigma

    # Ajout de l'intercept
    X_train_final = np.c_[np.ones(X_train_norm.shape[0]), X_train_norm]
    X_test_final = np.c_[np.ones(X_test_norm.shape[0]), X_test_norm]

    return X_train_final, X_test_final


def pca(X):

    #PCA Run principal component analysis on the dataset X
    #U, S = pca(X) computes eigenvectors of the covariance matrix of X
    #Returns the eigenvectors U, the eigenvalues (on diagonal) in S

    # Useful values
    m, n = X.shape
    # You should return this values correctly
    U = np.zeros((n, n))
    S = np.zeros((n, n))
 
    S=(1/m)* (X.T @ X)
    U= np.linalg.svd(S)[0]
    
    return U, S

def projectData(X, U, K):
    #PROJECTDATA Computes the reduced data representation when projecting only on to the top k eigenvectors
    #   Z = projectData(X, U, K) computes the projection of 
    #   the normalized inputs X into the reduced dimensional space spanned by
    #   the first K columns of U. It returns the projected examples in Z.
    

    # You need to return the following variables correctly.
    Z = np.zeros((X.shape[0], K)) 
    U_reduit = U[:, :K]
    Z = X @ U_reduit
    return Z

def recoverData(Z, U, K):
    #RECOVERDATA Recovers an approximation of the original data when using the 
    #projected data
    #   X_rec = RECOVERDATA(Z, U, K) recovers an approximation the 
    #   original data that has been reduced to K dimensions. It returns the
    #   approximate reconstruction in X_rec.
    # You need to return the following variables correctly.
    X_rec = np.zeros((Z.shape[0], U.shape[0]));
    U_reduit = U[:, :K]
    X_rec= Z @ U_reduit.T
   
    return X_rec

def visualisation_variance(S):
    """Affiche la variance expliquée cumulée (utile pour choisir K)."""
    variance_expliquee = np.cumsum(S) / np.sum(S)
    plt.figure(figsize=(8, 4))
    plt.plot(variance_expliquee, 'o-')
    plt.title("Variance expliquée cumulée")
    plt.xlabel("Nombre de composantes")
    plt.ylabel("Ratio de variance")
    plt.grid(True)
    plt.show()

def visualisation_conv(J_history):
    plt.figure(figsize=(10, 5))
    plt.plot(J_history, '-b', lw=2)
    plt.title("Convergence de la descente de gradient")
    plt.xlabel('Nombre d\'itérations')
    plt.ylabel('Coût J')
    plt.grid(True)
    plt.show()
    
    
    
def predict_and_evaluate(X_test, y_test_reg, theta_final, seuil=15):
    # Calcul des prédictions (retard en minutes)
    predictions = X_test @ theta_final
    
    # Calcul de l'erreur moyenne
    mae = np.mean(np.abs(predictions - y_test_reg))
    print(f"Erreur moyenne absolue : {mae:.2f} minutes")
    
    # Comparaison : Prédiction de retard (binaire) vs Réel
    pred_is_delay = (predictions > seuil).astype(int)
    real_is_delay = (y_test_reg > seuil).astype(int)
    
    return predictions

def computeCostMulti(X, y, theta):
    m = len(y)
    J = (1 / (2 * m)) * np.sum((X @ theta - y) ** 2)
    return J

def gradientDescentMulti(X, y, theta, alpha, num_iters):
    m = len(y)
    theta = theta.copy()
    J_history = []
    for i in range(num_iters):
        # On ajuste theta en fonction de l'erreur de prédiction
        theta -= alpha * (X.T @ (X @ theta - y)) / m
        J_history.append(computeCostMulti(X, y, theta))
    return theta, J_history


"""X_norm, mu = featureNormalize(X);
[U, S] = pca(X_norm);
print(X_norm.shape);

K = 100;
Z = projectData(X_norm, U, K);

print('The projected data Z has a size of:', Z.shape);

X_rec  = recoverData(Z, U, K);

X_train_norm, mu, sigma = featureNormalize(X_train_final)

# 3. Normalisation "Transform" sur Test (On utilise mu et sigma de train !)
X_test_norm = (X_test - mu) / sigma

# 4. Apprentissage de l'ACP sur Train uniquement
[U, S] = pca(X_train_norm)

# 5. Projection des deux ensembles vers K dimensions

Z_train = projectData(X_train_norm, U, K)
Z_test = projectData(X_test_norm, U, K)"""


def run(X_train, X_test, y_train, K, alpha=0.1, num_iters=100):
    """
    Encapsule toute la logique ACP et entraînement.
    """
    # 1. Normalisation
    X_train_norm, mu, sigma = featureNormalize(X_train)
    X_test_norm = (X_test - mu) / sigma

    # 2. Calcul des vecteurs propres (PCA) sur le train uniquement
    U, S = pca(X_train_norm)

    # 3. Projection vers l'espace réduit K
    Z_train = projectData(X_train_norm, U, K)
    Z_test = projectData(X_test_norm, U, K)

    # 4. Ajout de l'intercept pour la régression
    Z_train_final = np.c_[np.ones(Z_train.shape[0]), Z_train]
    Z_test_final = np.c_[np.ones(Z_test.shape[0]), Z_test]

   
    theta_init = np.zeros(Z_train_final.shape[1])
    theta_f, J_hist = gradientDescentMulti(Z_train_final, y_train, theta_init, alpha, num_iters)

    return Z_test_final, theta_f, J_hist, S