import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, mean_squared_error, mean_absolute_error
import seaborn as sns 

def gaussianKernel(X1, X2, sigma):
    X1 = np.atleast_2d(X1)
    X2 = np.atleast_2d(X2)
    # Similarity matrix computation
    X1_sq = np.sum(X1**2, axis=1).reshape(-1, 1)
    X2_sq = np.sum(X2**2, axis=1).reshape(1, -1)
    
    # Distance matrix computation
    distances_sq = X1_sq + X2_sq - 2 * np.dot(X1, X2.T)
    
    sim = np.exp(-distances_sq / (2 * (sigma**2)))
    
    # If we have compared only two vectors, we return a single number (scalar)
    # Otherwise, we return the similarity matrix
    return sim.item() if sim.size == 1 else sim

def svmTrain(X, Y, C, kernelFunction, tol=1e-3, max_passes=5, args=(), class_weight=None):

    m, n = X.shape
    Y = Y.astype(float)
    # we keep a record of the original labels (0 and 1) for the weight dictionary
    Y_original = Y.copy()
    Y[Y == 0] = -1
    
    alphas = np.zeros(m)
    b = 0
    passes = 0
    
    # pre-computation of the kernel
    if kernelFunction.__name__ == 'gaussianKernel':
        sigma = args[0]
        K = np.zeros((m, m))
        for i in range(m):
            for j in range(i, m):
                K[i, j] = gaussianKernel(X[i, :], X[j, :], sigma)
                K[j, i] = K[i, j]
    else:
        K = np.dot(X, X.T)

    while passes < max_passes:
        num_changed_alphas = 0
        for i in range(m):
            Ci = C
            if class_weight is not None:
                Ci = C * class_weight.get(Y_original[i], 1.0)
            
            E_i = b + np.sum(alphas * Y * K[:, i]) - Y[i]
            
            if (Y[i] * E_i < -tol and alphas[i] < Ci) or (Y[i] * E_i > tol and alphas[i] > 0):
                j = np.random.choice([idx for idx in range(m) if idx != i])
                
                # specific C for the second alpha
                Cj = C
                if class_weight is not None:
                    Cj = C * class_weight.get(Y_original[j], 1.0)
                
                E_j = b + np.sum(alphas * Y * K[:, j]) - Y[j]
                
                old_ai, old_aj = alphas[i], alphas[j]
                
                # L and H computation for clipping
                if Y[i] != Y[j]:
                    L = max(0, alphas[j] - alphas[i])
                    H = min(Cj, Ci + alphas[j] - alphas[i])
                else:
                    L = max(0, alphas[i] + alphas[j] - Cj)
                    H = min(Ci, alphas[i] + alphas[j])
                
                if L == H: continue
                eta = 2 * K[i, j] - K[i, i] - K[j, j]
                if eta >= 0: continue
                
                alphas[j] -= (Y[j] * (E_i - E_j)) / eta
                alphas[j] = np.clip(alphas[j], L, H)
                if abs(alphas[j] - old_aj) < 1e-5: continue
                
                alphas[i] += Y[i] * Y[j] * (old_aj - alphas[j])
                
                b1 = b - E_i - Y[i]*(alphas[i]-old_ai)*K[i,i] - Y[j]*(alphas[j]-old_aj)*K[i,j]
                b2 = b - E_j - Y[i]*(alphas[i]-old_ai)*K[i,j] - Y[j]*(alphas[j]-old_aj)*K[j,j]
                b = b1 if 0 < alphas[i] < Ci else (b2 if 0 < alphas[j] < Cj else (b1 + b2) / 2)
                
                num_changed_alphas += 1
        passes = 0 if num_changed_alphas > 0 else passes + 1

    return {'X': X, 'y': Y, 'kernel': kernelFunction, 'b': b, 'alphas': alphas, 'args': args}

def svmPredict_vectorized(model, X):
    # kernel computation between X and the training data
    K = gaussianKernel(X, model['X'], model['args'][0])
    
    # The prediction is a simple matrix product : sum(alpha * y * Kernel) + b
    # model['alphas'] * model['y'] is a weight vector for each training point
    p = np.dot(K, model['alphas'] * model['y']) + model['b']
    
    return (p >= 0).astype(int)


def visualisation_svm(y_real, y_pred):
    cm = confusion_matrix(y_real, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=["On Time", "Late"], 
                yticklabels=["On Time", "Late"])
    
    plt.title("confusion matrix - SVM")
    plt.ylabel('Reality')
    plt.xlabel('Prediction')
    plt.show()

def predict_and_evaluate_svm(X_test_std, y_test_is_delay, model_trained):
    # prediction via the trained SVM model
    preds_bin = svmPredict_vectorized(model_trained, X_test_std)
    
    print(f"\n" + "="*50)
    print(f"EVALUATION SVM (Kernel RBF, Sigma={model_trained['args'][0]})")
    print("="*50)

    # Comparison table (5 first values)
    comparaison = pd.DataFrame({
        'Prediction': preds_bin[:5],
        'Reality': y_test_is_delay[:5],
        'Correct ?': (preds_bin[:5] == y_test_is_delay[:5])
    })
    
    # Mapping 
    comparaison['Prediction'] = comparaison['Prediction'].replace({1: "Late", 0: "On Time"})
    comparaison['Reality'] = comparaison['Reality'].replace({1: "Late", 0: "On Time"})
    
    print("\n--- Classification Comparison (5 first examples) ---")
    print(comparaison.to_string(index=True))

    # metrics computation
    accuracy = np.mean(preds_bin == y_test_is_delay) * 100
    
    # manual computation of precision for the "Late" class
    tp = np.sum((preds_bin == 1) & (y_test_is_delay == 1))
    fp = np.sum((preds_bin == 1) & (y_test_is_delay == 0))
    precision_retard = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0

    print(f"\nAccuracy of the classification : {accuracy:.2f} %")
    print(f"Precision specific to late arrivals   : {precision_retard:.2f} %")
    
    # visual plot of the matrix
    visualisation_svm(y_test_is_delay, preds_bin)
    
    return preds_bin