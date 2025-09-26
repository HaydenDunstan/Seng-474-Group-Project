from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os

def main():
    file_path = 'data_scaled.csv'
    dataset = pd.read_csv(file_path)
    
    y = dataset.iloc[:, 0].values
    X = dataset.iloc[:, 1:].values
    y = y.astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
    
    best_params = tune_hyperparameters(X_train, X_test, y_train, y_test, X, y)
    plot_train_test_accuracy(X_train, X_test, y_train, y_test, best_params)
    train_and_evaluate(X_train, X_test, y_train, y_test, best_params)

def tune_hyperparameters(X_train, X_test, y_train, y_test, X, y):
    print("Tuning Hyperparameters Using K-Fold Cross-Validation")
    C_values = np.logspace(-3, 3, 20)
    penalties = ['l1', 'l2']
    class_weights = [None, 'balanced']
    best_params = {}
    best_accuracy = 0
    results = []

    for penalty in penalties:
        for class_weight in class_weights:
            for C in C_values:
                solver = 'liblinear'

                model = LogisticRegression(
                    C=C, penalty=penalty, class_weight=class_weight,
                    solver=solver, max_iter=5000, random_state=42
                )
                try:
                    accuracy = k_fold_cv(X, y, model)
                    print(f"C={C:.5f}, Penalty={penalty}, Class Weight={class_weight}, Accuracy: {accuracy:.4f}")
                    results.append((C, penalty, class_weight, accuracy))

                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_params = {'C': C, 'penalty': penalty, 'class_weight': class_weight}
                except:
                    continue

    print(f"Best Parameters: {{'C': {float(best_params['C']):.4f}, 'penalty': '{best_params['penalty']}', 'class_weight': {best_params['class_weight']}}} with Accuracy: {best_accuracy:.4f}")

    # Plotting
    # Plotting
    plt.figure(figsize=(12, 6))
    for penalty in penalties:
        for class_weight in class_weights:
            filtered = [(C, acc) for C, p, cw, acc in results if p == penalty and cw == class_weight]
            if len(filtered) == 0:
                continue  # Skip if nothing to plot
            C_vals, acc_vals = zip(*filtered)
            label = f"{penalty}, weight={class_weight}"
            plt.plot(C_vals, acc_vals, marker='o', label=label)

    plt.xscale('log')
    plt.xlabel('C (Inverse Regularization Strength)')
    plt.ylabel('Mean Accuracy')
    plt.title('Hyperparameter Tuning Results')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    output_folder = "C:/UNI/Data Mining/Group Project/plots"
    os.makedirs(output_folder, exist_ok=True)
    plt.savefig(os.path.join(output_folder, "tuning_accuracy.png"), dpi=300, bbox_inches='tight')
    plt.close()

    return best_params

def plot_train_test_accuracy(X_train, X_test, y_train, y_test, best_params):
    print("Plotting Training and Testing Accuracy vs. C")
    C_values = np.logspace(-3, 3, 20)
    train_accuracies = []
    test_accuracies = []
    
    for C in C_values:
        model = LogisticRegression(C=C, penalty=best_params['penalty'], class_weight=best_params['class_weight'], solver='liblinear', max_iter=5000, random_state=42)
        model.fit(X_train, y_train)
        train_accuracies.append(model.score(X_train, y_train))
        test_accuracies.append(model.score(X_test, y_test))
    
    plt.figure()
    plt.plot(C_values, train_accuracies, marker='o', label='Training Accuracy')
    plt.plot(C_values, test_accuracies, marker='s', label='Testing Accuracy')
    plt.xscale('log')
    plt.xlabel('C Value')
    plt.ylabel('Accuracy')
    plt.title('Training vs Testing Accuracy with Different C Values')
    plt.legend()
    plt.grid()
    output_folder = "C:/UNI/Data Mining/Group Project/plots"
    os.makedirs(output_folder, exist_ok=True)
    plt.savefig(os.path.join(output_folder, "train_test_accuracy.png"), dpi=300, bbox_inches='tight')
    plt.close()

def train_and_evaluate(X_train, X_test, y_train, y_test, best_params):
    model = LogisticRegression(**best_params, solver='liblinear', max_iter=5000, random_state=42)
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    print(f"Final Logistic Regression Accuracy on Test Set: {accuracy:.4f}")
    y_pred = model.predict(X_test)
    print_confusion_matrix(y_test, y_pred, "Logistic Regression")

def print_confusion_matrix(y_test, y_pred, name):
    conf_matrix = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    ax = sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(name + " Confusion Matrix")
    ax.xaxis.set_ticklabels(["Benign", "Cancerous"])
    ax.yaxis.set_ticklabels(["Benign", "Cancerous"])
    output_folder = "C:/UNI/Data Mining/Group Project/plots"
    os.makedirs(output_folder, exist_ok=True)
    plt.savefig(os.path.join(output_folder, "confusion_matrix.png"), dpi=300, bbox_inches='tight')
    plt.close()

def k_fold_cv(X, y, model):
    k = 5
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]
    fold_size = len(X) // k
    accuracies = []

    for i in range(k):
        test_start = i * fold_size
        test_end = (i + 1) * fold_size
        X_train = np.concatenate((X[:test_start], X[test_end:]), axis=0)
        y_train = np.concatenate((y[:test_start], y[test_end:]), axis=0)
        X_test, y_test = X[test_start:test_end], y[test_start:test_end]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        accuracies.append(accuracy)

    return np.mean(accuracies)

main()
print("Done")
