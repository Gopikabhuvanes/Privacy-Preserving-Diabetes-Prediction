# models/dp_model.py
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from utils.differential_privacy import DifferentialPrivacy

class DPLogisticRegression:
    def __init__(self, epsilon=1.0, mechanism="gaussian", n_epochs=100, learning_rate=0.05, 
                 batch_size=32, clip_norm=1.0, delta=1e-5):
        self.epsilon = epsilon
        self.mechanism = mechanism.lower()
        self.n_epochs = n_epochs
        self.lr = learning_rate
        self.batch_size = batch_size
        self.clip_norm = clip_norm
        self.delta = delta

        self.dp = DifferentialPrivacy(epsilon=epsilon, delta=delta, sensitivity=clip_norm)
        
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def _sigmoid(self, z):
        z = np.clip(z, -250, 250)
        return 1 / (1 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.loss_history = []

        for epoch in range(self.n_epochs):
            # Shuffle
            indices = np.random.permutation(n_samples)
            X_shuf, y_shuf = X[indices], y[indices]
            epoch_loss = 0.0

            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                X_batch = X_shuf[start:end]
                y_batch = y_shuf[start:end]

                # Forward pass
                z = X_batch @ self.weights + self.bias
                y_pred = self._sigmoid(z)

                # Gradient
                error = y_pred - y_batch
                grad_w = X_batch.T @ error / len(y_batch)
                grad_b = np.mean(error)

                # Apply Differential Privacy (Clip + Noise)
                grad_w = self.dp.perturb_gradients(grad_w, clip_norm=self.clip_norm, mechanism=self.mechanism)
                grad_b = float(self.dp.apply_gaussian(grad_b) if self.mechanism == "gaussian" 
                              else self.dp.apply_laplace(grad_b))

                # Update parameters
                self.weights -= self.lr * grad_w
                self.bias -= self.lr * grad_b

                # Track loss (for visualization)
                loss = -np.mean(y_batch * np.log(y_pred + 1e-15) + (1 - y_batch) * np.log(1 - y_pred + 1e-15))
                epoch_loss += loss

            self.loss_history.append(epoch_loss / ((n_samples // self.batch_size) + 1))

    def predict_proba(self, X):
        return self._sigmoid(X @ self.weights + self.bias)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)

        return {
            "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
            "auc_roc": round(roc_auc_score(y_test, y_proba) * 100, 2) if len(np.unique(y_test)) > 1 else 50.0,
            "precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
            "recall": round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
            "f1_score": round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
            "loss_history": [round(l, 4) for l in self.loss_history],
            "epsilon": self.epsilon,
            "mechanism": self.mechanism,
            "privacy_level": DifferentialPrivacy.privacy_loss(self.epsilon)
        }