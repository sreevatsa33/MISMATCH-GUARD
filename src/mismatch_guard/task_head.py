import numpy as np


class LinearTaskHead:
    def __init__(self, n_classes=10):
        if n_classes < 2 or n_classes > 256:
            raise ValueError("n_classes must be between 2 and 256")
        self.n_classes = n_classes
        self.weights = np.eye(n_classes, dtype=np.float32)

    def predict(self, features) -> int:
        features = np.asarray(features, dtype=np.float32)
        if features.shape != (self.n_classes,):
            raise ValueError("Feature vector has an invalid shape")
        logits = features @ self.weights
        return int(np.argmax(logits))

    def apply_permutation_drift(self, severity: int):
        if not 0 <= severity <= self.n_classes:
            raise ValueError("Invalid drift severity")
        self.weights = np.eye(self.n_classes, dtype=np.float32)
        if severity >= 2:
            indices = np.arange(severity)
            self.weights[indices] = np.eye(self.n_classes, dtype=np.float32)[
                np.roll(indices, -1)
            ]
