import numpy as np


class SemanticProbeBank:
    def __init__(self, n_classes=10):
        if n_classes < 2 or n_classes > 256:
            raise ValueError("n_classes must be between 2 and 256")
        self.n_classes = n_classes
        self.codewords = np.eye(n_classes, dtype=np.uint8)

    def get_probe(self, class_id: int) -> bytes:
        if not 0 <= class_id < self.n_classes:
            raise ValueError("Invalid class ID")
        return self.codewords[class_id].tobytes()

    def decode_features(self, payload: bytes):
        if len(payload) != self.n_classes:
            raise ValueError("Invalid semantic feature payload")
        return np.frombuffer(payload, dtype=np.uint8).astype(np.float32)
