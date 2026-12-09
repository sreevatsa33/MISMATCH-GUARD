import numpy as np


class SemanticEncoder:
    def __init__(self, n_classes=10):
        if n_classes < 2:
            raise ValueError("n_classes must be at least 2")
        self.n_classes = n_classes
        self.codebook = np.eye(n_classes, dtype=np.float64)

    def encode(self, labels):
        labels = np.asarray(labels, dtype=int)
        if np.any(labels < 0) or np.any(labels >= self.n_classes):
            raise ValueError("Semantic label outside codebook range")
        return self.codebook[labels]


class SemanticReceiver:
    def __init__(self, n_classes=10):
        self.n_classes = n_classes
        self.decoder_mapping = np.arange(n_classes)

    def decode(self, representations):
        representations = np.asarray(representations, dtype=np.float64)
        if representations.ndim != 2:
            raise ValueError("Representations must be a two-dimensional array")
        if representations.shape[1] != self.n_classes:
            raise ValueError("Representation dimension mismatch")
        encoded_labels = np.argmax(representations, axis=1)
        return self.decoder_mapping[encoded_labels].copy()

    def set_mapping(self, mapping):
        mapping = np.asarray(mapping, dtype=int)
        if mapping.shape != (self.n_classes,):
            raise ValueError("Invalid decoder mapping shape")
        if not np.array_equal(np.sort(mapping), np.arange(self.n_classes)):
            raise ValueError("Decoder mapping must be a permutation")
        self.decoder_mapping = mapping.copy()

    def reset(self):
        self.decoder_mapping = np.arange(self.n_classes)
