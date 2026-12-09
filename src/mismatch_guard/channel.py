
import numpy as np


class SymbolSubstitutionChannel:
    def __init__(self, error_probability=0.0, seed=None):
        if not 0 <= error_probability <= 1:
            raise ValueError("Error probability must be between 0 and 1")

        self.error_probability = error_probability
        self.rng = np.random.default_rng(seed)

    def transmit(self, representations):
        representations = np.asarray(representations)
        if representations.ndim != 2:
            raise ValueError("Representations must be two-dimensional")

        n_classes = representations.shape[1]
        received = representations.copy()
        original_symbols = np.argmax(representations, axis=1)

        corrupted = self.rng.random(len(original_symbols)) < self.error_probability

        for index in np.flatnonzero(corrupted):
            alternatives = np.delete(
                np.arange(n_classes),
                original_symbols[index]
            )
            replacement = self.rng.choice(alternatives)
            received[index] = 0
            received[index, replacement] = 1

        return received, corrupted
