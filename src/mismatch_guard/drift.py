import numpy as np


def apply_decoder_drift(receiver, severity):
    n_classes = receiver.n_classes

    if severity < 2 or severity > n_classes:
        raise ValueError("Severity must be between 2 and n_classes")

    mapping = np.arange(n_classes)
    mapping[:severity] = np.roll(mapping[:severity], 1)

    receiver.set_mapping(mapping)
    return mapping.copy()
