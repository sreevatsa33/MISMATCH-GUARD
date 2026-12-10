import numpy as np


class BinarySymmetricChannel:
    def __init__(self, bit_error_probability=0.0, seed=None):
        if not 0 <= bit_error_probability <= 1:
            raise ValueError("Bit error probability must be between 0 and 1")
        self.bit_error_probability = bit_error_probability
        self.rng = np.random.default_rng(seed)

    def transmit(self, packet: bytes):
        if not isinstance(packet, bytes):
            raise TypeError("Packet must be bytes")
        data = np.frombuffer(packet, dtype=np.uint8).copy()
        flips = self.rng.random((len(data), 8)) < self.bit_error_probability
        masks = (1 << np.arange(8, dtype=np.uint8))
        xor_masks = np.sum(flips * masks, axis=1).astype(np.uint8)
        data ^= xor_masks
        return data.tobytes(), int(flips.sum())
