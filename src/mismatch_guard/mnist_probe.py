import numpy as np
import torch


class MNISTProbeBank:
    def __init__(
        self,
        images,
        labels,
        reference_task_head,
        batch_size=512,
    ):
        images = np.asarray(images)
        labels = np.asarray(labels)

        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError("MNIST images must have shape (N, 28, 28)")

        if labels.ndim != 1 or len(images) != len(labels):
            raise ValueError("MNIST image and label counts must match")

        if len(images) == 0:
            raise ValueError("MNIST probe bank cannot be empty")

        if np.any(images > 255) or np.any(labels > 9):
            raise ValueError("Invalid MNIST pixel or label values")

        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.images = images.astype(np.uint8, copy=True)
        self.labels = labels.astype(np.uint8, copy=True)
        self.n_classes = 10
        self.n_probes = len(images)

        predictions = []

        with torch.no_grad():
            for start in range(0, self.n_probes, batch_size):
                batch = torch.from_numpy(
                    self.images[start:start + batch_size].astype(np.float32) / 255.0
                ).reshape(-1, 784)

                logits = reference_task_head.model(batch)
                predictions.append(
                    logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
                )

        self.reference_predictions = np.concatenate(predictions)

    def get_probe(self, sample_index):
        if not 0 <= sample_index < self.n_probes:
            raise ValueError("Invalid MNIST probe index")

        return self.images[sample_index].tobytes()

    def decode_features(self, payload):
        if not isinstance(payload, bytes) or len(payload) != 784:
            raise ValueError("MNIST challenge payload must contain 784 bytes")

        return np.frombuffer(payload, dtype=np.uint8).reshape(28, 28).copy()

    def expected_prediction(self, sample_index):
        if not 0 <= sample_index < self.n_probes:
            raise ValueError("Invalid MNIST probe index")

        return int(self.reference_predictions[sample_index])

    def ground_truth(self, sample_index):
        if not 0 <= sample_index < self.n_probes:
            raise ValueError("Invalid MNIST probe index")

        return int(self.labels[sample_index])
