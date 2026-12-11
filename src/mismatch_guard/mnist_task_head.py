import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images):
        return self.network(images)


class MNISTTaskHead:
    def __init__(
        self,
        checkpoint_path="data/mnist/reference_mnist_mlp.pt",
        metadata_path="data/mnist/reference_mnist_mlp.json",
        seed=20261211,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.metadata_path = Path(metadata_path)

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)

        if not self.metadata_path.is_file():
            raise FileNotFoundError(self.metadata_path)

        self.metadata = json.loads(self.metadata_path.read_text())

        checkpoint_hash = hashlib.sha256(
            self.checkpoint_path.read_bytes()
        ).hexdigest()

        if checkpoint_hash != self.metadata["checkpoint_sha256"]:
            raise ValueError("MNIST checkpoint hash does not match metadata")

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        self.model = MNISTClassifier()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.initial_head_weights = self.model.network[-1].weight.detach().clone()
        self.initial_head_bias = self.model.network[-1].bias.detach().clone()

        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)

        self.seed = seed
        self.drift_steps = 0
        self.drift_increment_std = 0.0

    @property
    def n_classes(self):
        return 10

    def _prepare_image(self, image):
        if isinstance(image, bytes):
            if len(image) != 784:
                raise ValueError("MNIST image payload must contain 784 bytes")
            image = np.frombuffer(image, dtype=np.uint8).copy()

        image = np.asarray(image)

        if image.shape == (28, 28):
            image = image.reshape(784)

        if image.shape != (784,):
            raise ValueError("MNIST input must have shape 28x28 or 784")

        if not np.issubdtype(image.dtype, np.number):
            raise TypeError("MNIST image must contain numeric pixel values")

        if not np.isfinite(image).all():
            raise ValueError("MNIST image contains non-finite values")

        if np.any(image < 0) or np.any(image > 255):
            raise ValueError("MNIST pixel values must be between 0 and 255")

        return torch.from_numpy(
            image.astype(np.float32) / 255.0
        ).unsqueeze(0)

    def predict(self, image):
        tensor = self._prepare_image(image)

        with torch.no_grad():
            logits = self.model(tensor)

        return int(logits.argmax(dim=1).item())

    def advance_drift(self, noise_std):
        if not np.isfinite(noise_std) or noise_std <= 0:
            raise ValueError("Drift noise standard deviation must be positive")

        layer = self.model.network[-1]

        weight_noise = torch.randn(
            layer.weight.shape,
            generator=self.generator,
            dtype=layer.weight.dtype,
        ) * noise_std

        bias_noise = torch.randn(
            layer.bias.shape,
            generator=self.generator,
            dtype=layer.bias.dtype,
        ) * noise_std

        with torch.no_grad():
            layer.weight.add_(weight_noise)
            layer.bias.add_(bias_noise)

        self.drift_steps += 1
        self.drift_increment_std = noise_std

        return self.drift_magnitude

    @property
    def drift_magnitude(self):
        layer = self.model.network[-1]

        weight_delta = layer.weight.detach() - self.initial_head_weights
        bias_delta = layer.bias.detach() - self.initial_head_bias

        weight_norm = torch.linalg.vector_norm(weight_delta)
        bias_norm = torch.linalg.vector_norm(bias_delta)

        return float(
            torch.sqrt(weight_norm.square() + bias_norm.square()).item()
        )

    def reset_drift(self):
        layer = self.model.network[-1]

        with torch.no_grad():
            layer.weight.copy_(self.initial_head_weights)
            layer.bias.copy_(self.initial_head_bias)

        self.drift_steps = 0
        self.drift_increment_std = 0.0
