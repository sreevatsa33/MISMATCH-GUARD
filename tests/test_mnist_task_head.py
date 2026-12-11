import numpy as np
import pytest
import torch

from src.mismatch_guard.mnist_data import load_mnist
from src.mismatch_guard.mnist_task_head import MNISTTaskHead


def test_clean_receiver_produces_valid_predictions():
    images, _, _, _ = load_mnist()
    receiver = MNISTTaskHead()

    for index in [0, 1, 2, 100, 500, 1000]:
        prediction = receiver.predict(images[index])
        assert 0 <= prediction <= 9


def test_clean_receiver_is_deterministic():
    images, _, _, _ = load_mnist()

    first = MNISTTaskHead()
    second = MNISTTaskHead()

    for index in [0, 1, 2, 100, 500, 1000]:
        assert first.predict(images[index]) == second.predict(images[index])


def test_receiver_accepts_serialized_image():
    images, _, _, _ = load_mnist()

    receiver = MNISTTaskHead()

    prediction = receiver.predict(images[0].tobytes())

    assert isinstance(prediction, int)
    assert 0 <= prediction <= 9


def test_receiver_rejects_invalid_image_shape():
    receiver = MNISTTaskHead()

    with pytest.raises(ValueError):
        receiver.predict(np.zeros(100, dtype=np.uint8))


def test_receiver_rejects_invalid_pixel_values():
    receiver = MNISTTaskHead()

    image = np.zeros((28, 28), dtype=np.int16)
    image[0, 0] = 300

    with pytest.raises(ValueError):
        receiver.predict(image)


def test_stochastic_drift_changes_task_head():
    receiver = MNISTTaskHead(seed=12345)

    initial_magnitude = receiver.drift_magnitude
    magnitude = receiver.advance_drift(0.01)

    assert initial_magnitude == 0.0
    assert magnitude > 0.0
    assert receiver.drift_steps == 1


def test_drift_is_reproducible_for_same_seed():
    first = MNISTTaskHead(seed=12345)
    second = MNISTTaskHead(seed=12345)

    first.advance_drift(0.01)
    second.advance_drift(0.01)

    assert first.drift_magnitude == second.drift_magnitude
    assert torch.equal(
        first.model.network[-1].weight,
        second.model.network[-1].weight,
    )


def test_drift_accumulates_across_steps():
    receiver = MNISTTaskHead(seed=12345)

    receiver.advance_drift(0.01)
    first_magnitude = receiver.drift_magnitude

    receiver.advance_drift(0.01)
    second_magnitude = receiver.drift_magnitude

    assert receiver.drift_steps == 2
    assert first_magnitude > 0.0
    assert second_magnitude != first_magnitude


def test_reset_restores_original_task_head():
    receiver = MNISTTaskHead(seed=12345)

    original_weights = receiver.model.network[-1].weight.detach().clone()
    original_bias = receiver.model.network[-1].bias.detach().clone()

    receiver.advance_drift(0.05)
    receiver.reset_drift()

    assert torch.equal(
        receiver.model.network[-1].weight,
        original_weights,
    )
    assert torch.equal(
        receiver.model.network[-1].bias,
        original_bias,
    )
    assert receiver.drift_magnitude == 0.0
    assert receiver.drift_steps == 0
