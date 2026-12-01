"""
Vectorized loss functions and fused output-loss primitives.
"""

from typing import Any, Iterable, Optional

import numpy as np
from numpy.typing import NDArray

from neural_network.activations import SoftmaxLayer
from neural_network.layers import FloatArray, IntArray, NeuralDenseLayer


class Loss:
    """
    Base class for differentiable loss functions.
    """

    def __init__(self) -> None:
        """
        Initializes gradient storage.
        """
        self.dinputs: Optional[FloatArray] = None

    def calculate(self, y_pred: FloatArray, y_true: NDArray[Any]) -> float:
        """
        Computes the mean scalar loss over a batch.
        """
        sample_losses = self.forward(y_pred, y_true)
        return float(np.mean(sample_losses))

    def forward(
        self, y_pred: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes per-sample loss values.
        """
        raise NotImplementedError

    def backward(
        self, dvalues: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes normalized loss gradients with respect to predictions.
        """
        raise NotImplementedError

    @staticmethod
    def regularization_loss(layers: Iterable[NeuralDenseLayer]) -> float:
        """
        Sums L1 and L2 regularization penalties across dense layers.
        """
        return sum(layer.regularization_loss() for layer in layers)


class LossCategoricalCrossentropy(Loss):
    """
    Categorical cross-entropy loss for sparse or one-hot class targets.
    """

    def forward(
        self, y_pred: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes negative log-likelihood per sample.
        """
        samples = len(y_pred)
        clipped = np.clip(y_pred, 1e-7, 1.0 - 1e-7)

        if y_true.ndim == 1:
            confidences = clipped[np.arange(samples), y_true]
        elif y_true.ndim == 2:
            confidences = np.sum(clipped * y_true, axis=1)
        else:
            raise ValueError("y_true must be 1D sparse or 2D one-hot.")

        return -np.log(confidences)

    def backward(
        self, dvalues: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes normalized cross-entropy gradient.
        """
        samples = len(dvalues)
        labels = dvalues.shape[1]
        clipped = np.clip(dvalues, 1e-7, 1.0 - 1e-7)

        if y_true.ndim == 1:
            target = np.eye(labels, dtype=dvalues.dtype)[y_true]
        else:
            target = y_true.astype(dvalues.dtype, copy=False)

        norm = dvalues.dtype.type(samples)
        self.dinputs = (-target / clipped) / norm
        return self.dinputs


class SoftmaxCategoricalCrossentropy:
    """
    Fused base-e Softmax activation and Categorical Cross-Entropy loss.
    """

    def __init__(self) -> None:
        """
        Initializes combined Softmax and cross-entropy components.
        """
        self.activation: SoftmaxLayer = SoftmaxLayer()
        self.loss: LossCategoricalCrossentropy = LossCategoricalCrossentropy()
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(self, inputs: FloatArray, y_true: NDArray[Any]) -> float:
        """
        Applies softmax to logits and returns mean cross-entropy loss.
        """
        self.output = self.activation.forward(inputs)
        return self.loss.calculate(self.output, y_true)

    def backward(
        self, dvalues: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes fast combined gradient (probabilities - one_hot) / N.
        """
        samples = len(dvalues)
        labels = np.argmax(y_true, axis=1) if y_true.ndim == 2 else y_true

        grad = dvalues.copy()
        grad[np.arange(samples), labels] -= 1
        self.dinputs = grad / dvalues.dtype.type(samples)
        return self.dinputs

    def predictions(self, outputs: FloatArray) -> IntArray:
        """
        Returns argmax class predictions from softmax probabilities.
        """
        return self.activation.predictions(outputs)


class LossBinaryCrossentropy(Loss):
    """
    Binary cross-entropy loss for independent binary outputs.
    """

    def forward(
        self, y_pred: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes mean binary cross-entropy across output channels.
        """
        clipped = np.clip(y_pred, 1e-7, 1.0 - 1e-7)
        target = y_true.astype(clipped.dtype, copy=False)
        one = clipped.dtype.type(1.0)
        losses = -(
            target * np.log(clipped) + (one - target) * np.log(one - clipped)
        )
        return np.mean(losses, axis=-1)

    def backward(
        self, dvalues: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes normalized binary cross-entropy gradient.
        """
        samples = len(dvalues)
        outputs = dvalues.shape[1] if dvalues.ndim > 1 else 1
        clipped = np.clip(dvalues, 1e-7, 1.0 - 1e-7)
        target = y_true.astype(dvalues.dtype, copy=False)
        one = dvalues.dtype.type(1.0)
        scale = dvalues.dtype.type(1.0 / (outputs * samples))

        grad = -(target / clipped - (one - target) / (one - clipped))
        self.dinputs = grad * scale
        return self.dinputs


class LossMeanSquaredError(Loss):
    """
    Mean Squared Error (L2) loss for continuous targets.
    """

    def forward(
        self, y_pred: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes mean squared error across output channels.
        """
        diff = y_true.astype(y_pred.dtype, copy=False) - y_pred
        return np.mean(diff * diff, axis=-1)

    def backward(
        self, dvalues: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes normalized MSE gradient.
        """
        samples = len(dvalues)
        outputs = dvalues.shape[1] if dvalues.ndim > 1 else 1
        target = y_true.astype(dvalues.dtype, copy=False)
        factor = dvalues.dtype.type(-2.0 / (outputs * samples))

        self.dinputs = factor * (target - dvalues)
        return self.dinputs


class LossMeanAbsoluteError(Loss):
    """
    Mean Absolute Error (L1) loss for continuous targets.
    """

    def forward(
        self, y_pred: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes mean absolute error across output channels.
        """
        diff = y_true.astype(y_pred.dtype, copy=False) - y_pred
        return np.mean(np.abs(diff), axis=-1)

    def backward(
        self, dvalues: FloatArray, y_true: NDArray[Any]
    ) -> FloatArray:
        """
        Computes normalized MAE subgradient.
        """
        samples = len(dvalues)
        outputs = dvalues.shape[1] if dvalues.ndim > 1 else 1
        target = y_true.astype(dvalues.dtype, copy=False)
        factor = dvalues.dtype.type(1.0 / (outputs * samples))

        self.dinputs = np.sign(dvalues - target) * factor
        return self.dinputs
