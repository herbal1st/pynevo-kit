"""
Vectorized dense linear layers, weight initialization, and dropout.
"""

from typing import Optional, Tuple

import numpy as np
from numpy.typing import DTypeLike, NDArray

FloatArray = NDArray[np.floating]
IntArray = NDArray[np.int_]


class NeuralDenseLayer:
    """
    Fully connected linear layer with optional L1/L2 regularization.
    """

    def __init__(
        self,
        input_count: int,
        neuron_count: int,
        *,
        weight_init: str = "normal",
        weight_scale: float = 0.01,
        weight_l1: float = 0.0,
        weight_l2: float = 0.0,
        bias_l1: float = 0.0,
        bias_l2: float = 0.0,
        dtype: DTypeLike = np.float32,
    ) -> None:
        """
        Initializes weights, biases, and regularization parameters.
        """
        self.dtype: np.dtype = np.dtype(dtype)
        self.weights: FloatArray = _init_weights(
            input_count, neuron_count, weight_init, weight_scale, self.dtype
        )
        self.biases: FloatArray = np.zeros(
            (1, neuron_count), dtype=self.dtype
        )
        self.weight_l1: float = weight_l1
        self.weight_l2: float = weight_l2
        self.bias_l1: float = bias_l1
        self.bias_l2: float = bias_l2

        self.inputs: Optional[FloatArray] = None
        self.output: Optional[FloatArray] = None
        self.dweights: Optional[FloatArray] = None
        self.dbiases: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Computes the linear transformation X @ W + b.
        """
        batch = (
            input_data[np.newaxis, :] if input_data.ndim == 1 else input_data
        )
        if batch.dtype != self.dtype:
            batch = batch.astype(self.dtype, copy=False)

        if training:
            self.inputs = batch

        if out_buffer is not None:
            np.matmul(batch, self.weights, out=out_buffer)
            np.add(out_buffer, self.biases, out=out_buffer)
            self.output = out_buffer
            return self.output

        self.output = np.matmul(batch, self.weights) + self.biases
        return self.output

    def backward(
        self, dvalues: FloatArray, accumulate: bool = False
    ) -> FloatArray:
        """
        Computes parameter and input gradients for the layer.
        """
        if self.inputs is None:
            raise RuntimeError(
                "Call forward(..., training=True) before backward()."
            )

        grad = dvalues[np.newaxis, :] if dvalues.ndim == 1 else dvalues
        if grad.dtype != self.dtype:
            grad = grad.astype(self.dtype, copy=False)

        dw = np.matmul(self.inputs.T, grad)
        db = np.sum(grad, axis=0, keepdims=True)
        self._apply_regularization_gradients(dw, db)

        if (
            accumulate
            and self.dweights is not None
            and self.dbiases is not None
        ):
            self.dweights += dw
            self.dbiases += db
        else:
            self.dweights = dw
            self.dbiases = db

        self.dinputs = np.matmul(grad, self.weights.T)
        return self.dinputs

    def reset_gradients(self) -> None:
        """
        Clears stored parameter and input gradients.
        """
        self.dweights = None
        self.dbiases = None
        self.dinputs = None

    def get_parameters(self) -> Tuple[FloatArray, FloatArray]:
        """
        Returns references to the layer weights and biases.
        """
        return self.weights, self.biases

    def set_parameters(
        self, weights: FloatArray, biases: FloatArray
    ) -> None:
        """
        Replaces layer weights and biases after validating shapes.
        """
        if weights.shape != self.weights.shape:
            raise ValueError(
                f"Expected weights shape {self.weights.shape}, "
                f"got {weights.shape}."
            )
        if biases.shape != self.biases.shape:
            raise ValueError(
                f"Expected biases shape {self.biases.shape}, "
                f"got {biases.shape}."
            )

        self.weights = weights.astype(self.dtype, copy=False)
        self.biases = biases.astype(self.dtype, copy=False)

    def regularization_loss(self) -> float:
        """
        Calculates the L1 and L2 regularization penalty for this layer.
        """
        penalty = 0.0
        if self.weight_l1 > 0.0:
            penalty += self.weight_l1 * float(np.sum(np.abs(self.weights)))
        if self.weight_l2 > 0.0:
            penalty += self.weight_l2 * float(
                np.sum(self.weights * self.weights)
            )
        if self.bias_l1 > 0.0:
            penalty += self.bias_l1 * float(np.sum(np.abs(self.biases)))
        if self.bias_l2 > 0.0:
            penalty += self.bias_l2 * float(np.sum(self.biases * self.biases))
        return penalty

    def _apply_regularization_gradients(
        self, dweights: FloatArray, dbiases: FloatArray
    ) -> None:
        """
        Adds L1 and L2 regularization gradients in place.
        """
        one = self.dtype.type(1.0)
        two = self.dtype.type(2.0)

        if self.weight_l1 > 0.0:
            sign = np.where(self.weights < 0, -one, one)
            dweights += self.dtype.type(self.weight_l1) * sign
        if self.weight_l2 > 0.0:
            dweights += two * self.dtype.type(self.weight_l2) * self.weights
        if self.bias_l1 > 0.0:
            sign = np.where(self.biases < 0, -one, one)
            dbiases += self.dtype.type(self.bias_l1) * sign
        if self.bias_l2 > 0.0:
            dbiases += two * self.dtype.type(self.bias_l2) * self.biases


class LayerDropout:
    """
    Inverted dropout regularization layer.
    """

    def __init__(self, rate: float) -> None:
        """
        Initializes dropout with the given drop probability.
        """
        if not 0.0 <= rate < 1.0:
            raise ValueError("Dropout rate must be in [0.0, 1.0).")
        self.keep_rate: float = 1.0 - rate
        self.binary_mask: Optional[FloatArray] = None
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Applies scaled dropout mask during training; passes through otherwise.
        """
        if not training or self.keep_rate == 1.0:
            if out_buffer is not None:
                np.copyto(out_buffer, input_data)
                self.output = out_buffer
                return self.output
            self.output = input_data.copy()
            return self.output

        scale = input_data.dtype.type(1.0 / self.keep_rate)
        raw_mask = np.random.binomial(
            1, self.keep_rate, size=input_data.shape
        )
        mask = raw_mask.astype(input_data.dtype, copy=False)
        self.binary_mask = mask * scale

        if out_buffer is not None:
            np.multiply(input_data, self.binary_mask, out=out_buffer)
            self.output = out_buffer
            return self.output

        self.output = input_data * self.binary_mask
        return self.output

    def backward(self, dvalues: FloatArray) -> FloatArray:
        """
        Propagates gradients through the active dropout mask.
        """
        if self.binary_mask is None:
            self.dinputs = dvalues.copy()
            return self.dinputs

        self.dinputs = dvalues * self.binary_mask
        return self.dinputs


def _init_weights(
    input_count: int,
    neuron_count: int,
    weight_init: str,
    weight_scale: float,
    dtype: np.dtype,
) -> FloatArray:
    """
    Initializes a weight matrix according to the chosen strategy.
    """
    if input_count <= 0 or neuron_count <= 0:
        raise ValueError("input_count and neuron_count must be positive.")

    mode = weight_init.lower()
    if mode == "siren_first":
        bound = 1.0 / float(input_count)
        weights = np.random.uniform(
            -bound, bound, size=(input_count, neuron_count)
        )
        return weights.astype(dtype, copy=False)

    if mode == "siren":
        bound = float(np.sqrt(6.0 / input_count))
        weights = np.random.uniform(
            -bound, bound, size=(input_count, neuron_count)
        )
        return weights.astype(dtype, copy=False)

    if mode == "normal":
        scale = weight_scale
    elif mode == "he":
        scale = float(np.sqrt(2.0 / input_count))
    elif mode in ("xavier", "glorot"):
        scale = float(np.sqrt(1.0 / input_count))
    else:
        raise ValueError(f"Unknown weight_init mode: {weight_init}")

    weights = np.random.randn(input_count, neuron_count) * scale
    return weights.astype(dtype, copy=False)
