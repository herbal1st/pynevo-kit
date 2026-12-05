"""
Vectorized neural network activation functions and factory helper.
"""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from neural_network.layers import FloatArray, IntArray


class ActivationLinear:
    """
    Identity activation function.
    """

    def __init__(self) -> None:
        """
        Initializes linear activation state.
        """
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Passes inputs through unchanged.
        """
        if out_buffer is not None:
            np.copyto(out_buffer, input_data)
            self.output = out_buffer
            return self.output

        self.output = input_data
        return self.output

    def backward(self, dvalues: FloatArray) -> FloatArray:
        """
        Returns a copy of upstream gradients unchanged.
        """
        self.dinputs = dvalues.copy()
        return self.dinputs

    def predictions(self, outputs: FloatArray) -> FloatArray:
        """
        Returns raw continuous outputs as predictions.
        """
        return outputs


class ActivationReLU:
    """
    Rectified Linear Unit activation function.
    """

    def __init__(self) -> None:
        """
        Initializes ReLU state.
        """
        self.inputs: Optional[FloatArray] = None
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Applies max(0, x) element-wise.
        """
        if training:
            self.inputs = input_data

        zero = input_data.dtype.type(0.0)
        if out_buffer is not None:
            np.maximum(zero, input_data, out=out_buffer)
            self.output = out_buffer
            return self.output

        self.output = np.maximum(zero, input_data)
        return self.output

    def backward(self, dvalues: FloatArray) -> FloatArray:
        """
        Zeroes gradients where forward inputs were non-positive.
        """
        if self.inputs is None:
            raise RuntimeError(
                "Call forward(..., training=True) before backward()."
            )

        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0
        return self.dinputs

    def predictions(self, outputs: FloatArray) -> FloatArray:
        """
        Returns activated outputs directly.
        """
        return outputs


class ActivationLeakyReLU:
    """
    Leaky Rectified Linear Unit activation with gentle negative slope.
    """

    def __init__(self, slope: float = 0.01) -> None:
        """
        Initializes LeakyReLU with negative slope coefficient.
        """
        self.slope: float = float(slope)
        self.inputs: Optional[FloatArray] = None
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Computes max(slope * x, x) element-wise.
        """
        if training:
            self.inputs = input_data

        slp = input_data.dtype.type(self.slope)
        res = np.where(input_data > 0, input_data, input_data * slp)
        if out_buffer is not None:
            np.copyto(out_buffer, res)
            self.output = out_buffer
            return self.output

        self.output = res
        return self.output

    def backward(self, dvalues: FloatArray) -> FloatArray:
        """
        Passes dvalues where inputs were positive; scales by slope otherwise.
        """
        if self.inputs is None:
            raise RuntimeError(
                "Call forward(..., training=True) before backward()."
            )

        slp = dvalues.dtype.type(self.slope)
        grad = np.where(self.inputs > 0, dvalues, dvalues * slp)
        self.dinputs = grad.astype(dvalues.dtype, copy=False)
        return self.dinputs

    def predictions(self, outputs: FloatArray) -> FloatArray:
        """
        Returns activated outputs directly.
        """
        return outputs


class ActivationTanh:
    """
    Hyperbolic tangent activation function.
    """

    def __init__(self) -> None:
        """
        Initializes Tanh state.
        """
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Applies tanh(x) element-wise.
        """
        if out_buffer is not None:
            np.tanh(input_data, out=out_buffer)
            self.output = out_buffer
            return self.output

        self.output = np.tanh(input_data)
        return self.output

    def backward(self, dvalues: FloatArray) -> FloatArray:
        """
        Computes dvalues * (1 - tanh(x)^2).
        """
        if self.output is None:
            raise RuntimeError("Call forward() before backward().")

        one = self.output.dtype.type(1.0)
        self.dinputs = dvalues * (one - self.output * self.output)
        return self.dinputs

    def predictions(self, outputs: FloatArray) -> FloatArray:
        """
        Returns activated outputs directly.
        """
        return outputs


class ActivationSigmoid:
    """
    Logistic sigmoid activation function with overflow protection.
    """

    def __init__(self) -> None:
        """
        Initializes Sigmoid state.
        """
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Applies 1 / (1 + exp(-x)) element-wise.
        """
        limit = 88.0 if input_data.dtype == np.float32 else 500.0
        clipped = np.clip(input_data, -limit, limit)

        if out_buffer is not None:
            one = out_buffer.dtype.type(1.0)
            np.negative(clipped, out=out_buffer)
            np.exp(out_buffer, out=out_buffer)
            np.add(out_buffer, one, out=out_buffer)
            np.divide(one, out_buffer, out=out_buffer)
            self.output = out_buffer
            return self.output

        one = clipped.dtype.type(1.0)
        self.output = one / (one + np.exp(-clipped))
        return self.output

    def backward(self, dvalues: FloatArray) -> FloatArray:
        """
        Computes dvalues * output * (1 - output).
        """
        if self.output is None:
            raise RuntimeError("Call forward() before backward().")

        one = self.output.dtype.type(1.0)
        self.dinputs = dvalues * (one - self.output) * self.output
        return self.dinputs

    def predictions(self, outputs: FloatArray) -> IntArray:
        """
        Converts probabilities into binary 0/1 predictions.
        """
        return (outputs > 0.5).astype(np.int_)


class SoftmaxLayer:
    """
    Numerically stable softmax normalization with temperature scaling.
    """

    def __init__(
        self, temperature: float = 1.0, use_base_2: bool = False
    ) -> None:
        """
        Initializes Softmax scaling settings.
        """
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        self.temperature: float = temperature
        self.use_base_2: bool = use_base_2
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Calculates probability distributions over the last axis.
        """
        batch = (
            input_data[np.newaxis, :] if input_data.ndim == 1 else input_data
        )
        shifted = batch - np.max(batch, axis=1, keepdims=True)
        if self.temperature != 1.0:
            shifted = shifted / batch.dtype.type(self.temperature)

        exp_vals = np.exp2(shifted) if self.use_base_2 else np.exp(shifted)
        sums = np.sum(exp_vals, axis=1, keepdims=True)

        if out_buffer is not None:
            np.divide(exp_vals, sums, out=out_buffer)
            self.output = out_buffer
            return self.output

        self.output = exp_vals / sums
        return self.output

    def backward(self, dvalues: FloatArray) -> FloatArray:
        """
        Computes vectorized Jacobian-gradient product for softmax.
        """
        if self.output is None:
            raise RuntimeError("Call forward() before backward().")

        grad = dvalues[np.newaxis, :] if dvalues.ndim == 1 else dvalues
        dot = np.sum(self.output * grad, axis=1, keepdims=True)
        dinputs = self.output * (grad - dot)

        scale = (
            (np.log(2.0) if self.use_base_2 else 1.0) / self.temperature
        )
        if scale != 1.0:
            dinputs = dinputs * dinputs.dtype.type(scale)

        self.dinputs = dinputs
        return self.dinputs

    def predictions(self, outputs: FloatArray) -> IntArray:
        """
        Returns the argmax class index per sample.
        """
        return np.argmax(outputs, axis=1)


class ActivationSine:
    """
    Periodic sinusoidal activation function (SIREN).
    """

    def __init__(self, omega: float = 1.0) -> None:
        """
        Initializes SIREN activation with frequency multiplier omega.
        """
        if omega <= 0.0:
            raise ValueError("omega must be positive.")
        self.omega: float = float(omega)
        self.inputs: Optional[FloatArray] = None
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Applies sin(omega * x) element-wise.
        """
        if training:
            self.inputs = input_data

        scaled = input_data * input_data.dtype.type(self.omega)
        if out_buffer is not None:
            np.sin(scaled, out=out_buffer)
            self.output = out_buffer
            return self.output

        self.output = np.sin(scaled)
        return self.output

    def backward(self, dvalues: FloatArray) -> FloatArray:
        """
        Computes dvalues * omega * cos(omega * x).
        """
        if self.inputs is None:
            raise RuntimeError(
                "Call forward(..., training=True) before backward()."
            )

        w = dvalues.dtype.type(self.omega)
        self.dinputs = dvalues * w * np.cos(self.inputs * w)
        return self.dinputs

    def predictions(self, outputs: FloatArray) -> FloatArray:
        """
        Returns activated outputs directly.
        """
        return outputs


ActivationComponent = Union[
    ActivationLinear,
    ActivationReLU,
    ActivationLeakyReLU,
    ActivationTanh,
    ActivationSigmoid,
    SoftmaxLayer,
    ActivationSine,
]

ACTIVATION_TYPES: Tuple[type, ...] = (
    ActivationLinear,
    ActivationReLU,
    ActivationLeakyReLU,
    ActivationTanh,
    ActivationSigmoid,
    SoftmaxLayer,
    ActivationSine,
)


def create_activation(
    name: str, kwargs: Optional[Dict[str, Any]] = None
) -> ActivationComponent:
    """
    Instantiates an activation layer by name across the supported palette.
    """
    key = name.lower()
    if key == "linear":
        return ActivationLinear()
    if key == "relu":
        return ActivationReLU()
    if key in ("leaky_relu", "leakyrelu"):
        return ActivationLeakyReLU(**(kwargs or {}))
    if key == "tanh":
        return ActivationTanh()
    if key == "sigmoid":
        return ActivationSigmoid()
    if key == "softmax":
        return SoftmaxLayer(**(kwargs or {}))
    if key in ("sine", "sin"):
        return ActivationSine(**(kwargs or {}))
    raise ValueError(f"Unknown activation: {name}")
