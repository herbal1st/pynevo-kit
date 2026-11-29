"""
Vectorized neural network layers and activation functions.
"""

from typing import Optional, Tuple

import numpy as np
from numpy.typing import DTypeLike, NDArray

FloatArray = NDArray[np.floating]
IntArray = NDArray[np.int_]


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
        mask = np.random.binomial(
            1, self.keep_rate, size=input_data.shape
        ).astype(input_data.dtype, copy=False)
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


class LateralDenseBlock:
    """
    Composite parallel layer summing trunk and lateral side activations.
    """

    def __init__(
        self,
        input_count: int,
        neuron_count: int,
        *,
        trunk_activation: str = "tanh",
        side_activation: str = "relu",
        trunk_init: str = "xavier",
        side_init: str = "he",
        weight_scale: float = 0.01,
        weight_l1: float = 0.0,
        weight_l2: float = 0.0,
        bias_l1: float = 0.0,
        bias_l2: float = 0.0,
        dtype: DTypeLike = np.float32,
    ) -> None:
        """
        Initializes parallel trunk and side dense layers and activations.
        """
        self.dtype: np.dtype = np.dtype(dtype)
        self.trunk_dense: NeuralDenseLayer = NeuralDenseLayer(
            input_count,
            neuron_count,
            weight_init=trunk_init,
            weight_scale=weight_scale,
            weight_l1=weight_l1,
            weight_l2=weight_l2,
            bias_l1=bias_l1,
            bias_l2=bias_l2,
            dtype=dtype,
        )
        self.side_dense: NeuralDenseLayer = NeuralDenseLayer(
            input_count,
            neuron_count,
            weight_init=side_init,
            weight_scale=weight_scale,
            weight_l1=weight_l1,
            weight_l2=weight_l2,
            bias_l1=bias_l1,
            bias_l2=bias_l2,
            dtype=dtype,
        )
        self.trunk_act = self._make_act(trunk_activation)
        self.side_act = self._make_act(side_activation)

        self.trunk_output: Optional[FloatArray] = None
        self.side_output: Optional[FloatArray] = None
        self.output: Optional[FloatArray] = None
        self.dinputs: Optional[FloatArray] = None

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Computes fused sum Z = Trunk(X) + Side(X).
        """
        t_lin = self.trunk_dense.forward(input_data, training=training)
        s_lin = self.side_dense.forward(input_data, training=training)

        t_out = self.trunk_act.forward(t_lin, training=training)
        s_out = self.side_act.forward(s_lin, training=training)

        self.trunk_output = t_out
        self.side_output = s_out

        if out_buffer is not None:
            np.add(t_out, s_out, out=out_buffer)
            self.output = out_buffer
            return self.output

        self.output = t_out + s_out
        return self.output

    def backward(
        self, dvalues: FloatArray, accumulate: bool = False
    ) -> FloatArray:
        """
        Bifurcates gradients into both branches and sums input gradients.
        """
        dt = self.trunk_act.backward(dvalues)
        ds = self.side_act.backward(dvalues)

        d_trunk = self.trunk_dense.backward(dt, accumulate=accumulate)
        d_side = self.side_dense.backward(ds, accumulate=accumulate)

        self.dinputs = d_trunk + d_side
        return self.dinputs

    def reset_gradients(self) -> None:
        """
        Clears stored gradients on both dense layers.
        """
        self.trunk_dense.reset_gradients()
        self.side_dense.reset_gradients()

    def regularization_loss(self) -> float:
        """
        Calculates combined regularization penalty for both branches.
        """
        return (
            self.trunk_dense.regularization_loss()
            + self.side_dense.regularization_loss()
        )

    @staticmethod
    def _make_act(name: str):
        """
        Internal activation factory supporting the full 5-function palette.
        """
        key = name.lower()
        if key == "tanh":
            return ActivationTanh()
        if key == "relu":
            return ActivationReLU()
        if key in ("leaky_relu", "leakyrelu"):
            return ActivationLeakyReLU()
        if key == "linear":
            return ActivationLinear()
        if key == "sigmoid":
            return ActivationSigmoid()
        raise ValueError(f"Unknown activation: {name}")
