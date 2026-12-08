"""
Composite multi-branch neural network layer blocks.
"""

from typing import Any, Dict, Optional

import numpy as np
from numpy.typing import DTypeLike

from neural_network.activations import (
    ActivationComponent,
    create_activation,
)
from neural_network.layers import FloatArray, NeuralDenseLayer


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
        trunk_kwargs: Optional[Dict[str, Any]] = None,
        side_kwargs: Optional[Dict[str, Any]] = None,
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
        self.trunk_act: ActivationComponent = create_activation(
            trunk_activation, trunk_kwargs
        )
        self.side_act: ActivationComponent = create_activation(
            side_activation, side_kwargs
        )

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
