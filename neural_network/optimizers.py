"""
Gradient-based parameter optimizers with internal state tracking.
"""

from typing import Dict, Iterable, Tuple

import numpy as np

from neural_network.layers import FloatArray, NeuralDenseLayer

ParamPair = Tuple[FloatArray, FloatArray]
AdamState = Tuple[FloatArray, FloatArray, FloatArray, FloatArray]


class BaseOptimizer:
    """
    Base class providing learning-rate decay and step orchestration.
    """

    def __init__(self, learning_rate: float, decay: float = 0.0) -> None:
        """
        Initializes base learning rate and decay schedule.
        """
        self.learning_rate: float = learning_rate
        self.current_learning_rate: float = learning_rate
        self.decay: float = decay
        self.iterations: int = 0

    def pre_update_params(self) -> None:
        """
        Updates the current learning rate prior to parameter steps.
        """
        if self.decay > 0.0:
            self.current_learning_rate = self.learning_rate * (
                1.0 / (1.0 + self.decay * self.iterations)
            )

    def update_params(self, layer: NeuralDenseLayer) -> None:
        """
        Applies parameter updates to a single dense layer.
        """
        raise NotImplementedError

    def post_update_params(self) -> None:
        """
        Advances the iteration counter after parameter updates.
        """
        self.iterations += 1

    def step(self, layers: Iterable[NeuralDenseLayer]) -> None:
        """
        Runs a full pre-update, parameter-update, and post-update cycle.
        """
        self.pre_update_params()
        for layer in layers:
            self.update_params(layer)
        self.post_update_params()


class OptimizerSGD(BaseOptimizer):
    """
    Stochastic Gradient Descent optimizer with optional momentum.
    """

    def __init__(
        self,
        learning_rate: float = 1.0,
        decay: float = 0.0,
        momentum: float = 0.0,
    ) -> None:
        """
        Initializes SGD hyperparameters and momentum state map.
        """
        super().__init__(learning_rate=learning_rate, decay=decay)
        self.momentum: float = momentum
        self._momentums: Dict[int, ParamPair] = {}

    def update_params(self, layer: NeuralDenseLayer) -> None:
        """
        Updates layer weights and biases using SGD or momentum.
        """
        if layer.dweights is None or layer.dbiases is None:
            return

        dtype = layer.weights.dtype
        lr = dtype.type(self.current_learning_rate)

        if self.momentum <= 0.0:
            layer.weights -= lr * layer.dweights
            layer.biases -= lr * layer.dbiases
            return

        layer_id = id(layer)
        if layer_id not in self._momentums:
            self._momentums[layer_id] = (
                np.zeros_like(layer.weights),
                np.zeros_like(layer.biases),
            )

        mom = dtype.type(self.momentum)
        w_mom, b_mom = self._momentums[layer_id]
        w_update = mom * w_mom - lr * layer.dweights
        b_update = mom * b_mom - lr * layer.dbiases
        self._momentums[layer_id] = (w_update, b_update)

        layer.weights += w_update
        layer.biases += b_update


class OptimizerAdagrad(BaseOptimizer):
    """
    Adaptive Gradient (Adagrad) optimizer.
    """

    def __init__(
        self,
        learning_rate: float = 1.0,
        decay: float = 0.0,
        epsilon: float = 1e-7,
    ) -> None:
        """
        Initializes Adagrad hyperparameters and squared-gradient caches.
        """
        super().__init__(learning_rate=learning_rate, decay=decay)
        self.epsilon: float = epsilon
        self._caches: Dict[int, ParamPair] = {}

    def update_params(self, layer: NeuralDenseLayer) -> None:
        """
        Updates layer parameters scaled by accumulated squared gradients.
        """
        if layer.dweights is None or layer.dbiases is None:
            return

        layer_id = id(layer)
        if layer_id not in self._caches:
            self._caches[layer_id] = (
                np.zeros_like(layer.weights),
                np.zeros_like(layer.biases),
            )

        w_cache, b_cache = self._caches[layer_id]
        w_cache += layer.dweights * layer.dweights
        b_cache += layer.dbiases * layer.dbiases

        dtype = layer.weights.dtype
        lr = dtype.type(self.current_learning_rate)
        eps = dtype.type(self.epsilon)

        layer.weights -= lr * layer.dweights / (np.sqrt(w_cache) + eps)
        layer.biases -= lr * layer.dbiases / (np.sqrt(b_cache) + eps)


class OptimizerRMSprop(BaseOptimizer):
    """
    Root Mean Square Propagation (RMSprop) optimizer.
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        decay: float = 0.0,
        epsilon: float = 1e-7,
        rho: float = 0.9,
    ) -> None:
        """
        Initializes RMSprop hyperparameters and moving-average caches.
        """
        super().__init__(learning_rate=learning_rate, decay=decay)
        self.epsilon: float = epsilon
        self.rho: float = rho
        self._caches: Dict[int, ParamPair] = {}

    def update_params(self, layer: NeuralDenseLayer) -> None:
        """
        Updates layer parameters using exponential moving-average caches.
        """
        if layer.dweights is None or layer.dbiases is None:
            return

        layer_id = id(layer)
        if layer_id not in self._caches:
            self._caches[layer_id] = (
                np.zeros_like(layer.weights),
                np.zeros_like(layer.biases),
            )

        dtype = layer.weights.dtype
        rho = dtype.type(self.rho)
        one_minus_rho = dtype.type(1.0 - self.rho)
        lr = dtype.type(self.current_learning_rate)
        eps = dtype.type(self.epsilon)

        w_cache, b_cache = self._caches[layer_id]
        w_cache[:] = rho * w_cache + one_minus_rho * (
            layer.dweights * layer.dweights
        )
        b_cache[:] = rho * b_cache + one_minus_rho * (
            layer.dbiases * layer.dbiases
        )

        layer.weights -= lr * layer.dweights / (np.sqrt(w_cache) + eps)
        layer.biases -= lr * layer.dbiases / (np.sqrt(b_cache) + eps)


class OptimizerAdam(BaseOptimizer):
    """
    Adaptive Moment Estimation (Adam) optimizer.
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        decay: float = 0.0,
        epsilon: float = 1e-7,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
    ) -> None:
        """
        Initializes Adam hyperparameters and moment state dictionaries.
        """
        super().__init__(learning_rate=learning_rate, decay=decay)
        self.epsilon: float = epsilon
        self.beta_1: float = beta_1
        self.beta_2: float = beta_2
        self._states: Dict[int, AdamState] = {}

    def update_params(self, layer: NeuralDenseLayer) -> None:
        """
        Updates layer parameters using bias-corrected first and second moments.
        """
        if layer.dweights is None or layer.dbiases is None:
            return

        layer_id = id(layer)
        if layer_id not in self._states:
            self._states[layer_id] = (
                np.zeros_like(layer.weights),
                np.zeros_like(layer.weights),
                np.zeros_like(layer.biases),
                np.zeros_like(layer.biases),
            )

        dtype = layer.weights.dtype
        b1 = dtype.type(self.beta_1)
        b2 = dtype.type(self.beta_2)
        one_minus_b1 = dtype.type(1.0 - self.beta_1)
        one_minus_b2 = dtype.type(1.0 - self.beta_2)
        corr_1 = dtype.type(1.0 - self.beta_1 ** (self.iterations + 1))
        corr_2 = dtype.type(1.0 - self.beta_2 ** (self.iterations + 1))
        lr = dtype.type(self.current_learning_rate)
        eps = dtype.type(self.epsilon)

        w_m, w_v, b_m, b_v = self._states[layer_id]
        w_m[:] = b1 * w_m + one_minus_b1 * layer.dweights
        b_m[:] = b1 * b_m + one_minus_b1 * layer.dbiases
        w_v[:] = b2 * w_v + one_minus_b2 * (layer.dweights * layer.dweights)
        b_v[:] = b2 * b_v + one_minus_b2 * (layer.dbiases * layer.dbiases)

        w_m_hat = w_m / corr_1
        b_m_hat = b_m / corr_1
        w_v_hat = w_v / corr_2
        b_v_hat = b_v / corr_2

        layer.weights -= lr * w_m_hat / (np.sqrt(w_v_hat) + eps)
        layer.biases -= lr * b_m_hat / (np.sqrt(b_v_hat) + eps)
