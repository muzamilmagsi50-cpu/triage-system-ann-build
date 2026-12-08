"""A small feed-forward neural network library written with NumPy only.

Everything a network needs to learn is implemented here by hand, so the
learning mechanism is visible instead of hidden inside a framework:

    layers       Dense (He / Xavier init), BatchNorm, Dropout, activations
    loss         softmax cross-entropy with class weights and label smoothing
    backprop     every layer has an explicit backward() that returns dL/dinput
                 and stores dL/dweights
    optimisers   SGD (momentum, Nesterov), RMSprop, Adam, AdamW
    schedules    constant, step decay, cosine annealing, reduce-on-plateau
    training     mini-batches, gradient clipping, early stopping on a
                 validation split with best-weight restore, loss history

`ANNClassifier` wraps it all in the scikit-learn estimator interface, so the
network drops into the same preprocessing + SMOTE + calibration pipeline that
the classical ML version of this project used.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------


class Layer:
    """Base layer. Layers with weights expose them through `params()`."""

    def forward(self, x: np.ndarray, training: bool) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def backward(self, grad: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def params(self) -> list[tuple[np.ndarray, np.ndarray, bool]]:
        """(parameter, gradient, apply_weight_decay) triples. Updated in place."""
        return []

    def describe(self) -> str:
        return type(self).__name__


class Dense(Layer):
    """Fully connected layer: y = x W + b."""

    def __init__(self, n_in: int, n_out: int, init: str, rng: np.random.Generator):
        if init == "he":  # suits ReLU-family activations
            std = math.sqrt(2.0 / n_in)
        else:  # Xavier / Glorot, suits tanh and the output layer
            std = math.sqrt(2.0 / (n_in + n_out))
        self.W = rng.normal(0.0, std, size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x, training):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad):
        self.dW[...] = self.x.T @ grad
        self.db[...] = grad.sum(axis=0)
        return grad @ self.W.T

    def params(self):
        return [(self.W, self.dW, True), (self.b, self.db, False)]

    def describe(self):
        return f"Dense({self.W.shape[0]}→{self.W.shape[1]})"


class ReLU(Layer):
    def forward(self, x, training):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask


class LeakyReLU(Layer):
    def __init__(self, slope: float = 0.01):
        self.slope = slope

    def forward(self, x, training):
        self.mask = x > 0
        return np.where(self.mask, x, self.slope * x)

    def backward(self, grad):
        return np.where(self.mask, grad, self.slope * grad)


class ELU(Layer):
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def forward(self, x, training):
        self.x = x
        self.out = np.where(x > 0, x, self.alpha * (np.exp(np.minimum(x, 0)) - 1))
        return self.out

    def backward(self, grad):
        return grad * np.where(self.x > 0, 1.0, self.out + self.alpha)


class Tanh(Layer):
    def forward(self, x, training):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad):
        return grad * (1.0 - self.out**2)


ACTIVATIONS = {"relu": ReLU, "leaky_relu": LeakyReLU, "elu": ELU, "tanh": Tanh}


class BatchNorm(Layer):
    """Batch normalisation (Ioffe & Szegedy, 2015).

    Training uses the mini-batch mean/variance and updates running estimates;
    inference uses the running estimates so one patient can be scored alone.
    """

    def __init__(self, n: int, momentum: float = 0.9, eps: float = 1e-5):
        self.gamma = np.ones(n)
        self.beta = np.zeros(n)
        self.dgamma = np.zeros(n)
        self.dbeta = np.zeros(n)
        self.running_mean = np.zeros(n)
        self.running_var = np.ones(n)
        self.momentum = momentum
        self.eps = eps

    def forward(self, x, training):
        if training:
            mean = x.mean(axis=0)
            var = x.var(axis=0)
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        else:
            mean, var = self.running_mean, self.running_var
        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.x_hat = (x - mean) * self.inv_std
        return self.gamma * self.x_hat + self.beta

    def backward(self, grad):
        n = grad.shape[0]
        self.dgamma[...] = (grad * self.x_hat).sum(axis=0)
        self.dbeta[...] = grad.sum(axis=0)
        dx_hat = grad * self.gamma
        return (self.inv_std / n) * (
            n * dx_hat - dx_hat.sum(axis=0) - self.x_hat * (dx_hat * self.x_hat).sum(axis=0)
        )

    def params(self):
        return [(self.gamma, self.dgamma, False), (self.beta, self.dbeta, False)]

    def describe(self):
        return "BatchNorm"


class Dropout(Layer):
    """Inverted dropout: scale at train time so inference needs no change."""

    def __init__(self, rate: float, rng: np.random.Generator):
        self.rate = rate
        self.rng = rng

    def forward(self, x, training):
        if not training or self.rate == 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.rate) / (1.0 - self.rate)
        return x * self.mask

    def backward(self, grad):
        return grad if self.mask is None else grad * self.mask

    def describe(self):
        return f"Dropout({self.rate:g})"


# ---------------------------------------------------------------------------
# Network and loss
# ---------------------------------------------------------------------------


class Network:
    def __init__(self, layers: list[Layer]):
        self.layers = layers

    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, grad: np.ndarray) -> None:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def n_params(self) -> int:
        return int(sum(p.size for p, _, _ in self.params()))

    def get_weights(self) -> list[np.ndarray]:
        state = [p.copy() for p, _, _ in self.params()]
        for layer in self.layers:
            if isinstance(layer, BatchNorm):
                state += [layer.running_mean.copy(), layer.running_var.copy()]
        return state

    def set_weights(self, state: list[np.ndarray]) -> None:
        it = iter(state)
        for p, _, _ in self.params():
            p[...] = next(it)
        for layer in self.layers:
            if isinstance(layer, BatchNorm):
                layer.running_mean = next(it).copy()
                layer.running_var = next(it).copy()


def build_network(
    n_in: int,
    n_out: int,
    hidden_layers: tuple[int, ...],
    activation: str,
    batch_norm: bool,
    dropout: float,
    rng: np.random.Generator,
) -> Network:
    init = "xavier" if activation == "tanh" else "he"
    layers: list[Layer] = []
    width = n_in
    for units in hidden_layers:
        layers.append(Dense(width, units, init, rng))
        if batch_norm:
            layers.append(BatchNorm(units))
        layers.append(ACTIVATIONS[activation]())
        if dropout > 0:
            layers.append(Dropout(dropout, rng))
        width = units
    layers.append(Dense(width, n_out, "xavier", rng))  # logits; softmax lives in the loss
    return Network(layers)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(
    logits: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    label_smoothing: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Weighted softmax cross-entropy. Returns (loss, dLoss/dlogits)."""
    n, k = logits.shape
    proba = softmax(logits)
    target = np.full((n, k), label_smoothing / k)
    target[np.arange(n), y] += 1.0 - label_smoothing
    w = np.ones(n) if sample_weight is None else sample_weight
    w = w / w.sum()
    loss = float(-(w * (target * np.log(proba + 1e-12)).sum(axis=1)).sum())
    grad = (proba - target) * w[:, None]
    return loss, grad


# ---------------------------------------------------------------------------
# Optimisers
# ---------------------------------------------------------------------------


class Optimizer:
    """Updates parameters in place from their gradients.

    `weight_decay` is classic L2 regularisation (added to the gradient) for
    every optimiser except AdamW, which decouples it from the adaptive step.
    Biases and BatchNorm parameters are never decayed.
    """

    def __init__(self, params, lr: float, weight_decay: float = 0.0):
        self.params = params
        self.lr = lr
        self.weight_decay = weight_decay
        self.t = 0

    def _grad(self, p, g, decay):
        return g + self.weight_decay * p if decay and self.weight_decay else g

    def step(self) -> None:
        self.t += 1
        for i, (p, g, decay) in enumerate(self.params):
            self._update(i, p, self._grad(p, g, decay))

    def _update(self, i, p, g):  # pragma: no cover
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, params, lr, weight_decay=0.0, momentum=0.0, nesterov=False):
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum
        self.nesterov = nesterov
        self.v = [np.zeros_like(p) for p, _, _ in params]

    def _update(self, i, p, g):
        if self.momentum:
            self.v[i] = self.momentum * self.v[i] + g
            g = g + self.momentum * self.v[i] if self.nesterov else self.v[i]
        p -= self.lr * g


class RMSprop(Optimizer):
    def __init__(self, params, lr, weight_decay=0.0, rho=0.9, eps=1e-8):
        super().__init__(params, lr, weight_decay)
        self.rho, self.eps = rho, eps
        self.s = [np.zeros_like(p) for p, _, _ in params]

    def _update(self, i, p, g):
        self.s[i] = self.rho * self.s[i] + (1 - self.rho) * g * g
        p -= self.lr * g / (np.sqrt(self.s[i]) + self.eps)


class Adam(Optimizer):
    decoupled = False

    def __init__(self, params, lr, weight_decay=0.0, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(params, lr, weight_decay)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p) for p, _, _ in params]
        self.v = [np.zeros_like(p) for p, _, _ in params]

    def _grad(self, p, g, decay):
        return g if self.decoupled else super()._grad(p, g, decay)

    def step(self) -> None:
        if self.decoupled and self.weight_decay:
            for p, _, decay in self.params:
                if decay:
                    p -= self.lr * self.weight_decay * p
        super().step()

    def _update(self, i, p, g):
        self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
        self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g * g
        m_hat = self.m[i] / (1 - self.beta1**self.t)  # bias correction
        v_hat = self.v[i] / (1 - self.beta2**self.t)
        p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    """Adam with decoupled weight decay (Loshchilov & Hutter, 2019)."""

    decoupled = True


OPTIMIZERS = {"sgd": SGD, "rmsprop": RMSprop, "adam": Adam, "adamw": AdamW}

OPTIMIZER_LABELS = {
    "sgd": "SGD",
    "rmsprop": "RMSprop",
    "adam": "Adam",
    "adamw": "AdamW",
}


# ---------------------------------------------------------------------------
# Learning-rate schedules
# ---------------------------------------------------------------------------


class LRSchedule:
    """Gives the learning rate for each epoch.

    constant  lr0 throughout
    step      halve every `step_size` epochs
    cosine    cosine annealing from lr0 down to lr0 / 100 over max_epochs
    plateau   halve when validation loss has not improved for `patience` epochs
    """

    def __init__(self, kind: str, lr0: float, max_epochs: int, step_size: int = 30, patience: int = 6):
        self.kind, self.lr0, self.max_epochs = kind, lr0, max_epochs
        self.step_size, self.patience = step_size, patience
        self.lr = lr0
        self._best = math.inf
        self._wait = 0

    def update(self, epoch: int, val_loss: float) -> float:
        if self.kind == "step":
            self.lr = self.lr0 * 0.5 ** (epoch // self.step_size)
        elif self.kind == "cosine":
            lr_min = self.lr0 / 100
            self.lr = lr_min + 0.5 * (self.lr0 - lr_min) * (1 + math.cos(math.pi * epoch / self.max_epochs))
        elif self.kind == "plateau":
            if val_loss < self._best - 1e-4:
                self._best, self._wait = val_loss, 0
            else:
                self._wait += 1
                if self._wait >= self.patience:
                    self.lr = max(self.lr * 0.5, self.lr0 / 100)
                    self._wait = 0
        return self.lr


# ---------------------------------------------------------------------------
# scikit-learn compatible classifier
# ---------------------------------------------------------------------------


class ANNClassifier(ClassifierMixin, BaseEstimator):
    """Multi-layer perceptron trained with mini-batch gradient descent.

    Parameters mirror the usual knobs of a deep learning framework. After
    `fit`, `history_` holds per-epoch train loss, validation loss, validation
    accuracy and learning rate, and `best_epoch_` the epoch whose weights were
    kept by early stopping.
    """

    def __init__(
        self,
        hidden_layers: tuple[int, ...] = (64, 32),
        activation: str = "relu",
        batch_norm: bool = False,
        dropout: float = 0.0,
        optimizer: str = "adam",
        learning_rate: float = 1e-3,
        momentum: float = 0.9,
        nesterov: bool = False,
        weight_decay: float = 0.0,
        lr_schedule: str = "constant",
        batch_size: int = 64,
        max_epochs: int = 200,
        patience: int = 20,
        validation_fraction: float = 0.15,
        label_smoothing: float = 0.0,
        class_weight: str | None = None,
        clip_norm: float | None = 5.0,
        random_state: int | None = None,
    ):
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.batch_norm = batch_norm
        self.dropout = dropout
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.nesterov = nesterov
        self.weight_decay = weight_decay
        self.lr_schedule = lr_schedule
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.label_smoothing = label_smoothing
        self.class_weight = class_weight
        self.clip_norm = clip_norm
        self.random_state = random_state

    # -- helpers ------------------------------------------------------------
    def _make_optimizer(self, params):
        kwargs = {"lr": self.learning_rate, "weight_decay": self.weight_decay}
        if self.optimizer == "sgd":
            kwargs.update(momentum=self.momentum, nesterov=self.nesterov)
        return OPTIMIZERS[self.optimizer](params, **kwargs)

    def _sample_weight(self, y_idx: np.ndarray) -> np.ndarray | None:
        if self.class_weight != "balanced":
            return None
        counts = np.bincount(y_idx, minlength=len(self.classes_))
        weights = len(y_idx) / (len(self.classes_) * np.maximum(counts, 1))
        return weights[y_idx]

    def _clip(self, params) -> None:
        if not self.clip_norm:
            return
        norm = math.sqrt(sum(float((g * g).sum()) for _, g, _ in params))
        if norm > self.clip_norm:
            for _, g, _ in params:
                g *= self.clip_norm / norm

    # -- sklearn API ----------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)

        # Hold out part of the training data to decide when to stop.
        if self.validation_fraction and len(X) >= 50:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y_idx, test_size=self.validation_fraction, stratify=y_idx,
                random_state=self.random_state,
            )
        else:
            X_tr, X_val, y_tr, y_val = X, X, y_idx, y_idx

        self.network_ = build_network(
            X.shape[1], len(self.classes_), tuple(self.hidden_layers), self.activation,
            self.batch_norm, self.dropout, rng,
        )
        params = self.network_.params()
        opt = self._make_optimizer(params)
        schedule = LRSchedule(self.lr_schedule, self.learning_rate, self.max_epochs)
        w_tr = self._sample_weight(y_tr)
        w_val = self._sample_weight(y_val)

        history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "lr": []}
        best_loss, best_state, best_epoch, wait = math.inf, None, 0, 0
        n = len(X_tr)
        batch = min(self.batch_size, n)

        for epoch in range(self.max_epochs):
            order = rng.permutation(n)
            running, seen = 0.0, 0
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                if len(idx) < 2 and self.batch_norm:
                    continue  # BatchNorm needs at least two rows
                logits = self.network_.forward(X_tr[idx], training=True)
                loss, grad = cross_entropy(
                    logits, y_tr[idx], None if w_tr is None else w_tr[idx], self.label_smoothing
                )
                self.network_.backward(grad)
                self._clip(params)
                opt.step()
                running += loss * len(idx)
                seen += len(idx)

            val_logits = self.network_.forward(X_val, training=False)
            val_loss, _ = cross_entropy(val_logits, y_val, w_val)
            val_acc = float((val_logits.argmax(axis=1) == y_val).mean())
            history["train_loss"].append(round(running / max(seen, 1), 5))
            history["val_loss"].append(round(val_loss, 5))
            history["val_accuracy"].append(round(val_acc, 5))
            history["lr"].append(float(f"{opt.lr:.3g}"))

            if val_loss < best_loss - 1e-4:
                best_loss, best_state, best_epoch, wait = val_loss, self.network_.get_weights(), epoch, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
            opt.lr = schedule.update(epoch + 1, val_loss)

        if best_state is not None:
            self.network_.set_weights(best_state)  # restore the best epoch, not the last
        self.history_ = history
        self.best_epoch_ = best_epoch + 1
        self.n_epochs_ = len(history["train_loss"])
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "network_")
        return softmax(self.network_.forward(np.asarray(X, dtype=np.float64), training=False))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    # -- reporting -----------------------------------------------------------
    def architecture(self) -> dict:
        check_is_fitted(self, "network_")
        layers = [layer.describe() for layer in self.network_.layers]
        return {
            "layers": [f"Input({self.n_features_in_})"] + layers + [f"Softmax({len(self.classes_)})"],
            "hidden_layers": list(self.hidden_layers),
            "activation": self.activation,
            "batch_norm": self.batch_norm,
            "dropout": self.dropout,
            "parameters": self.network_.n_params(),
            "optimizer": OPTIMIZER_LABELS[self.optimizer]
            + (" + Nesterov momentum" if self.optimizer == "sgd" and self.nesterov else "")
            + (" + momentum" if self.optimizer == "sgd" and not self.nesterov and self.momentum else ""),
            "learning_rate": self.learning_rate,
            "lr_schedule": self.lr_schedule,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "epochs_run": self.n_epochs_,
            "best_epoch": self.best_epoch_,
        }
