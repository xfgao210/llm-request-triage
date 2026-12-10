"""Double-DQN with NumPy inference and optional CUDA minibatch learning."""

import json

import numpy as np

from .environment import ACTIONS
from .observation import FULL_FEATURE_NAMES as FEATURES, RANKED_FEATURE_NAMES


VALID_FEATURE_SCHEMAS = (
    tuple(FEATURES),
    tuple(RANKED_FEATURE_NAMES),
)


class DQN:
    def __init__(self, seed=0, hidden=32, learning_rate=0.001, gamma=0.99, device="cpu",
                 discount_mode="decision", discount_time_unit_s=1.0, features=FEATURES, feature_names=None):
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
            raise ValueError("hidden must be a positive integer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("gamma must lie in [0, 1]")
        if discount_mode not in ("decision", "elapsed_time"):
            raise ValueError("discount_mode must be decision or elapsed_time")
        if isinstance(discount_time_unit_s, bool) or not np.isfinite(discount_time_unit_s) or discount_time_unit_s <= 0:
            raise ValueError("discount_time_unit_s must be positive and finite")
        if feature_names is not None:
            if tuple(features) != tuple(FEATURES) and tuple(features) != tuple(feature_names):
                raise ValueError("features and feature_names must agree")
            features = feature_names
        self.features = self.feature_names = tuple(features)
        if not self.features or len(set(self.features)) != len(self.features):
            raise ValueError("Feature names must be nonempty and unique")
        n_features = len(self.features)
        self.rng = np.random.default_rng(seed)
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.discount_mode = discount_mode
        self.discount_time_unit_s = discount_time_unit_s
        self.params = {
            "w1": self.rng.normal(0, np.sqrt(2 / n_features), (n_features, hidden)),
            "b1": np.zeros(hidden),
            "w2": self.rng.normal(0, np.sqrt(1 / hidden), (hidden, len(ACTIONS))),
            "b2": np.zeros(len(ACTIONS)),
        }
        self.target = self.copy_weights()
        self.m = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.v = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.updates = 0
        from .devices import resolve_device
        self.device = resolve_device(device)
        self._accelerator = None

    @property
    def learner_runtime(self):
        runtime = dict(device=self.device, backend="numpy", dtype="float64")
        if self.device == "cuda":
            import torch
            runtime.update(backend="torch", torch=torch.__version__,
                           gpu=torch.cuda.get_device_name())
        return runtime

    def copy_weights(self):
        return {key: value.copy() for key, value in self.params.items()}

    def forward(self, states, params=None):
        params = self.params if params is None else params
        hidden = np.maximum(0, states @ params["w1"] + params["b1"])
        return hidden @ params["w2"] + params["b2"]

    def act(self, state, mask, epsilon=0.0):
        allowed = np.flatnonzero(mask)
        if not len(allowed):
            raise ValueError("No valid actions")
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.choice(allowed))
        return int(allowed[np.argmax(self.forward(state)[allowed])])

    def bootstrap_discounts(self, elapsed_s):
        """Discount future value by decision or simulated elapsed time.

        Observed step rewards are unchanged; this is time-aware bootstrapping,
        not within-step discounting of individual completion events.
        """
        elapsed_s = np.asarray(elapsed_s, dtype=np.float64)
        if not np.isfinite(elapsed_s).all() or (elapsed_s < 0).any():
            raise ValueError("Transition durations must be finite and nonnegative")
        if self.discount_mode == "decision":
            return np.full_like(elapsed_s, self.gamma)
        return np.power(self.gamma, elapsed_s / self.discount_time_unit_s)

    def unpack_batch(self, batch):
        if len(batch) not in (6, 7):
            raise ValueError("Expected six transition arrays plus optional elapsed seconds")
        if self.discount_mode == "elapsed_time" and len(batch) != 7:
            raise ValueError("Elapsed-time discounting requires recorded transition durations")
        states, actions, rewards, next_states, done, masks = batch[:6]
        durations = batch[6] if len(batch) == 7 else np.zeros_like(rewards)
        if np.shape(durations) != np.shape(rewards):
            raise ValueError("Transition durations must match reward shape")
        return states, actions, rewards, next_states, done, masks, self.bootstrap_discounts(durations)

    def train_batch(self, batch):
        if self.device == "cuda":
            from .devices import TensorLearner
            if self._accelerator is None:
                self._accelerator = TensorLearner(self, self.device)
            loss = self._accelerator.train_batch(self, batch)
            self.updates += 1
            if self.updates % 200 == 0:
                self.target = self.copy_weights()
            return loss
        states, actions, rewards, next_states, done, next_masks, discounts = self.unpack_batch(batch)
        # Only nonterminal transitions bootstrap. Their masks constrain selection.
        live = ~done
        targets = rewards.copy()
        online = self.forward(next_states[live])
        next_actions = np.argmax(np.where(next_masks[live], online, -np.inf), axis=1)
        targets[live] += discounts[live] * self.forward(next_states[live], self.target)[
            np.arange(len(next_actions)), next_actions
        ]
        hidden = np.maximum(0, states @ self.params["w1"] + self.params["b1"])
        q = hidden @ self.params["w2"] + self.params["b2"]
        index = np.arange(len(actions))
        error = q[index, actions] - targets
        absolute = np.abs(error)
        loss = np.mean(np.where(absolute <= 1, 0.5 * error**2, absolute - 0.5))
        grad_q = np.zeros_like(q)
        grad_q[index, actions] = np.clip(error, -1, 1) / len(actions)
        grad_hidden = (grad_q @ self.params["w2"].T) * (hidden > 0)
        grads = {
            "w2": hidden.T @ grad_q, "b2": grad_q.sum(axis=0),
            "w1": states.T @ grad_hidden, "b1": grad_hidden.sum(axis=0),
        }
        norm = np.sqrt(sum(np.sum(grad**2) for grad in grads.values()))
        if not np.isfinite(loss) or not np.isfinite(norm):
            raise FloatingPointError("Nonfinite DQN loss or gradient")
        self.updates += 1
        for key, grad in grads.items():
            grad *= min(1, 10 / max(norm, 1e-12))
            self.m[key] = 0.9 * self.m[key] + 0.1 * grad
            self.v[key] = 0.999 * self.v[key] + 0.001 * grad**2
            mean = self.m[key] / (1 - 0.9**self.updates)
            variance = self.v[key] / (1 - 0.999**self.updates)
            self.params[key] -= self.learning_rate * mean / (np.sqrt(variance) + 1e-8)
        if self.updates % 200 == 0:
            self.target = self.copy_weights()
        return float(loss)

    def save(self, path, metadata):
        if metadata.get("features") != list(self.features):
            raise ValueError("Checkpoint features must match this model")
        saved = dict(metadata, learner_config=dict(
            learning_rate=self.learning_rate, gamma=self.gamma,
            discount_mode=self.discount_mode, discount_time_unit_s=self.discount_time_unit_s,
        ))
        np.savez(path, **self.params, metadata=json.dumps(saved, sort_keys=True))

    @classmethod
    def load(cls, path, *, device="cpu", feature_names=None):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            saved_features = tuple(metadata.get("features", ()))
            if (
                (saved_features not in VALID_FEATURE_SCHEMAS if feature_names is None
                 else saved_features != tuple(feature_names))
                or metadata["actions"] != [a.value for a in ACTIONS]
            ):
                raise ValueError("Checkpoint observation or action schema does not match")
            agent = metadata.get("learner_config", metadata.get("config", {}).get("agent", {}))
            model = cls(
                hidden=data["b1"].size,
                device=device,
                features=saved_features,
                **{k: agent[k] for k in ("learning_rate", "gamma", "discount_mode", "discount_time_unit_s") if k in agent},
            )
            for key, expected in model.params.items():
                value = data[key]
                if value.shape != expected.shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid checkpoint weights for {key}")
                model.params[key] = value.copy()
        model.target = model.copy_weights()
        return model, metadata


class ReplayBuffer:
    def __init__(self, capacity, seed, state_dim=len(FEATURES), *, include_elapsed_time=False, feature_count=None):
        if feature_count is not None:
            if state_dim != len(FEATURES) and state_dim != feature_count:
                raise ValueError("state_dim and feature_count must agree")
            state_dim = feature_count
        self.capacity = capacity
        self.cursor = self.size = 0
        self.rng = np.random.default_rng(seed)
        self.include_elapsed_time = include_elapsed_time
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros_like(self.states)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity)
        self.done = np.zeros(capacity, dtype=bool)
        self.masks = np.zeros((capacity, len(ACTIONS)), dtype=bool)
        self.elapsed_s = np.zeros(capacity, dtype=np.float64)

    def add(self, state, action, reward, next_state, done, next_mask, *, elapsed_s=None):
        if self.include_elapsed_time and elapsed_s is None:
            raise ValueError("Record elapsed_s for every time-discounted transition")
        duration = 0.0 if elapsed_s is None else elapsed_s
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("elapsed_s must be finite and nonnegative")
        index = self.cursor
        self.states[index], self.actions[index], self.rewards[index] = state, action, reward
        self.next_states[index], self.done[index], self.masks[index] = next_state, done, next_mask
        self.elapsed_s[index] = duration
        self.cursor = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size):
        ids = self.rng.choice(self.size, size=size, replace=False)
        batch = (self.states[ids], self.actions[ids], self.rewards[ids],
                 self.next_states[ids], self.done[ids], self.masks[ids])
        return batch + (self.elapsed_s[ids],) if self.include_elapsed_time else batch
