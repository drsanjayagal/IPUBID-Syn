"""Optional temporal model: a small LSTM for sequence classification or regression.

Availability
------------
Requires the ``temporal`` extra::

    pip install -e .[temporal]

which installs ``torch``. If absent, this module still imports; the builder
raises :class:`ModelUnavailableError`; ``available_temporal_models`` returns
``[]``.

Interface
---------
The returned :class:`TemporalModel` exposes ``fit(X, y)`` and
``predict(X)`` where ``X`` is a ``[n_samples, seq_len, n_features]`` float
tensor and ``y`` is a 1-D tensor of labels (classification) or scores
(regression). No sklearn interface, for the same reason as file 072.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .classification_models import ModelUnavailableError

__all__ = [
    "build_temporal_model",
    "available_temporal_models",
    "build_sequence_dataset",
    "TemporalModel",
]

try:
    import torch
    from torch import nn
    _HAS_TORCH: bool = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


_SUPPORTED = ("lstm",)


def available_temporal_models(config: dict[str, Any] | None = None) -> list[str]:
    if not _HAS_TORCH:
        return []
    cfg = config or {}
    temporal_cfg = cfg.get("optional", {}).get("temporal_models", {})
    if not temporal_cfg.get("enabled", False):
        return []
    return list(_SUPPORTED)


def build_sequence_dataset(
    df: pd.DataFrame,
    *,
    id_col: str,
    time_col: str,
    feature_cols: tuple[str, ...] | list[str],
    sequence_length: int,
    target_col: str | None = None,
    pad_value: float = 0.0,
) -> dict[str, np.ndarray]:
    """Turn a per-entity time series into padded 3-D sequences.

    For each unique ``id_col`` value, sorts by ``time_col`` and slides a
    window of length ``sequence_length`` across the entity's rows. Each
    window becomes one sample. Windows shorter than ``sequence_length`` at
    the start of each entity's history are right-padded with ``pad_value``.

    Returns a dict with:

    - ``X``: shape ``(n_samples, sequence_length, n_features)``, float32
    - ``y``: shape ``(n_samples,)`` if ``target_col`` was supplied, else
      absent
    - ``ids``: shape ``(n_samples,)`` of the id at the *last* timestep of
      each window
    """
    feats = list(feature_cols)
    if not feats:
        raise ValueError("feature_cols must be non-empty.")
    if sequence_length < 1:
        raise ValueError(f"sequence_length must be >= 1, got {sequence_length}.")

    samples: list[np.ndarray] = []
    ids: list[Any] = []
    targets: list[Any] = []

    for entity_id, group in df.groupby(id_col, sort=True):
        ordered = group.sort_values(time_col)
        values = ordered[feats].astype(float).to_numpy()
        n = len(ordered)
        if n == 0:
            continue
        for end in range(n):
            start = max(0, end - sequence_length + 1)
            window = values[start : end + 1]
            if len(window) < sequence_length:
                pad = np.full(
                    (sequence_length - len(window), len(feats)), pad_value, dtype=float
                )
                window = np.vstack([pad, window])
            samples.append(window.astype(np.float32))
            ids.append(entity_id)
            if target_col is not None:
                targets.append(ordered.iloc[end][target_col])

    if not samples:
        raise ValueError("No sequences were produced; check the input DataFrame.")

    X = np.stack(samples, axis=0)
    out: dict[str, np.ndarray] = {
        "X": X,
        "ids": np.array(ids, dtype=object),
    }
    if target_col is not None:
        out["y"] = np.array(targets)
    return out


if _HAS_TORCH:  # pragma: no cover — optional path

    class _LSTMNet(nn.Module):
        def __init__(
            self,
            input_size: int,
            hidden_size: int,
            num_layers: int,
            out_size: int,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Linear(hidden_size, out_size)

        def forward(self, x):  # type: ignore[no-untyped-def]
            out, _ = self.lstm(x)
            last = out[:, -1, :]
            return self.head(last)


    class TemporalModel:
        """Wrapper around :class:`_LSTMNet` for training and inference."""

        def __init__(
            self,
            *,
            input_size: int,
            hidden_size: int,
            num_layers: int,
            num_classes: int,
            task: str,
            learning_rate: float,
            epochs: int,
            batch_size: int,
            random_state: int | None,
            dropout: float = 0.0,
        ) -> None:
            if task not in {"classification", "regression"}:
                raise ValueError(
                    f"task must be 'classification' or 'regression', got {task!r}."
                )
            if random_state is not None:
                torch.manual_seed(int(random_state))
            self.task = task
            self.learning_rate = float(learning_rate)
            self.epochs = int(epochs)
            self.batch_size = int(batch_size)
            out_size = num_classes if task == "classification" else 1
            self.model = _LSTMNet(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                out_size=out_size,
                dropout=dropout,
            )

        def fit(self, X, y) -> "TemporalModel":  # type: ignore[no-untyped-def]
            X_t = torch.as_tensor(X, dtype=torch.float32)
            if self.task == "classification":
                y_t = torch.as_tensor(y, dtype=torch.long)
                loss_fn = nn.CrossEntropyLoss()
            else:
                y_t = torch.as_tensor(y, dtype=torch.float32).view(-1, 1)
                loss_fn = nn.MSELoss()
            opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
            n = X_t.shape[0]
            self.model.train()
            for _ in range(self.epochs):
                perm = torch.randperm(n)
                for i in range(0, n, self.batch_size):
                    idx = perm[i : i + self.batch_size]
                    opt.zero_grad()
                    out = self.model(X_t[idx])
                    loss = loss_fn(out, y_t[idx])
                    loss.backward()
                    opt.step()
            return self

        def predict(self, X):  # type: ignore[no-untyped-def]
            self.model.eval()
            X_t = torch.as_tensor(X, dtype=torch.float32)
            with torch.no_grad():
                out = self.model(X_t)
            if self.task == "classification":
                return out.argmax(dim=1).cpu().numpy()
            return out.view(-1).cpu().numpy()


def build_temporal_model(
    name: str,
    config: dict[str, Any],
    *,
    input_size: int,
    num_classes: int = 2,
    task: str = "classification",
    random_state: int | None = None,
) -> Any:
    if not _HAS_TORCH:
        raise ModelUnavailableError(
            "temporal_models requires the 'temporal' extra. Install with "
            "`pip install -e .[temporal]`. torch is not required for the "
            "core pipeline."
        )
    if name not in _SUPPORTED:
        raise KeyError(
            f"Unknown temporal model '{name}'. Known: {list(_SUPPORTED)}."
        )
    params = dict(
        config.get("optional", {}).get("temporal_models", {}).get("params") or {}
    )
    return TemporalModel(
        input_size=int(input_size),
        hidden_size=int(params.get("hidden_size", 64)),
        num_layers=int(params.get("num_layers", 2)),
        num_classes=int(num_classes),
        task=task,
        learning_rate=float(params.get("learning_rate", 0.001)),
        epochs=int(params.get("epochs", 50)),
        batch_size=int(params.get("batch_size", 64)),
        random_state=random_state,
    )