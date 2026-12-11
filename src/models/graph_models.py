"""Optional graph model: a two-layer GCN for node classification or regression.

Availability
------------
Requires the ``graph`` extra::

    pip install -e .[graph]

which installs ``torch`` and ``torch-geometric``. Neither is required for
the core pipeline. If either is absent:

- this module still imports successfully
- :func:`available_graph_models` returns ``[]``
- :func:`build_graph_model` raises :class:`ModelUnavailableError`

Usage
-----
The returned object is a :class:`GraphModel` wrapper exposing

- ``fit(x, edge_index, y)`` — train for ``epochs`` steps
- ``predict(x, edge_index)`` — return predictions for every node

where ``x`` is a ``[n_nodes, n_features]`` tensor, ``edge_index`` is a
``[2, n_edges]`` long tensor, and ``y`` is a ``[n_nodes]`` tensor (integer
labels for ``task="classification"`` or float scores for
``task="regression"``).

The wrapper does not implement sklearn's ``fit/predict`` interface on
purpose: graph training requires node-index and edge-index tensors, and
forcing an sklearn interface would mask that requirement.
"""

from __future__ import annotations

from typing import Any

from .classification_models import ModelUnavailableError

__all__ = [
    "build_graph_model",
    "available_graph_models",
    "GraphModel",
]

try:
    import torch
    from torch import nn
    from torch_geometric.nn import GCNConv
    _HAS_TORCH: bool = True
    _HAS_PYG: bool = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False
    _HAS_PYG = False


_SUPPORTED = ("gcn",)


def available_graph_models(config: dict[str, Any] | None = None) -> list[str]:
    """Return the graph model names available on this machine.

    If ``torch`` or ``torch_geometric`` is not installed, returns ``[]``
    regardless of the config, because no graph model can run without them.
    """
    if not (_HAS_TORCH and _HAS_PYG):
        return []
    cfg = config or {}
    graph_cfg = cfg.get("optional", {}).get("graph_models", {})
    if not graph_cfg.get("enabled", False):
        return []
    return list(_SUPPORTED)


if _HAS_TORCH and _HAS_PYG:  # pragma: no cover — optional path

    class _GCN(nn.Module):
        """Two-layer graph convolutional network."""

        def __init__(
            self,
            in_channels: int,
            hidden_channels: int,
            out_channels: int,
            num_layers: int = 2,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if num_layers < 2:
                raise ValueError(f"num_layers must be >= 2, got {num_layers}.")
            self.num_layers = num_layers
            self.dropout = float(dropout)
            self.convs = nn.ModuleList()
            self.convs.append(GCNConv(in_channels, hidden_channels))
            for _ in range(num_layers - 2):
                self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.convs.append(GCNConv(hidden_channels, out_channels))

        def forward(self, x, edge_index):  # type: ignore[no-untyped-def]
            for i, conv in enumerate(self.convs):
                x = conv(x, edge_index)
                if i < self.num_layers - 1:
                    x = torch.relu(x)
                    if self.dropout > 0:
                        x = torch.nn.functional.dropout(
                            x, p=self.dropout, training=self.training
                        )
            return x


    class GraphModel:
        """Wrapper around :class:`_GCN` for training and inference."""

        def __init__(
            self,
            *,
            in_channels: int,
            hidden_channels: int,
            num_layers: int,
            num_classes: int,
            task: str,
            learning_rate: float,
            epochs: int,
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
            out_channels = num_classes if task == "classification" else 1
            self.model = _GCN(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                out_channels=out_channels,
                num_layers=num_layers,
                dropout=dropout,
            )

        def fit(self, x, edge_index, y) -> "GraphModel":  # type: ignore[no-untyped-def]
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
            if self.task == "classification":
                loss_fn = nn.CrossEntropyLoss()
                y_long = y.long()
            else:
                loss_fn = nn.MSELoss()
                y_float = y.float().view(-1, 1)

            self.model.train()
            for _ in range(self.epochs):
                optimizer.zero_grad()
                out = self.model(x, edge_index)
                loss = loss_fn(out, y_long if self.task == "classification" else y_float)
                loss.backward()
                optimizer.step()
            return self

        def predict(self, x, edge_index):  # type: ignore[no-untyped-def]
            self.model.eval()
            with torch.no_grad():
                out = self.model(x, edge_index)
            if self.task == "classification":
                return out.argmax(dim=1).cpu().numpy()
            return out.view(-1).cpu().numpy()


def build_graph_model(
    name: str,
    config: dict[str, Any],
    *,
    in_channels: int,
    num_classes: int = 2,
    task: str = "classification",
    random_state: int | None = None,
) -> Any:
    """Return a fresh :class:`GraphModel` for ``name``.

    Parameters
    ----------
    name:
        Currently only ``"gcn"`` is supported.
    config:
        Full ``model_config.yaml`` contents. Uses
        ``optional.graph_models.params`` for hyperparameters.
    in_channels:
        Number of input features per node.
    num_classes:
        Number of classes (``task="classification"``); ignored for regression.
    task:
        ``"classification"`` or ``"regression"``.
    random_state:
        Seed passed to ``torch.manual_seed``.
    """
    if not (_HAS_TORCH and _HAS_PYG):
        raise ModelUnavailableError(
            "graph_models requires the 'graph' extra. Install with "
            "`pip install -e .[graph]`. Neither torch nor torch_geometric "
            "is required for the core pipeline."
        )
    if name not in _SUPPORTED:
        raise KeyError(
            f"Unknown graph model '{name}'. Known: {list(_SUPPORTED)}."
        )
    params = dict(
        config.get("optional", {}).get("graph_models", {}).get("params") or {}
    )
    return GraphModel(
        in_channels=int(in_channels),
        hidden_channels=int(params.get("hidden_dim", 64)),
        num_layers=int(params.get("num_layers", 2)),
        num_classes=int(num_classes),
        task=task,
        learning_rate=float(params.get("learning_rate", 0.001)),
        epochs=int(params.get("epochs", 50)),
        random_state=random_state,
    )