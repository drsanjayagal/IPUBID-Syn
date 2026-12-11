"""IPUBID-Syn: machine learning and blockchain decision support research package.

This package root deliberately exports only metadata. Subpackages
(``utils``, ``data_generation``, ``blockchain``, ``marketing``, ``tokenomics``,
``defi``, ``feature_engineering``, ``models``, ``explainability``,
``decision_support``, ``evaluation``, ``statistical_analysis``, ``visualization``)
are imported explicitly by consumers to keep dependency order auditable.
"""

from __future__ import annotations

__version__: str = "0.1.0"
__version_info__: tuple[int, int, int] = (0, 1, 0)
__author__: str = "Sanjay Agal"
__repository__: str = "https://github.com/drsanjayagal/IPUBID-Syn"

__all__ = [
    "__version__",
    "__version_info__",
    "__author__",
    "__repository__",
]