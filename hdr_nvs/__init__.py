"""Feature-decoupled Gaussian splatting with a nonnegative HDR decoder."""

from .decoder import SpecularDecoder
from .gaussian_model import GaussianModel, OptimizationConfig

__all__ = ["GaussianModel", "OptimizationConfig", "SpecularDecoder"]
