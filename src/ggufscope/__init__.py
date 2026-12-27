"""Look inside GGUF model files, on disk or on the web, without loading the model."""

from .reader import GGUF, GGUFError, Tensor, read

__version__ = "0.1.0"
__all__ = ["GGUF", "GGUFError", "Tensor", "read"]
