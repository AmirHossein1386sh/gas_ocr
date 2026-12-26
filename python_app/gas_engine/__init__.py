"""Standalone gas-meter OCR engine (reference implementation for mobile).

Public entry point: ``gas_engine.MeterEngine``.
"""

from .config import EngineConfig

__all__ = ["MeterEngine", "EngineConfig"]
__version__ = "1.0.0"


def __getattr__(name):
    if name == "MeterEngine":
        from .pipeline import MeterEngine

        return MeterEngine
    raise AttributeError(name)
