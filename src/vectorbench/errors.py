from __future__ import annotations


class VectorBenchError(Exception):
    """Base error for all user-facing VectorBench failures."""


class DatasetError(VectorBenchError):
    pass


class AdapterError(VectorBenchError):
    pass
