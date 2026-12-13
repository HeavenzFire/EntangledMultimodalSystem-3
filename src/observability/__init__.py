"""Local-only observability primitives for HeavenzFire.

This package intentionally has no network clients, exporters, or telemetry SDKs.
Nothing leaves the configured directory unless export_to() is explicitly called.
"""
from .store import LocalObservability, Span

__all__ = ["LocalObservability", "Span"]
