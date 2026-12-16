"""HeavenzFire UnifiedField discovery helpers. Author: Zachary Dakota Hulse."""
from .llms_discovery import (
    DiscoveryError, canonical_manifest_payload, evaluate_consensus,
    parse_llms_text, sign_manifest_file, validate_manifest, verify_cache,
    verify_manifest_signature, write_offline_cache,
)

__all__ = [
    "DiscoveryError", "canonical_manifest_payload", "evaluate_consensus",
    "parse_llms_text", "sign_manifest_file", "validate_manifest",
    "verify_cache", "verify_manifest_signature", "write_offline_cache",
]
