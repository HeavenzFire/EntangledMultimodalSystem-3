"""Import the required src/social-defense tree as a conventional Python package."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

_SOURCE = Path(__file__).resolve().parents[1] / "social-defense"
for _name in ("models", "verifier", "engine", "ledger", "policy"):
    _qualified = f"{__name__}.{_name}"
    if _qualified not in sys.modules:
        _spec = spec_from_file_location(_qualified, _SOURCE / f"{_name}.py")
        if _spec is None or _spec.loader is None:
            raise ImportError(f"Cannot load Agent 56 module: {_name}")
        _module = module_from_spec(_spec)
        sys.modules[_qualified] = _module
        _spec.loader.exec_module(_module)

from .models import Analysis, Evidence, MessageContext, RiskLevel
from .verifier import AuthorityVerifier, Principal
from .engine import SocialDefenseEngine
from .ledger import IncidentLedger
__all__ = ["Analysis", "AuthorityVerifier", "Evidence", "IncidentLedger", "MessageContext", "Principal", "RiskLevel", "SocialDefenseEngine"]
