"""Restricted command shell; intentionally does not execute arbitrary OS commands."""
from __future__ import annotations

import shlex
from typing import Optional

from .core import Decision, WorkspaceRuntime
from .ledger import EventLedger


class WorkspaceShell:
    COMMANDS = ("help", "status", "models", "ledger verify", "exit")

    def __init__(self, runtime: Optional[WorkspaceRuntime] = None, ledger: Optional[EventLedger] = None) -> None:
        self.runtime = runtime or WorkspaceRuntime()
        self.ledger = ledger

    def execute(self, line: str) -> str:
        try:
            parts = shlex.split(line)
        except ValueError:
            return "ERROR: malformed command"
        if not parts:
            return ""
        command = " ".join(parts)
        if command in {"exit", "quit"}:
            return "EXIT"
        if command in {"help", "workspace.help"}:
            return "Commands: " + ", ".join(self.COMMANDS)
        if command in {"status", "workspace.status"}:
            if self.runtime.policy.evaluate("workspace.status", mode=self.runtime.config.mode) is not Decision.ALLOW:
                return "DENIED"
            status = self.runtime.status()
            return " | ".join(key + "=" + str(value) for key, value in status.items())
        if command in {"models", "models.list"}:
            if self.runtime.policy.evaluate("models.list", mode=self.runtime.config.mode) is not Decision.ALLOW:
                return "DENIED"
            seats = self.runtime.available_models()
            return "\n".join(seat.seat_id + " [" + seat.locality + "] " + seat.provider + "/" + seat.model for seat in seats) or "No eligible model seats."
        if command == "ledger verify":
            if self.ledger is None:
                return "LEDGER_NOT_CONFIGURED"
            if self.runtime.policy.evaluate("ledger.verify", mode=self.runtime.config.mode) is not Decision.ALLOW:
                return "DENIED"
            return "LEDGER_OK" if self.ledger.verify_file() else "LEDGER_INVALID"
        return "ABSTAIN: command is not in the restricted workspace command set"
