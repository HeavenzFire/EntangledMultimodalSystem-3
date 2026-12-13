"""Thread-safe token/compute budgets and deterministic weighted fair shares.

Compute units are caller-defined normalized work units (not wall-clock claims).
Call reserve before dispatch, then settle measured usage or release on failure.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from math import isfinite
from threading import RLock
from typing import Dict, Mapping, Optional


@dataclass(frozen=True)
class ResourceCost:
    tokens: int = 0
    compute: int = 0

    def __post_init__(self) -> None:
        if self.tokens < 0 or self.compute < 0:
            raise ValueError("resource costs must be non-negative")

    def fits(self, other: "ResourceCost") -> bool:
        return self.tokens >= other.tokens and self.compute >= other.compute

    def __add__(self, other: "ResourceCost") -> "ResourceCost":
        return ResourceCost(self.tokens + other.tokens, self.compute + other.compute)

    def __sub__(self, other: "ResourceCost") -> "ResourceCost":
        if not self.fits(other):
            raise ValueError("resource subtraction would become negative")
        return ResourceCost(self.tokens - other.tokens, self.compute - other.compute)


@dataclass(frozen=True)
class AgentBudget:
    limit: ResourceCost
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isfinite(self.weight) or self.weight <= 0:
            raise ValueError("weight must be finite and positive")


class DegradationLevel(IntEnum):
    FULL = 0
    REDUCED = 1
    MINIMAL = 2
    ABSTAIN = 3


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    reason: str
    degradation: DegradationLevel
    remaining: ResourceCost
    reservation_id: Optional[int] = None


@dataclass(frozen=True)
class BudgetSnapshot:
    agent: str
    limit: ResourceCost
    consumed: ResourceCost
    reserved: ResourceCost
    remaining: ResourceCost
    denied_requests: int


@dataclass
class _Account:
    config: AgentBudget
    consumed: ResourceCost = ResourceCost()
    reserved: ResourceCost = ResourceCost()
    denied: int = 0


@dataclass(frozen=True)
class _Reservation:
    agent: str
    amount: ResourceCost


class BudgetLedger:
    """Atomic per-agent ledger; each reservation is finalized exactly once."""

    def __init__(self, budgets: Mapping[str, AgentBudget]) -> None:
        if not budgets:
            raise ValueError("at least one agent budget is required")
        self._accounts: Dict[str, _Account] = {k: _Account(v) for k, v in budgets.items()}
        self._reservations: Dict[int, _Reservation] = {}
        self._next_id = 1
        self._lock = RLock()

    @property
    def agent_weights(self) -> Dict[str, float]:
        """Return configured weights for FairShareAllocator scheduling epochs."""
        with self._lock:
            return {name: account.config.weight for name, account in self._accounts.items()}

    @staticmethod
    def _remaining(account: _Account) -> ResourceCost:
        return account.config.limit - (account.consumed + account.reserved)

    @staticmethod
    def _degradation(remaining: ResourceCost, limit: ResourceCost) -> DegradationLevel:
        ratios = []
        if limit.tokens:
            ratios.append(remaining.tokens / limit.tokens)
        if limit.compute:
            ratios.append(remaining.compute / limit.compute)
        headroom = min(ratios, default=0.0)
        if headroom > 0.50:
            return DegradationLevel.FULL
        if headroom > 0.20:
            return DegradationLevel.REDUCED
        if headroom > 0:
            return DegradationLevel.MINIMAL
        return DegradationLevel.ABSTAIN

    def reserve(self, agent: str, maximum: ResourceCost) -> BudgetDecision:
        with self._lock:
            account = self._accounts.get(agent)
            if account is None:
                return BudgetDecision(False, "unknown_agent", DegradationLevel.ABSTAIN, ResourceCost())
            remaining = self._remaining(account)
            if not remaining.fits(maximum):
                account.denied += 1
                return BudgetDecision(False, "budget_exhausted",
                                      self._degradation(remaining, account.config.limit), remaining)
            reservation_id = self._next_id
            self._next_id += 1
            account.reserved = account.reserved + maximum
            self._reservations[reservation_id] = _Reservation(agent, maximum)
            after = self._remaining(account)
            return BudgetDecision(True, "reserved",
                                  self._degradation(after, account.config.limit), after, reservation_id)

    def settle(self, reservation_id: int, actual: ResourceCost) -> BudgetSnapshot:
        with self._lock:
            reservation = self._reservations.get(reservation_id)
            if reservation is None:
                raise KeyError("unknown or already finalized reservation")
            if not reservation.amount.fits(actual):
                raise ValueError("actual usage exceeds reserved maximum")
            account = self._accounts[reservation.agent]
            account.reserved = account.reserved - reservation.amount
            account.consumed = account.consumed + actual
            del self._reservations[reservation_id]
            return self.snapshot(reservation.agent)

    def release(self, reservation_id: int) -> BudgetSnapshot:
        with self._lock:
            reservation = self._reservations.get(reservation_id)
            if reservation is None:
                raise KeyError("unknown or already finalized reservation")
            account = self._accounts[reservation.agent]
            account.reserved = account.reserved - reservation.amount
            del self._reservations[reservation_id]
            return self.snapshot(reservation.agent)

    def snapshot(self, agent: str) -> BudgetSnapshot:
        with self._lock:
            account = self._accounts[agent]
            return BudgetSnapshot(agent, account.config.limit, account.consumed,
                                  account.reserved, self._remaining(account), account.denied)

    def snapshots(self) -> Dict[str, BudgetSnapshot]:
        with self._lock:
            return {agent: self.snapshot(agent) for agent in self._accounts}


class FairShareAllocator:
    """Deterministic weighted max-min allocation for a single scheduling epoch."""

    @staticmethod
    def allocate(capacity: int, demands: Mapping[str, int],
                 weights: Optional[Mapping[str, float]] = None) -> Dict[str, int]:
        if capacity < 0 or any(value < 0 for value in demands.values()):
            raise ValueError("capacity and demands must be non-negative")
        weights = weights or {}
        if any(not isfinite(weights.get(key, 1.0)) or weights.get(key, 1.0) <= 0
               for key in demands):
            raise ValueError("weights must be finite and positive")
        result = {key: 0 for key in demands}
        active = {key for key, value in demands.items() if value > 0}
        remaining = capacity
        while active and remaining:
            total_weight = sum(weights.get(key, 1.0) for key in active)
            saturated = [key for key in active
                         if demands[key] - result[key] <= remaining * weights.get(key, 1.0) / total_weight]
            if saturated:
                for key in sorted(saturated):
                    amount = demands[key] - result[key]
                    result[key] += amount
                    remaining -= amount
                    active.remove(key)
                continue
            exact = {key: remaining * weights.get(key, 1.0) / total_weight for key in active}
            floors = {key: int(value) for key, value in exact.items()}
            for key, value in floors.items():
                result[key] += value
            left = remaining - sum(floors.values())
            order = sorted(active, key=lambda key: (-(exact[key] - floors[key]), str(key)))
            for key in order[:left]:
                result[key] += 1
            remaining = 0
        return result

    @classmethod
    def allocate_resources(cls, capacity: ResourceCost, demands: Mapping[str, ResourceCost],
                           weights: Optional[Mapping[str, float]] = None) -> Dict[str, ResourceCost]:
        tokens = cls.allocate(capacity.tokens, {k: v.tokens for k, v in demands.items()}, weights)
        compute = cls.allocate(capacity.compute, {k: v.compute for k, v in demands.items()}, weights)
        return {k: ResourceCost(tokens[k], compute[k]) for k in demands}
