"""Restore policy gate — Zachary Dakota Hulse."""


def authorize_activation(*, validation_passed: bool, user_authorized: bool) -> None:
    """Fail closed: validation and explicit user authorization are both required."""
    if not validation_passed:
        raise PermissionError("restore staging has not passed validation")
    if not user_authorized:
        raise PermissionError("explicit user authorization is required")
