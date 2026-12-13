# Agent 41 test evidence

The notification tests cover priority routing, quiet-hour boundary semantics,
IANA timezone conversion, digest interval/capacity flushes, duplicate suppression,
source burst limits, daily budget rollover, input validation, and concurrent
budget reservations. Tests use fixed UTC timestamps and no network or wall-clock
sleep, so results are deterministic.

Run: `python -m unittest discover -s tests -p "test_notifications.py" -v`
