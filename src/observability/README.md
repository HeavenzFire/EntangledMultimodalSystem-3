# Local Observability

LocalObservability is a standard-library-only local store for structured events,
metrics, and correlated spans.

## Privacy and egress contract

- Default directory: ~/.local/share/heavenzfire/observability.
- No network client, exporter, telemetry SDK, background thread, or endpoint is
  created by this package.
- Event and metric records are newline-delimited JSON (events-YYYYMMDD-NNN.jsonl).
- Files are created with owner-only permissions (0700 directory, 0600 files)
  where the host filesystem supports POSIX permissions.
- Attribute keys containing password, secret, token, authorization, API-key, or
  credential markers are redacted before persistence.
- Arbitrary Python objects are not serialized; values are converted to bounded
  JSON-safe primitives.
- Retention and disk budgets are enforced locally.
- Export is opt-in: call export_to(path) explicitly. It writes a ZIP archive to
  the requested filesystem path and does not upload it.

## Example

    from src.observability import LocalObservability

    telemetry = LocalObservability(retention_days=30)
    telemetry.event("worker.started", attributes={"worker": "builder"})
    telemetry.counter("worker.tasks", 1, attributes={"worker": "builder"})

    with telemetry.span("pipeline.execute", {"pipeline": "ingest"}):
        telemetry.gauge("queue.depth", 3)

## API

- event(name, level='INFO', attributes=None): append one structured event.
- counter(name, amount=1.0, attributes=None): durable monotonic counter.
- gauge(name, value, attributes=None): durable last-value gauge.
- observe(name, value, attributes=None): durable histogram sample.
- metrics_snapshot(): return aggregate metrics reconstructed from local files.
- span(name, attributes=None): context manager for nested trace spans.
- prune(): apply retention and total-size limits immediately.
- export_to(destination): explicit local ZIP export; destination must be outside the store.

This is local observability, not a Prometheus/Grafana/Sentry bridge. Integrations
must be separately reviewed and must not silently add network egress.
