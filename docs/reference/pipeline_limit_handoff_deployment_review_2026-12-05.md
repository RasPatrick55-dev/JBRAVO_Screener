# Pipeline-to-executor limit-price deployment review â€” December 5, 2026

**Qualified; awaiting owner approval. Nothing has been merged or deployed.**
The [frozen manifest](pipeline_limit_handoff_deployment_manifest_2026-12-05.json)
and [qualification/readback record](pipeline_limit_handoff_deployment_review_2026-12-05.json)
define the proposed scope. Approval is valid through December 6 at 23:59:59 UTC,
subject to fresh matching source, task, SDK and job-state checks.

## Problem and change

The installed and canonical legacy unified-selection publisher commits its
ranking without `execution_orders`. The executor correctly requires a pipeline
ticket and refuses `execution_pipeline_limit_price_required`; it must never use
the dashboard's `entry_price` or signal close as a replacement. The December 5
scheduled attempt finished guarded with zero submissions. Its historical runtime
release attribution remains unverified; source inspection proves the current
publisher/consumer mismatch, without attributing an unobserved runtime version.

The repair captures only the selected symbols' existing raw IEX after-hours
minute bars, using one bounded market-data GET and closing the adapter on every
path. Empty selections do not construct a broker adapter. It publishes the exact
validated inputs, v2 limit tickets and policy in the same immutable PostgreSQL
research record, using the existing INSERT/commit/independent-readback contract.
The existing reader reconstructs the ranking and prices before handing tickets
to the unchanged executor validator. Capture failure, incomplete or altered
references, lineage drift and ambiguous committed readback fail closed.

Price policy stays raw IEX after-hours close Ã— 1.005, floored to cents. There is
no new feed, entitlement, regular-close fallback, quote pricing or broker action
in this publisher path. The existing Webull-session path is unchanged.
`execution_authorized` and `order_submission_authorized` remain false in the
research record. Independent runtime preflight and durable order claims still
precede any separately authorized paper order.

## Qualification

| Check | Result |
| --- | --- |
| Local regression suite | 267 passed, zero skips |
| PythonAnywhere canonical suite | 267 passed, zero skips |
| Exact preserved-host mirror | 125 passed, zero skips |
| New overlay pin closure | 214 checks passed |
| Native preservation | 292 files' bytes and metadata unchanged, including WSGI |
| Independent API readback | 291 files and all 51 task projections unchanged |
| SDK | Python 3.10.12; alpaca-py 0.45.0; Pydantic 2.12.5; PyYAML 6.0.3 |
| Effects of qualification | Zero network connections, production DB operations, orders or production writes |

Tests exercise real publisher serialization and committed readback through an
isolated database double, then real selection replay and executor ticket
validation. They cover positive/empty batches, mismatched population, altered
prices/provenance/feed/session/signal, missing inputs, source drift, capture
failure and ambiguous post-commit readback. One attempted socket construction
was denied by the qualification audit hook; no network connection occurred.

The first two bootstrap attempts stopped before tests. A third passed all 267
canonical tests but exposed a fixture that assumed optional Webull configuration
keys existed. `cfg.pop(key, None)` repairs that fixture for the preserved host
configuration. Packet004 passed both suites. Every prior packet is consumed and
must never be replayed. The successful test root was a random owner-only `/tmp`
directory created after complete SHA verification of the uploaded archive;
existing home permissions (0775) were preserved.

## Exact proposed rollout

1. Merge the reviewed PR only after approval; bind its qualified runtime commit
   `8047b8a170e826d9f4438e25c0379e365a2ad0e6`. Hosted Git stays on
   `release/step41-delivery-20260304`, HEAD `3588af9a9f815f74dfd555b165f619df3fc0f22b`;
   preserve its index and all existing overlays.
2. Build a fresh one-use dispatcher constrained to manifest SHA-256
   `dd2d5b7e18196cdc1fdd6a85c825c6f23b0f3497622c1854c9feef35cb1f6cc3`. Prior rollout claims and helpers remain
   historical. Verify the pinned SDK and all frozen preimages/task projections;
   confirm producer, primary and executor have finished. Observe normal monitor
   shutdown before entering the unchanged exclusive generation fence/maintenance
   lease. Do not manufacture or replay a production run.
3. Replace only `/home/RasPatrick/jbravo_screener/scripts/setup_selection.py`
   with its frozen postimage, preserving ownership, group, mode and attributes
   and retaining the exact preimage for same-lease rollback. Its old/new hashes
   are in the manifest. Create the 17 byte-pinned overlay copies under
   `/home/RasPatrick/jbravo-research-tools/PIPELINE_LIMIT_20261205_001`; leave every existing overlay untouched.
4. Change only the command fields for producer1568725, paper executor1569544
   and monitor281101 to the three exact proposed commands in the manifest.
   Retain the primary1568726 command and every task's schedule/settings. Use
   the qualified foreground-console, operation/phase-bound acknowledgement
   protocol with claims before effects; never resend uncertain input.
5. Run the three installed launchers with `--verify-only`, require zero DB or
   broker operations, independently verify source/Git/overlay/task readback,
   restore the monitor's original enabled state and verify fresh paper-only
   health. Maintenance removal requires terminal verification under that lease.
6. Reload the existing web app once to refresh imported native selection code.
   Preserve WSGI bytes, active web package and frontend. Verify dashboard/API
   truthfulness and PostgreSQL provenance. Retain stale historical execution
   receipts as stale. A reload is not proof of a new pipeline or order.

Entry remains **04:00â€“04:01 America/New_York, 60 seconds**; lifecycle ownership
remains `MONITOR_POSITIONS`. The legacy ticket's 35-minute validation bound is
unchanged and does not extend the submission window or establish a new
cancellation deadline. No live trading, DB/schema edits, credentials, packages,
models, strategy/risk settings, host schedule times or trading hours change.

On definitive failure, restore the exact original native leaf and three old
commands under the same lease, verify original state, resume the monitor and
retain the new overlay copies unreferenced. Web reload after rollback is limited
to refreshing that restored source. Ambiguous transitions require inspection,
never replay or automatic maintenance removal.

## Operational limit after approval

Existing PostgreSQL records remain immutable; this proposal does not backfill
the current batch's tickets. Because source/model bindings include the changed
module, fresh inputs must come from the next natural producer and primary.
The dashboard may truthfully report a source-bound handoff unavailable until
those runs finish. Do not relax bindings to reuse the prior batch. Verify the
next naturally scheduled paper execution separately; isolated qualification
does not prove a production publication, broker acceptance, fill or protected exit.

Local evidence: `C:/Users/RasPa/PythonAnywhereReviews/2026-12-05-pipeline-limit-handoff-001`. Successful native receipt SHA-256
`a35f8b3b1e6de9b0e6b2d7a00ccc3cd8382c451d99a92d8b02a02f73eafdb614`; completed `2026-12-05T18:43:11.742729+00:00`.
