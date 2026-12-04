# December 6 Alpaca price-reference compatibility

Reviewed: December 4, 2026. Source baseline: GitHub main
`c31ee2f7dc0f8861e75f29cd4bbeac7fa9df13d9`. This is a local compatibility
change, not evidence of a hosted deployment or a successful December 6 launch.

## Official rollout and data scope

Alpaca's [December 6 Trading API FAQ](https://docs.alpaca.markets/us/docs/nms-exchanges-235-overnight-dec-6-2026-faq)
announces NMS overnight coverage from 21:00 to 04:00 ET. The 20:00–21:00
exchange maintenance interval does not close the overnight ATS venues.
SIP and overnight ATS coverage remain separate at launch. Existing order
fields and time-in-force instructions are expected to remain compatible.
These are announced rollout terms checked December 4, not current paper-account
entitlement or post-launch availability verification.

The [Trading API 24/5 guide](https://docs.alpaca.markets/us/docs/245-trading-for-trading-api)
distinguishes paid `boats` data from the free `overnight` latest-data feed.
Free latest overnight quotes are indicative and latest trades are delayed
15 minutes. Historical overnight bars use `boats`, including delayed access;
`overnight` is not a substitute historical-bars feed. Account enablement language
differs between the guide and the FAQ; this patch infers no account authorization
from either page and changes no account settings or subscriptions.

## Compatibility changes

- Latest execution quotes/trades must use explicit IEX or SIP, retain provider
  timestamps, and be no more than 60 seconds old (one second of future clock
  tolerance). Their New York date and daytime block must match receipt time:
  04:00–09:30, 09:30–16:00, or 16:00–20:00 ET. A 03:59:59 overnight print
  cannot become a 04:00 premarket reference. These are data checks; existing
  calendar, initial-entry, order and monitoring authorization gates still apply.
- Legacy latest-minute-bar enrichment uses the same daytime scope with a
  120-second age ceiling because bars are timestamped at the minute's start.
  The [latest-bars endpoint](https://docs.alpaca.markets/us/reference/stocklatestbars-1)
  no longer receives a misleading `timeframe=1Day`.
  This enrichment does not replace PostgreSQL candidate or frozen-ticket truth.
- Legacy anchor requests reject `boats`, `overnight`, and `delayed_sip` rather
  than treating overnight/delayed data as a daytime execution entitlement.
  Missing, non-finite, crossed or invalid live prices do not become live
  references. Existing legacy previous-close fallback behavior is retained.
- A legacy premarket broker-clock override can no longer bypass the configured
  premarket time bounds. A broker reporting an overnight venue open does not
  authorize JBravo to enter outside its existing window. Automatic window
  selection and the existing explicit diagnostic `any` mode are unchanged.
- The legacy monitor validates latest-trade timestamp, requested symbol and
  finite positive price, using the same daytime scope. Native IEX monitor quotes
  also reject a recent print from a different daytime block or overnight.
- HTTP SIP-to-IEX fallback is allowed only for a first-request HTTP 403 on an
  explicit, offset-aware, same-day `1Min` interval wholly within 04:00–20:00 ET
  (exclusive end at 20:00). HTTP 401, daily/multi-day/overnight requests and
  failures after pagination/chunking stop with the existing authentication error.
  This intentionally makes denied SIP daily requests fail rather than silently
  lose overnight coverage. Returned statistics identify requested/actual feeds
  and whether fallback occurred. SIP cursors are never sent to IEX.
- Historical `feed=overnight` is rejected before HTTP with a specific error;
  it is not automatically rewritten to `boats`. Explicit historical `boats`
  requests retain their existing provider entitlement checks and behavior.

## Preserved strategy and operating contracts

Unified selection already uses raw IEX minute bars from the signal session's
16:00–20:00 ET window, with its typed final-15-minute regular-session fallback.
It does not use SIP/ATS overnight prints as substitutes. The selected reference,
timestamp and provenance remain part of the PostgreSQL publication and frozen
limit ticket. Friday's valid reference remains Friday's across the Sunday
rollout. Supplemental Webull requests and validation already exclude overnight
quotes and reject bars outside their requested regular/after-hours intervals.

Paper-only guards, PostgreSQL authority, entry times, calendar handling, order
instructions, ticket policies, schedules and runtime overlays are unchanged.
Preparation made isolated qualification uploads only. No production file,
database, task, credential, package, order or service change has been applied.
Hosted Git HEAD and existing overlays remain preserved. The reviewed rollout includes the new pure
`scripts/stock_price_scope.py` dependency and regenerate applicable source pins;
do not modify an installed pinned release in place.

## Verification and limits

Offline regression coverage includes fresh overnight SIP data at 04:00 ET,
delayed/indicative feeds, missing/future timestamps, DST, session transitions,
latest-minute bars, malformed prices, historical feed scope, fallback pagination,
prior-Friday references and existing PostgreSQL publication/ticket replay tests.
No production PostgreSQL or broker connection is required for these tests.

The [hosted qualification receipt](alpaca_dec6_hosted_qualification_2026-12-04.json)
records a December 4 pass on Python 3.10.12, alpaca-py 0.45.0, Pydantic 2.12.5
and PyYAML 6.0.3. The two suites passed 343 reviewed-main regression cases and
110 exact-host-candidate/overlay cases. There were no skips or failures, no
external broker/database operations or production writes, and all 112 captured
source/Git entries remained identical. One external-effect attempt was denied.
Packages were not changed. The local interpreter remains Python 3.13.18 with
alpaca-py 0.43.2; it is not the evidence for the pinned SDK result.

The first hosted packet passed the 110 candidate checks but failed one CLI-help
snapshot comparison: Python 3.10 appends a Boolean flag default that Python 3.13
omits. The test now pins the actual default explicitly and normalizes that one
formatting difference. A fresh second packet passed; the first claim, failure
and before/after records remain retained and cannot be replayed.

The [deployment review](alpaca_dec6_deployment_review_2026-12-04.md) binds the
application postimages, copied launcher overlays and proposed command changes.
Installed-launcher verification and natural scheduled pipeline acceptance remain
deployment-time checks. Qualification did not activate those workers.

Four existing `tests/test_executor_sizing.py` cases also fail on the unchanged
baseline: their synthetic rows lack the signal-bound reference required by the
existing `unbound_signal_reference` guard. That guard is preserved. Release
builder tests need a clean subprocess Git configuration environment; removing
an inherited incomplete `GIT_CONFIG_COUNT` override for that test process lets
them pass. Windows skips the unprivileged symlink case.
