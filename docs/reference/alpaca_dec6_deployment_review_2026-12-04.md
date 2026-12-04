# December 6 compatibility deployment review

Prepared December 4, 2026. Status: **AWAITING OWNER APPROVAL; NOT DEPLOYED**.

The proposal applies the [price-reference compatibility fixes](alpaca_dec6_price_compatibility.md)
to the captured PythonAnywhere preimages. It preserves hosted branch
`release/step41-delivery-20260304` at
`3588af9a9f815f74dfd555b165f619df3fc0f22b`, the Git index, existing overlays,
paper-only trading, PostgreSQL authority and existing trading windows.

The exact [deployment manifest](alpaca_dec6_deployment_manifest_2026-12-04.json)
is 31,253 bytes with SHA-256
`6c06b95bf72e92969b77144b949a6034461bd03f451798fc9de8e0decae8c400`.
It records all application preimages/postimages, 105 preserved files, 17 new
overlay files and the complete original/proposed commands and settings.
Deployment must take the frozen postimage bytes from the review packet. Confirm
the landed source content as well as raw artifact hashes; Git checkout filters
can change line endings. Hosted Git is not advanced by this rollout.

## Qualified scope

The [independently downloaded hosted receipt](alpaca_dec6_hosted_qualification_2026-12-04.json)
is 1,397 bytes, SHA-256
`91e291dd1222cf1551ca7e4f9da636d29a74311d69bffc77607d900aaeb27322`.
It completed December 4 at 16:34:39 UTC / 10:34:39 America/Chicago.

| Check | Result |
| --- | --- |
| Interpreter | Hosted Linux Python 3.10.12 |
| Installed dependencies | alpaca-py 0.45.0; Pydantic 2.12.5; PyYAML 6.0.3 |
| Reviewed-main regression | 343 passed, zero failed/skipped |
| Exact hosted candidate and copied overlays | 110 passed, zero failed/skipped |
| Native preservation | 112 source/Git entries identical before and after |
| External effects | Zero successful network, database or broker operations; zero production writes; one denied external-effect attempt |
| Task preservation | All 51 task projections unchanged after qualification |
| Rollback simulation | All 24 file/command-prefix cases passed locally |

The broad suite used the reviewed main source/configuration in a scratch mirror.
The separate 110-case suite restored exact hosted source/configuration and
checked the five proposed application files and copied overlay pin tables,
including the native broker method guards. This distinction preserves the
host's existing configuration rather than silently enabling newer Webull
configuration from main. The rollback simulation is an in-memory byte/command
check; it does not establish provider quiescence or filesystem metadata behavior.

The first isolated qualification claim is consumed after a CLI-help formatting
failure; the corrected second packet completed successfully. Both packets and
their immutable evidence remain retained. Neither packet is reusable.

## Exact application and command changes

Four existing application files are replaced at their existing paths:

- `scripts/execute_trades.py`
- `scripts/monitor_positions.py`
- `scripts/strategy_execution_broker.py`
- `scripts/utils/http_alpaca.py`

One application file is added: `scripts/stock_price_scope.py`.
Existing application ownership, group, permissions and extended attributes must
be captured and preserved by the transaction. Current observed owner is
20603745; modes are 0644 for executor/broker and 0664 for monitor/HTTP helper.
The new helper uses owner-controlled, non-group-writable source permissions.

Seventeen copied overlays are created beneath the currently absent directory
`/home/RasPatrick/jbravo-research-tools/ALPACA_DEC6_20261204_001/`:
one producer file, nine executor files and seven monitor files. They refresh
source/dependency/method pins while retaining the existing overlay behavior.
The producer's fixed release path points to its new copy. All original overlay
paths and bytes remain intact. A failed native method-pin check still refuses
the copied monitor; it is not converted into a permissive fallback.

Only these existing task commands change:

| Task | Existing schedule, retained | New role path |
| --- | --- | --- |
| Producer 1568725 | Daily 01:20 UTC | `ALPACA_DEC6_20261204_001/producer/market_daily_boot.py` |
| Paper executor 1569544 | Daily 07:55 UTC; existing 04:00 New York entry gate | `ALPACA_DEC6_20261204_001/executor/executor_boot_20261121.py --scheduled` |
| Monitor 281101 | Existing always-on task | `ALPACA_DEC6_20261204_001/monitor/strategy_monitor_boot_20261120.py --run` |

The manifest contains the complete command strings and their source checks.
Task times, descriptions, flags, limits and final enabled settings stay
unchanged. Primary 1568726, Hourly 1570763 and every other task remain unchanged.
The monitor alone may be temporarily disabled and then restored to its original
enabled state for the guarded source transition; it is not replaced by a new task.

## Approval-bound rollout

Approval authorizes this exact source/command manifest and the following bounded
maintenance sequence. A fresh one-use dispatcher must be bound to these bytes
before execution; no production dispatcher or owner-approval record has yet
been activated by preparation.

1. Verify the canonical reviewed source, this manifest, qualification receipt,
   all current source/Git bindings, original task projections and absence of
   the new helper/release namespace. Abort on drift. Preserve the existing
   generation fence source and lock inode; do not renew any old dispatch claim.
2. Temporarily stop monitor 281101, confirm it has stopped, and obtain the
   existing fence's nonblocking exclusive installer lease. Other active worker
   leases block application. If unavailable, restore the original monitor
   setting and stop without application-file changes. No worker is killed to
   force this gate.
3. Under the same exclusive lease, create the existing protocol's exclusive
   maintenance marker. Capture descriptor-bound metadata and private rollback
   copies of the four originals. Refuse symlinks, ownership changes, collisions
   or unsupported metadata. Stage the 17 new immutable overlays and five exact
   application postimages; replace existing application files atomically.
4. Update only the three command fields above, with complete API readback after
   each update. Run each new launcher's existing `--verify-only` path under the
   pinned interpreter. These checks may validate the host-only paper identity
   format, but must make zero broker/database operations and run no worker.
5. Verify all postimage hashes, preserved files/Git state, task settings and
   rollback inputs. Restore monitor enablement to its original value, then
   remove the maintenance marker only through a successful terminal verifier
   and release the same lease. Observe the existing monitor's fresh startup.
6. Check bounded dashboard GETs for `/`, `/api/execute/summary`,
   `/api/pipeline/task` and `/api/screener/candidates`. Check source provenance
   and current persisted receipts; an HTTP 200 alone does not prove pipeline
   readiness. A stale or blocked entry must keep its reason. Verify the next
   naturally scheduled producer/primary/paper execution receipts when due.

Source checks and the maintained lease prevent a queued old launcher from
consuming a partial source generation. Old producer/executor/monitor launchers
retain their old pins and must refuse changed dependencies after the cutover.
The unchanged primary remains subject to the existing generation fence.

If a source, command or no-run launcher check fails before successful activation,
restore the exact applied command prefix and application preimages under the
same lease, remove only the newly created helper with verified identity, and
verify original settings and all preserved bytes. Keep the maintenance block
and report the exact partial state if rollback cannot be verified. Retain new
unreferenced release files and every claim/receipt for investigation.

The rollout changes no credentials, installed packages, database schema/data,
model, strategy, risk setting, trading hour, order instruction, WSGI file or
frontend asset. It submits no manual order or pipeline run. Resuming the existing
monitor and schedules retains their existing paper-workflow authority.

## Review artifacts

The local review root is
`C:/Users/RasPa/PythonAnywhereReviews/2026-12-04-alpaca-dec6-compat-001/`.
`candidate004/postimages/` contains all 22 exact file postimages;
`candidate004/DEPLOYMENT_MANIFEST.json` is the manifest above.
`capture/` retains 109 source/overlay/configuration preimages.
`attempt002/evidence/` retains the successful hosted result and independent
before/after downloads. `evidence/rollback-simulation.json` records the 24 local
rollback cases, and `evidence/tasks-after-qualification.json` records task
preservation. The first attempt and earlier local rehearsal artifacts remain
separate and immutable.
