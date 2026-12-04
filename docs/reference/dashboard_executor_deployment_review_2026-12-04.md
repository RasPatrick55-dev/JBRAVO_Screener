# Dashboard executor schedule and attempt display: deployment review

Prepared December 4, 2026. **Qualified; awaiting owner approval; not deployed.**
Paper-only operation and PostgreSQL authority remain mandatory.

## Problem and resulting behavior

PR #824's reviewed rollover placed its scheduled launcher in
`ALPACA_DEC6_20261204_001/executor/`. The dashboard recognizes a launcher directly
inside a release directory, so its shared parser currently rejects this layout.
Both source-derived schedule reporting and task-log selection consequently fail.
The correction permits exactly one optional `executor/` directory, retaining the
hash-checked command grammar, enabled-task requirement, source bindings and AST
entry-contract verification. Arbitrary nesting, traversal, manual commands and
tampered source remain rejected. No execution logic or trading window changes.

The isolated candidate reports the installed **04:00–04:01 America/New_York,
60-second** entry contract with `MONITOR_POSITIONS` lifecycle ownership. It keeps
the cancellation deadline unknown rather than inferring a close or reusing the
legacy 35-minute field. The actual December 4 07:55:06–07:55:14 UTC attempt is
`GUARDED_NO_ENTRY`, rc 1, `execution_pipeline_limit_price_required`, zero submitted,
with `unverified_historical_attempt` release attribution. The immutable November 23
execution receipt remains **STALE**. Displaying the newer attempt cannot establish
a new execution, current release provenance or permission to enter.

## Exact proposal

Canonical code/test commit: `94f8c33db16e39b005332659442836f598864bbd`, based on
PR #824 merge `ee3a979b520d21a869ab597f6eef8bfde70e4927`. Subsequent review-document
commits must leave those three code/test files unchanged.

The [frozen review artifact](dashboard_executor_deployment_review_2026-12-04.json)
includes every runtime pin, all 208 preserved source/Git/old-web pins, all 51 task
projections, the complete fixed switch helper, plan and qualification evidence.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `manifest.json` | 15710 | `a26f8d41303477dcd86c3f042359a4bcbf7a8f3db86517c284f44c0802db050f` |
| `plan.json` | 59842 | `e00c71019e656404fea3c735be0741e4ea6cc5649498112e9267b021bf4d238a` |
| `web_host_switch.py` | 8659 | `53ef2f4ed9dddc7ecf98899c1c1c16ce27d264a9247971be1cdcb3c328b5b7de` |
| `wsgi.after.py` | 3839 | `f06f4e34d88fd4635dd4ac108e4cbc0a7bf9670d8ea226f51ebb067c14869ebd` |

After explicit approval of this plan and the PR's exact head:

1. Verify the reviewed merge retains the qualified code, fresh console/quota/web
   readiness, current WSGI and all 208 protected preimages, all 51 task projections,
   and absence of the proposed final release. Stop for any drift or collision.
2. Through the shared PythonAnywhere MCP, stage a new immutable private directory
   `/home/RasPatrick/jbravo-research-tools/DASHBOARD_WEB_20261204_024`. Verify all
   **78 runtime files** by full bytes/hash: one patched operational-status module
   and **77 byte-identical copies** of release023. Preserve release023 and every
   trading overlay. Bind new uploads, helper and plan with durable one-use claims;
   require an exact plan-bound owner approval record before applying.
3. Run the frozen fixed helper once. It rechecks the plan, package and protected
   files, backs up the exact WSGI preimage and atomically changes only the WSGI
   release pointer from `DASHBOARD_WEB_20261123_023` to the new release024. Preserve
   WSGI owner/group/mode and available extended attributes. Its apply claim is
   exclusive and permanent; uncertainty is not permission to replay.
4. Perform **one normal existing-web-app reload**. Observe HTTP responses and the
   rendered dashboard; verify source-derived schedule and separately reported
   historical attempt, preserved stale execution receipt, current primary,
   PostgreSQL candidate source and expired preparation hold. Recheck all protected
   files against the proper WSGI postimage and all 51 task projections.
5. Only on a definitive web regression after the switch, allow **one exact WSGI
   rollback to the saved preimage and one rollback reload**, using the helper's
   exclusive rollback claim and verified prior apply receipt. Observe and verify
   terminal state. Keep all failed packets and receipts; do not overwrite a
   collision or invent success from an accepted command.

Hosted branch `release/step41-delivery-20260304` and HEAD
`3588af9a9f815f74dfd555b165f619df3fc0f22b`, Git index, native application and
all old overlays remain unchanged. No checkout/pull/reset, task edit, schedule
change, monitor stop/restart, pipeline/executor launch, package installation,
credential/config/model/risk change, database operation, or order action belongs
to this proposal. PostgreSQL remains authoritative; no CSV fallback is added.
Plan expires **December 5, 2026 at 23:59:59 UTC**. An expired or drifted plan must
be refreshed and reviewed before dispatch.

## Qualification and current production

Local tests: **115 passed, 28 subtests passed**, zero skips; one existing websockets
deprecation warning. Hosted isolated packet005: **115 passed, zero skips**, Python
3.10.12, alpaca-py **0.45.0**, Pydantic 2.12.5, PyYAML 6.0.3, pytest 8.4.2,
pandas 2.3.0. Exact candidate schedule and the unchanged selector/execute route
were exercised with the real enabled task, five verified source-chain files,
current primary and immutable execution receipts, and only the final 64 KiB of
the fixed executor logfile. No raw logs were exported.

All **209 protected files**, including WSGI, retained bytes and inode/owner/group/
mode/size/mtime/ctime across qualification. All **51 task projections** matched
before and after. Scratch-only atomic WSGI switch/rollback, owner/group/mode
preservation, drift rejection and symlink rejection passed. User-xattr sentinel
is unsupported on this hosted scratch filesystem; empty actual attributes were
tested. No production WSGI switch, reload, application/task write, network call
from native qualification, DB operation or broker operation occurred.

Independent full-byte receipt: 92,187 bytes, SHA-256
`b695b60f8f5ade9c6d333cf21e1a215cfc2953b096bbf54f67a80ab49b086017`.
Local evidence and frozen deployable package:
`C:/Users/RasPa/PythonAnywhereReviews/2026-12-04-dashboard-executor-recognition-001/`.
Packets001–004 are retained, consumed harness failures; none changed production.
001/002 stopped on pytest write guards;003 imported the preserved native module
and reproduced the nested-path failure;004 passed all115 tests and source checks
but expected a physical logfile path instead of the provider URL. Packet005 fixes
only those qualification adapters. No packet or mutation claim may be replayed.

Public read-only check at **18:46 UTC**: root, execute summary/task, pipeline task
and candidates all returned200. Production still shows unknown schedule and
unavailable attempt because this proposal is **not deployed**. Primary remains
COMPLETED, run `00cabde2089f4819b85c3a532a6aff7b`; PostgreSQL unified selection
has one row and `selection_ready=true`. `entry_ready=false` remains
`execution_premarket_preparation_expired`. No next natural scheduled execution
has been verified, and this preparation does not authorize a manual run.

Qualification intentionally avoids importing the full credential-loading Dash
application. The exact pure module and extracted unchanged route/selector are
qualified; full rendered/HTTP post-switch acceptance remains part of the approved
future rollout. Approval is requested because the owner asked for preparation;
no production activation has been inferred from earlier PR #824 approval.
