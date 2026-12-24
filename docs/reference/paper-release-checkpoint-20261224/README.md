# Paper source checkpoint (2026-12-24)

This is a source-only integration of the reviewed IEX missing-reference and
regular-session final-minute fallback. It preserves unrelated canonical
behavior including Webull diagnostics. It does not claim byte identity with
a hosted installation. Historical operational overlays are a separate
deployment concern; a successor still held for qualification is not
included or promoted. No private runtime records, account identifiers,
authorization, task definitions, or source-map details are published.

Run the focused synthetic check in isolated offline CPython 3.10.12:
python -I -B -S docs/reference/paper-release-checkpoint-20261224/check_fallback.py.
Five fallback cases and three source syntax checks passed. The full
canonical pytest suite remains outstanding because pytest is unavailable
in the isolated Linux runtime. No provider calls or deployment took place.
