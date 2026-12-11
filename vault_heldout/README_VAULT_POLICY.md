# vault_heldout policy

This directory is the sealed held-out vault for Project Apex (2018–2026 evaluation data).
Everything in it is gitignored except this README.

## Rules

1. **Dev code must never read this directory.** Any read of `vault_heldout/` from dev
   code is a HARD ERROR (`protocol.lock.json` → `isolation_and_audit.dev_read_vault_behavior`).
2. **No real NVDA metrics or plots before Phase 4B** (`real_nvda_metrics_or_plots_before_phase_4b`: FORBIDDEN).
3. Dev and warm-up work may only use data through the warm-up window (`calendar.warmup_end`).
4. Vault contents are never committed, copied into reports, or hashed into public manifests.
   Phase 1 split evidence lives in `DATA_FREEZE_REPORT.md` and `ISOLATION_PROOF.md`, not here.
5. Any violation is recorded in the phase handoff as an unresolved exception and blocks the gate.

## Scope of this README

It documents policy only. It contains no data, no hashes of vault contents, and no results.
