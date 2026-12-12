# AISHA migration: source workstation -> PowerSpec AI90 RTX 5090

Treat the source machine's actual checkout and local state as authoritative until audited. Do not assume GitHub contains every local change.

## What must migrate
1. intended source code/docs/config changes, through Git;
2. audited AISHA SQLite state, through the existing snapshot bundle;
3. services/aisha-core/.env, transferred privately and never committed;
4. any durable user-created assets/datasets/benchmark outputs not already tracked;
5. an inventory of installed Ollama models and machine/runtime versions for reproducibility.

## What must NOT migrate
- .venv directories;
- node_modules;
- __pycache__ / compiled artifacts;
- MLX binaries or Apple-specific wheels;
- CUDA/PyTorch binaries from another machine;
- Ollama model-cache internals or downloaded vision/TTS/STT caches unless there is a deliberate checksum-verified reason;
- transient audio/video/camera artifacts.

Rebuild machine-specific dependencies on the 5090.

## Source-machine export procedure
Stop AISHA Core before database migration.

From the actual source checkout:
1. record:
   - git status --short
   - git branch --show-current
   - git rev-parse HEAD
   - git remote -v
   - git log -20 --oneline --decorate
   - git ls-files --others --exclude-standard
2. inspect all uncommitted/untracked files. Decide which are source, private state, generated artifact, cache, or disposable.
3. run the full Core test suite and Studio/Body builds if feasible.
4. run memory audit:
   `cd services/aisha-core`
   `python scripts/audit_memory_ledger.py --json`
5. create state snapshot:
   `python scripts/snapshot_aisha_state.py --output <handoff>/aisha-state.zip`
6. verify the bundle:
   `python scripts/snapshot_aisha_state.py --verify <handoff>/aisha-state.zip --json`
7. copy .env into a private handoff directory.
8. preserve benchmark JSON/results and any non-Git durable assets.
9. record model/runtime inventory:
   - ollama --version
   - ollama list
   - Python version
   - Node/npm versions
   - OS/hardware details
10. create SHA-256 hashes for all handoff files.
11. commit/push all intended source changes to a dedicated migration branch. Do not commit private state, .env, databases, model weights, or caches.
12. produce a MANIFEST.md describing every file in the handoff bundle and whether it must be restored or only retained for reference.

## 5090 restore procedure
1. install Git, Python 3.13 or 3.12, NVIDIA driver, Ollama, and required system prerequisites.
2. clone the audited migration branch.
3. run the prepared Windows bootstrap with nvidia-5090 + required optional subsystems.
4. restore .env privately.
5. pull the control models through Ollama:
   - qwen3.5:35b
   - qwen3-embedding:4b
6. verify target snapshot before restore.
7. stop Core, restore with scripts/restore_aisha_state.py, then rerun audit.
8. run Core tests, Ruff if configured, Studio build, Body build, doctor, and one-command startup.
9. validate /v1/health before Studio.
10. validate Vision/Voice/Listen/Body individually and concurrently.
11. reproduce frozen memory benchmarks before changing models or thresholds.
12. create a 5090 baseline report and append DEVELOPMENT_LOG.

## Failure rule
Never delete the source-machine checkout/state until the 5090:
- has a verified restored database,
- passes memory integrity,
- passes tests/builds,
- reproduces key behavior/benchmarks,
- and has a fresh 5090 snapshot plus pushed source commit.
