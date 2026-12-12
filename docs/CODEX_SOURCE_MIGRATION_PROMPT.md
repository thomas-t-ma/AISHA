# Prompt 1 — run with GPT-6.3 Astra Ultra in Codex on the SOURCE workstation

You are taking ownership of AISHA's source-machine migration and preparing it for continued autonomous development on a PowerSpec AI90 with an RTX 5090 32 GB.

Work autonomously. Do not make me copy/paste routine commands. Inspect the local repository/files directly and carry the task through as far as possible. Do not assume GitHub is current: the local source checkout may contain uncommitted or unpushed work.

FIRST:
1. Read AGENTS.md if present.
2. Read docs/PROJECT_STATE.md, DECISIONS.md, ROADMAP.md, DEVELOPMENT_LOG.md, MIGRATION_5090.md, PERSONALITY_LAB.md, HUMAN_INTERACTION_MOTION.md, EMBODIMENT_PERCEPTION.md, AUDIO.md, and the repository README.
3. Inspect Git status, branches, remotes, recent commits, worktrees, ignored/untracked files, and relevant local data.
4. Reconcile those docs against actual code. Correct docs if they are wrong, preserving append-only log history.

MIGRATION OBJECTIVE:
Create an audited, reproducible handoff from this machine without copying machine-specific environments/caches.

Required work:
- identify every uncommitted/untracked file and classify it as source, private configuration, durable state, benchmark/result, asset, cache/generated, or disposable;
- preserve all intended source changes in Git on a dedicated migration branch;
- do NOT commit .env, databases, private conversation/memory data, model weights, venvs, node_modules, caches, raw media, or secrets;
- run the strongest feasible test/build/lint suite before export;
- run the deterministic memory-ledger audit;
- stop Core before snapshotting state;
- create and verify the existing audited AISHA state snapshot;
- preserve .env privately;
- preserve durable non-Git assets/results that cannot be recreated;
- record Git commit/branch/remotes, Python/Node/npm/Ollama versions, installed Ollama model list, and machine info;
- generate SHA-256 hashes and a MANIFEST.md for the handoff;
- retain benchmark result JSONs and enough metadata to reproduce them;
- do not migrate .venv, node_modules, MLX/CUDA compiled packages, or downloaded model caches;
- push the source migration branch and report the exact commit.

Also inspect the prepared handoff/5090-astra-ultra and fix/windows-workstation-bootstrap branches. Integrate useful context/bootstrap fixes into the migration branch without overwriting newer local work. Resolve conflicts carefully.

Before finishing, ensure the handoff contains:
- verified state snapshot ZIP;
- private .env copy;
- migration manifest;
- source commit/branch name;
- benchmark/results archive if present;
- hashes/checksums;
- a short RESTORE_NEXT.md giving the exact first commands to run on the 5090.

Do NOT delete or modify the original source database after snapshotting beyond normal audited operations. Do not remove the old checkout after export.

When migration preparation is complete, update docs/DEVELOPMENT_LOG.md, PROJECT_STATE.md, ROADMAP.md and DECISIONS.md if needed. Commit/push all non-private documentation/source changes.

Then give me only:
1. migration branch + exact commit;
2. path to the handoff directory/bundle;
3. audit/test/build summary;
4. anything that could not be preserved automatically;
5. the exact prompt I should paste into Codex on the 5090 (you may refine the checked-in destination prompt if needed).
