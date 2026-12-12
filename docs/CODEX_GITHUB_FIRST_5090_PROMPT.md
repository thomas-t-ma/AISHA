# Prompt — GitHub-first recovery + RTX 5090 continuation

Run this in Codex on the PowerSpec AI90 / RTX 5090 with GPT-6.3 Astra Ultra.

You are taking ownership of AISHA from GitHub because the original workstation is not currently accessible. The user believes the most recent development cycle was pushed, but this is NOT guaranteed. Do not block on that uncertainty. Recover the best available project state from GitHub, document what can and cannot be proven, establish a clean 5090 baseline, and then continue development autonomously toward the finished product.

Repository:
https://github.com/thomas-t-ma/AISHA

Prepared handoff branch:
handoff/5090-astra-ultra

Historical mature branch:
feature/semantic-recall-v1

Prepared Windows/5090 fixes:
fix/windows-workstation-bootstrap

IMPORTANT RECOVERY PRINCIPLE
GitHub is the best currently available source of truth, not necessarily a proof that every source-workstation file was pushed. Treat missing private/runtime state as unavailable rather than inventing it. Continue all work that can be done from the repository. If the original workstation becomes available later, design the migration so its state can be reconciled safely.

START BY ACQUIRING AND AUDITING THE REPOSITORY YOURSELF
If the repository is not already present, clone it directly:
  git clone https://github.com/thomas-t-ma/AISHA.git
  cd AISHA

Then:
- git fetch --all --prune
- inspect every local/remote branch, tag, branch tip, merge-base, commit date, and recent history;
- build a concise branch lineage map;
- compare handoff/5090-astra-ultra against feature/semantic-recall-v1, fix/windows-workstation-bootstrap, feature/voice-v1, and all other feature branches;
- verify whether any branch contains code not represented in the handoff branch;
- inspect commit contents, not just timestamps;
- do NOT assume main is current: main is historically stale;
- note that feature/semantic-recall-v1 is hundreds of commits ahead of the older feature branches and is the known mature lineage;
- note that feature/voice-v1 has one unique historical commit not in feature/semantic-recall-v1. Inspect it carefully. Current mature code has a newer Kokoro/audio architecture, so do not merge/cherry-pick the old voice commit unless specific functionality is still valuable and compatible.

Check out handoff/5090-astra-ultra as the initial working base unless your audit finds a demonstrably newer/more complete GitHub lineage:
  git switch handoff/5090-astra-ultra

Before substantial development, read:
- AGENTS.md
- docs/PROJECT_STATE.md
- docs/DECISIONS.md
- docs/ROADMAP.md
- docs/DEVELOPMENT_LOG.md
- docs/MIGRATION_5090.md
- docs/PERSONALITY_LAB.md
- docs/HUMAN_INTERACTION_MOTION.md
- docs/EMBODIMENT_PERCEPTION.md
- docs/AUDIO.md
- README.md
- the original blueprint if it is present locally

Reconcile these documents against actual code. Newer decisions override the original blueprint where they conflict. Correct factual discrepancies and append them to DEVELOPMENT_LOG rather than silently rewriting history.

CREATE A RECOVERY CHECKPOINT
Create a new working branch from the best GitHub state, for example:
  migration/rtx5090-recovery
or another clear name.

Record:
- exact starting branch and commit;
- complete remote branch map;
- any unique commits found elsewhere and disposition (already superseded / ported / intentionally omitted / needs later review);
- what cannot be recovered without the old workstation.

WHAT MAY BE MISSING BECAUSE THE SOURCE WORKSTATION IS UNAVAILABLE
Do not expect Git to contain:
- services/aisha-core/.env;
- the active local SQLite conversation/memory database if correctly gitignored;
- Ollama weights/cache;
- downloaded vision/TTS/STT model caches;
- local virtual environments;
- node_modules;
- untracked benchmark result JSONs;
- any genuinely unpushed source edits.

First search the repository/history for any legitimate portable snapshots/manifests/results that WERE intentionally committed. Do not expose or commit private data if discovered.

If there is no recoverable AISHA state snapshot:
- initialize a clean local database on the 5090;
- preserve the code-level memory implementation and tests;
- clearly record "historical private AISHA state not yet restored" in PROJECT_STATE/DEVELOPMENT_LOG;
- design the target state so an audited snapshot from the old workstation can be merged/restored later without wiping new development;
- keep test/personality experiments in Test conversation mode so the fresh autobiographical state is not polluted.

Do NOT let missing private history block code/product development.

RTX 5090 SETUP AND REPRODUCTION
The target machine is a PowerSpec AI90 with NVIDIA RTX 5090 32 GB.

Use Python 3.12 or 3.13, not Python 3.14 for AISHA Core unless the project requirements have been deliberately updated and validated.
Rebuild machine-specific environments from scratch. Never copy venv, node_modules, MLX binaries, CUDA/PyTorch binaries, or old model-cache internals.

Use the prepared nvidia-5090 profile initially.

Install/validate:
- Git;
- current stable NVIDIA driver appropriate for the RTX 5090;
- Python 3.12/3.13;
- Node/npm via the project bootstrap;
- Ollama;
- project Core/Studio/Body dependencies;
- optional Vision/Voice/Listen dependencies.

Pull the CONTROL models first:
- qwen3.5:35b
- qwen3-embedding:4b

Do not substitute a different model until the historical quality baseline is reproduced or you have documented why exact reproduction is impossible.

Run/fix:
- Core tests;
- Ruff/lint if configured;
- Studio build;
- Body build;
- doctor;
- /v1/health;
- Studio/Core/Body startup;
- Vision;
- Voice;
- Listen;
- all four concurrently.

The Windows bootstrap should fail clearly and reproducibly, not depend on one-off shell fixes. Fix setup problems in source.

Create a one-command RTX 5090 smoke/regression script if one does not already exist.

FREEZE THE AVAILABLE CONTROL
Reproduce every memory/reranker benchmark available in the repo and identify which historical results can be directly compared.

Important recorded historical quality references:
- unified final-gate benchmark: 19/20 exact, 93.3% precision, 100% recall, 7/7 negatives;
- strongest recorded 35B-MLX holdout: 31/32 exact, 95.0% precision, 100% recall, 0 protocol failures;
- 30-case temporary-5080 end-to-end qwen3.5:35b control: 26/30 exact, 94.7% precision, 81.8% recall, ~24.3 s median gate;
- 9B Q8 comparison: 24/30 exact, 72.7% recall, ~3.8 s median gate; the speed gain was NOT accepted because quality loss was material.

Some earlier numbers came from Apple MLX and are quality references rather than direct NVIDIA latency controls.

Measure on the 5090:
- exact/precision/recall/negative controls;
- candidate vs relevance-gate failures;
- TTFT;
- tok/s;
- gate latency;
- embedding latency;
- cold/warm load;
- RAM/VRAM;
- full-stack concurrency.

Never loosen retrieval thresholds simply to repair one benchmark miss. Diagnose candidate generation separately from the final gate.

THEN CONTINUE DEVELOPMENT — DO NOT STOP AT MIGRATION
This is a long autonomous run. Implement, test, benchmark, inspect, fix, commit, log, and continue.

The product target is a compelling persistent AI VTuber/character, not a generic assistant.

TOP PRODUCT DIFFERENTIATOR: EMBODIED HUMAN INTERACTION
AISHA should have excellent interaction with an actual human because she can SEE observable behavior/actions and react to them.

Build toward:
human microphone + camera + pose/hands/face/head + objects + motion + scene changes
-> temporal interaction state
-> relevance policy
-> AISHA cognition
-> coordinated speech + gaze + expression + posture + gesture + locomotion + object-directed action.

Examples:
- user waves -> AISHA notices and can wave back;
- user points -> AISHA can look/gesture toward the relevant target;
- user approaches/leaves/returns -> AISHA can react naturally;
- user stands/sits/moves an object -> AISHA can notice when relevant;
- user interrupts -> AISHA cancels/adapts both speech and motion;
- user movement can condition AISHA's own reactive movement.

Keep observation separate from inference. Do not infer hidden mental state, diagnosis, or protected traits from pose/face geometry.

AISHA'S OWN GENERATED/REACTIVE MOTION
Do not stop at canned animation, though keep deterministic clips as fallback/control.

Research and benchmark the current open ecosystem, including:
- ARDY;
- Human-X Interaction;
- ReMoGen;
- Kimodo;
- current co-speech gesture generation;
- any newer superior real-time human-motion/reaction systems you find.

Use isolated environments/processes when research stacks have conflicting CUDA/PyTorch requirements.

Create renderer/model-neutral contracts such as:
- MotionIntent;
- MotionConstraint;
- MotionContext;
- MotionProvider;
- MotionClip/MotionStream;
- motion completion/failure events.

The LLM must not emit raw joint transforms. Generated motion must pass retargeting plus IK/contact/collision/joint-limit validation.

Aim for:
- speech-synchronized expressive gesture;
- gaze/head/face/posture coordination;
- reaction to observed human movement;
- interruption/replanning;
- locomotion;
- object-directed movement;
- continuity across motion segments.

Benchmark latency, generation FPS, VRAM, reaction time, semantic appropriateness, continuity, foot sliding, collisions, retarget quality, and cancellation.

PERSONALITY LAB
The final AISHA personality is intentionally NOT locked. Do not fine-tune one personality prematurely.

Implement several strongly differentiated original, streamer-ready persona variants behind a versioned selector, initially:
1. Deadpan Gremlin — dry, teasing, concise, mischievous, excellent banter.
2. Bright Chaos — cute, energetic, expressive, turns mundane events into bits.
3. Warm Clubmate — comfortable, lightly teasing, human-attuned, good long-form companionship.
4. Elegant Deadpan — composed, clever, restrained smugness, occasional fluster/chaos.

Anime/VTuber characters may inspire trait dimensions, but durable AISHA should remain an original identity. Do not copy exact dialogue/catchphrases/biography or couple the system to an identifiable actor's voice.

Evaluate using Test conversation mode so experiments cannot alter autobiographical memory.

Build held-out playtests for:
- banter;
- comedic timing;
- cuteness without baby-talk;
- warmth;
- teasing;
- disagreement;
- mistakes;
- silence/dead air;
- initiative;
- interruption;
- recurring jokes;
- memory callbacks;
- camera-observed behavior;
- audience events;
- game events;
- assistant-isms;
- repetition/catchphrase fatigue;
- coherent 5–15 minute conversational arcs.

Prepare blind owner playtest packets. Only after a clear preferred personality emerges and recurring prompt-level failures remain should you consider LoRA/SFT/preference training. Never train private personal memories into personality weights.

AVATAR
There is no permanent model yet.
Find/create an original or permissively licensed anime-style 3D placeholder that supports:
- humanoid/full-body rig;
- facial expressions;
- lip sync;
- gaze;
- motion retargeting;
- replaceability.

VRM is a sensible interchange format, but renderer choice remains open. Compare current Three.js/VRM, Unity/UniVRM, and other relevant options. Keep cognition renderer-independent.

VOICE
There is no permanent voice.
Kokoro is the current local baseline. Add a voice selector and compare several replaceable synthetic voices for naturalness, latency, stability, expressive range, and streamer fit.
Complete streaming/chunked TTS, microphone privacy state, VAD, partial STT, barge-in, unheard-output truncation, and self-echo mitigation.

STREAMER MODE
After direct human interaction is solid enough, add provider-neutral:
- audience/chat input;
- audience event ranking/scheduling;
- public audience memory separate from private owner autobiographical memory;
- moderation/operator controls;
- sub/donation/game events;
- validated OBS/scene actions;
- proactive dead-air behavior;
- multi-party reference/speaker resolution.

DURABLE PROJECT CONTEXT
After every substantial work unit:
- append DEVELOPMENT_LOG;
- update PROJECT_STATE if current reality changed;
- update DECISIONS for new durable choices;
- update ROADMAP checkboxes/order;
- record tests/benchmarks and failures;
- commit coherent milestones.

Do not make future progress depend on this prompt remaining in context.

AUTONOMY
Do not stop after planning.
Proceed as far toward the finished product as reasonably possible.

You may:
- create branches/worktrees;
- install normal project dependencies;
- research current libraries/papers/repos;
- create benchmarks/prototypes;
- refactor with rollback points;
- generate temporary assets;
- use synthetic placeholder voices/avatar assets;
- choose reversible technical defaults.

Pause only for:
- a genuinely subjective final choice after preparing comparisons (e.g. final personality/avatar/voice);
- credentials/terms/license acceptance requiring the user;
- hardware actions you cannot perform;
- irreversible/destructive actions that cannot first be sandboxed.

If you must pause, finish every independent task first and leave exact state/next actions in the durable docs.

FINAL GOAL
Move AISHA as far as possible toward a polished, responsive, memorable embodied AI VTuber whose defining strength is natural conversation plus physically grounded interaction with the human she can see, while keeping models, memory, voice, vision, motion, and renderer replaceable.
