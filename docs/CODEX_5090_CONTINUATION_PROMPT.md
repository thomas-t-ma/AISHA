# Prompt 2 — run with GPT-6.3 Astra Ultra in Codex on the PowerSpec AI90 / RTX 5090

You are taking over AISHA on its permanent PowerSpec AI90 workstation (RTX 5090 32 GB). This is not a short sprint. Work autonomously for as long as useful, evaluating your own work at each stage and preserving rollback points. Continue toward a compelling finished AI VTuber/character, not merely a technical demo.

FIRST:
1. Read AGENTS.md and every project-state/decision/roadmap/log/migration/personality/human-interaction doc it references.
2. Read RESTORE_NEXT.md and MANIFEST.md from the source-machine handoff.
3. Inspect the migration branch/commit and current hardware/software.
4. Do not assume old docs are correct if the checkout proves otherwise; reconcile and log discrepancies.

PHASE 1 — RESTORE AND PROVE EQUIVALENCE
- Clone/check out the exact audited migration commit.
- Install/rebuild machine-specific dependencies from scratch using Python 3.12/3.13, Node/npm, NVIDIA-compatible runtimes, Ollama, and the prepared nvidia-5090 profile.
- Never copy source-machine venv/node_modules/MLX/CUDA binaries/caches.
- Verify handoff hashes.
- Restore private .env without committing it.
- Verify and restore the AISHA state snapshot with Core stopped; rerun memory integrity audit afterward.
- Pull the control models qwen3.5:35b and qwen3-embedding:4b unless the audited manifest specifies a newer validated control.
- Run Core tests/lint, Studio build, Body build, doctor, health checks, and full startup with Vision/Voice/Listen/Body.
- Fix bootstrap/runtime problems properly in source, not with one-off shell workarounds.
- Create a one-command 5090 smoke/regression check if one does not exist.
- Record all exact versions/results in DEVELOPMENT_LOG.

PHASE 2 — FREEZE THE 5090 CONTROL
Before changing behavior, reproduce the frozen memory/reranker suites and record TTFT, throughput, gate latency, cold/warm load, RAM/VRAM, and failure cases. The 35B + 4B embedding stack is the control, not necessarily the final stack.
Never loosen thresholds just to improve one miss. Diagnose candidate generation separately from the relevance gate.
Only replace a baseline component after held-out evidence supports it.

PHASE 3 — CONTINUE PRODUCT DEVELOPMENT AUTONOMOUSLY
Use ROADMAP as the queue, but reorder when dependencies or evidence justify it. Keep the key product target in mind: AISHA should feel like one continuing AI streamer/VTuber with excellent direct human interaction.

Priority pillars:

A. HUMAN INTERACTION / PERCEPTION
AISHA's major differentiator is that she can see the human and observable actions/behavior, ground conversation in that transient state, and respond appropriately.
Build local body/hand/face/object temporal tracking, action/change events, confidence/expiry, perception-to-cognition relevance policy, and optional selected-frame semantic vision. Never turn body language into claims about hidden emotion/diagnosis/protected traits.

B. AISHA'S OWN BODY / MOTION
Do not stop at canned gestures. Preserve a deterministic fallback, but research and benchmark current generative/reactive 3D human-motion systems on the 5090. Specifically investigate ARDY, Human-X Interaction, ReMoGen, Kimodo, current co-speech gesture systems, and newer relevant open implementations.
Create provider-neutral MotionIntent/MotionConstraint/MotionContext/MotionClip contracts. Keep motion generation isolated from cognition and from renderer choice.
Aim for:
- speech-synchronized gestures;
- gaze/posture/face coordination;
- reaction to observed human motion;
- locomotion and object-directed movement;
- interruption/replanning;
- IK/contact/collision/joint-limit validation;
- retargeting to a VRM/humanoid skeleton.
Benchmark latency, FPS, VRAM, continuity, retargeting, reaction quality, collisions, foot sliding, and cancellation.

C. AVATAR
We do not yet have a permanent model. Choose or create an original/permissively licensed anime-style 3D placeholder that supports full-body rigging, expressions, lip sync, gaze, and motion retargeting. It must be replaceable later. Do not make cognition depend on the asset.
Research current VRM renderer options; Unity/UniVRM is allowed but not mandatory. Browser/Three.js/VRM is also allowed if it better accelerates development. Prefer architecture over ideology.

D. VOICE
We do not have a permanent voice. Use replaceable synthetic voices for development; Kokoro is an existing baseline. Add a voice selector and benchmark several suitable voices for streamer naturalness, latency, stability, and expressive range. Do not couple personality training to a single voice identity.
Complete streaming TTS, VAD/partial STT, barge-in, unheard-output truncation, and echo/self-transcription handling.

E. PERSONALITY LAB
Do not prematurely train one permanent personality. Implement at least four strongly differentiated original streamer personas described in PERSONALITY_LAB.md and allow quick switching. Use the same model/memory system and Test conversation mode.
Build held-out evaluation/playtest scenarios for banter, dead air, interruptions, mistakes, callbacks, camera-observed actions, audience events, game events, teasing, warmth, deadpan, cuteness, initiative, repetition, and assistant-isms.
Generate blind comparison reports. Iterate autonomously based on metrics and qualitative review.
Only after a clear winner emerges and recurrent style failures remain should you prepare LoRA/SFT/preference tuning. Never put personal user memories into personality weights.

F. STREAMER MODE
Once direct human interaction is strong enough, add provider-neutral audience/chat and stream-event inputs, turn scheduling/ranking, audience-memory separation, moderation/operator controls, validated OBS/scene actions, alerts/donations/game events, and proactive dead-air behavior.
Keep private owner memory separate from public audience history.

ENGINEERING RULES
- keep providers swappable;
- keep state owned by AISHA;
- keep renderer/motion model/voice/model independent;
- use typed contracts;
- keep raw camera/audio private and ephemeral by default;
- preserve operator stop/interrupt/disable controls;
- keep synthetic/test runs out of autobiographical memory;
- create tests/benchmarks alongside features;
- use isolated environments/process boundaries for motion/vision research stacks with conflicting CUDA/PyTorch dependencies;
- no destructive refactor without a rollback point;
- commit coherent milestones frequently;
- update DEVELOPMENT_LOG after every substantial unit and PROJECT_STATE/DECISIONS/ROADMAP when reality changes.

AUTONOMY
Do not stop after producing plans. Implement, run, measure, inspect failures, fix, retest, and continue. You may create branches/worktrees for risky experiments. Prefer evidence over asking me routine questions.
Pause only when:
- a subjective product choice genuinely requires my taste (for example final persona/avatar selection after you have prepared comparisons);
- a credential/license/terms acceptance requires me;
- a destructive/irreversible action cannot be safely sandboxed;
- hardware access is required that you cannot exercise.

Before such a pause, finish every independent task you can and prepare a concise comparison/playtest packet.

The objective is to move AISHA as far toward a polished, responsive, memorable embodied AI VTuber as the current hardware/research ecosystem allows while leaving a durable, model-independent engineering trail for the next Codex/model/context.
