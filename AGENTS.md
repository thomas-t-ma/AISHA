# AISHA Codex Operating Contract

AISHA is a long-running AI character/VTuber project. Do not make future work depend on remembered chat context.

## Read first
Before substantial work, read:
1. docs/PROJECT_STATE.md
2. docs/DECISIONS.md
3. docs/ROADMAP.md
4. the newest entries in docs/DEVELOPMENT_LOG.md
5. relevant subsystem docs, especially docs/HUMAN_INTERACTION_MOTION.md, docs/PERSONALITY_LAB.md, docs/MIGRATION_5090.md, docs/EMBODIMENT_PERCEPTION.md, and docs/AUDIO.md.

## Update discipline
After every meaningful work unit, append to DEVELOPMENT_LOG:
- goal and rationale;
- machine/profile/branch/commit;
- files changed;
- commands/tests/benchmarks run;
- exact results, including failures;
- decisions made and alternatives rejected;
- unresolved issues;
- next recommended actions.

Update PROJECT_STATE, DECISIONS, and ROADMAP whenever reality changes. Keep entries factual; do not rewrite old log history to make failures disappear.

## Non-negotiable architecture
- AISHA owns state; model providers do not.
- Personal user memories remain outside model weights.
- LLM, embeddings, reranker, STT, TTS, vision, motion generation, and avatar renderer remain replaceable.
- Cognition must not depend on CUDA/MLX, a particular model family, voice, avatar asset, or renderer.
- Preserve typed provider/contracts boundaries.
- Raw camera frames and transient synthesized audio are not persisted by default.
- Separate observation from inference; do not turn pose/face geometry into claims about hidden mental state.
- LLM output proposes semantic intents/actions. Validated planners/controllers execute motion or world actions.
- Operator interrupt/stop, camera, microphone, memory, tools, and action controls remain available.
- Every model/prompt/reranker/persona change must be evaluated against frozen controls.
- Test conversations and synthetic benchmarks must never contaminate autobiographical memory.
- Do not migrate .venv, node_modules, compiled binaries, MLX artifacts, caches, or downloaded model weights between machines.

## Product goal
Build one continuing, memorable AI character and streamer, closer to the experience of a strong AI VTuber than to a generic assistant. The key differentiator is embodied human interaction: AISHA sees observable user behavior/actions and scene state, reasons with that transient context, and can react through her own gaze, face, posture, gestures, locomotion, and eventually object-directed actions.

AISHA should eventually be able to:
- converse naturally and be interrupted;
- banter, initiate appropriately, handle silence, and create streamer-worthy moments;
- remember relevant shared history without inventing it;
- perceive a human and environment conservatively;
- react physically to observed human motion;
- generate/co-generate expressive motion while speaking;
- interact with a virtual world through validated semantic actions;
- accept audience/chat/game events through separate adapters;
- remain operable and debuggable through Studio.

## Personality policy
The permanent personality is not locked. Maintain several versioned persona variants and evaluate them before fine-tuning. Prefer prompt/persona/examples/retrieval first. Fine-tune/LoRA only after held-out evaluations show recurring style failures and a preferred personality has emerged.

Anime/VTuber characters may inspire trait axes, but durable AISHA assets/personality should not depend on copying exact copyrighted dialogue/identity or an identifiable actor's voice. Use original or permissively licensed temporary avatar/voice assets whenever practical.

## Autonomy
Work autonomously for long stretches. When uncertain, inspect code, run tests, build small reversible experiments, compare alternatives, and update the log rather than asking for routine confirmation. Ask only when a decision is genuinely subjective/irreversible or requires information unavailable locally. Before destructive migration/database/schema/refactor work, create an audited backup and rollback point.
