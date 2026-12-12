# AISHA Project State — handoff to PowerSpec AI90 / RTX 5090

## Source of truth
Current mature development lineage: `feature/semantic-recall-v1`. GitHub `main` is stale and must not be treated as the current product.

Prepared continuation branches:
- `fix/windows-workstation-bootstrap`: Windows bootstrap hardening + dedicated RTX 5090 profile.
- `handoff/5090-astra-ultra`: durable context/docs for migration and autonomous Codex continuation.

The source workstation may contain newer uncommitted/unpushed work. Before migration, Codex must audit the actual local checkout and reconcile it rather than assuming GitHub is complete.

## Hardware target
PowerSpec AI90, NVIDIA GeForce RTX 5090, 32 GB VRAM. This is the permanent high-performance AISHA workstation for the next development phase.

## Current validated architecture
- FastAPI AISHA Core with typed/provider-separated orchestration.
- React/TypeScript AISHA Studio.
- Separate renderer/client boundary for AISHA Body; cognition is renderer-independent.
- SQLite conversation + autobiographical memory state.
- Memory ledger with source provenance, revision history, integrity audit, and audited portable snapshot/restore.
- Manual memory and learned/autonomous memory paths.
- Test conversation mode that keeps retrieval active but disables autobiographical learning.
- Hybrid memory retrieval: lexical + qwen3-embedding semantic candidates + relevance gate.
- Memory retrieval diagnostics exposed in events/Studio.
- Local Windows perception backend using OpenCV/MediaPipe with face geometry and EfficientDet-Lite0 object detection.
- Raw camera frames remain ephemeral and do not enter Core persistence.
- Bounded semantic embodiment activity/affect with renderer-local blink/gaze/breath/head drift.
- Kokoro ONNX local TTS with ephemeral audio registry and waveform-driven mouth amplitude.
- faster-whisper STT scaffolding/setup path exists.
- Portable state snapshot scripts and deterministic memory integrity audit exist.
- Windows launcher supports Studio/Core/Body and opt-in Vision/Voice/Listen.

## Frozen memory baseline
The memory/reranker work reached a quality point where model-specific tuning was intentionally paused on temporary hardware pending the 5090.

Important historical controls to preserve:
- earlier 20-case unified final-gate benchmark: 19/20 exact, 93.3% precision, 100% recall, 7/7 negatives; median gate about 1.58 s, max 5.67 s;
- 35B-MLX holdout at its strongest recorded point: 31/32 exact (96.9%), 95.0% precision, 100% recall, 0 protocol failures; median gate 2.364 s, max 4.101 s;
- 30-case end-to-end pipeline control on the temporary 5080: qwen3.5:35b scored 26/30 exact with 94.7% precision, 81.8% recall and about 24.3 s median gate;
- 9B Q8 comparison on that 30-case suite: 24/30 exact, 72.7% recall and about 3.8 s median gate;
- the speed advantage of 9B was not accepted because recall/quality losses were material.

Preserve the existing smoke/full/hard/holdout/end-to-end suites and reproduce them before changing the production gate. Benchmark provenance matters: some earlier MLX numbers came from the M2 Max and are quality references, not direct 5090 latency controls.

Initial 5090 profile:
- conversation/gate model: qwen3.5:35b (non-MLX)
- embeddings: qwen3-embedding:4b
- 32k context initially
- local Ollama runtime

Do not assume this is the final 5090-optimal model. It is a migration control.

## Current embodiment direction
The old blueprint's Unity-first assumption is no longer binding. Core emits semantic activity/affect/action intent; the renderer interprets it. Browser/Three.js/VRM, Unity/UniVRM, or another renderer may be selected after benchmarking. Full-body interaction now deserves explicit research into real-time generative motion, not only canned clips.

## Current personality state
The checked-in identity is intentionally minimal: curious, technically capable, direct, lightly playful, honest about uncertainty. This is not the final personality. The user wants a strong AI-streamer personality and wants multiple distinct variants tested before choosing one.

## Major missing product capabilities
1. audited migration and complete reproduction on 5090;
2. robust one-command setup/smoke tests;
3. production-quality full-duplex voice/barge-in/echo handling;
4. streamer-grade personality and proactive behavior;
5. avatar asset/renderer of compelling quality;
6. reactive full-body motion and co-speech gesture generation;
7. richer perception-to-cognition policy for observable human actions;
8. selected-frame semantic vision when local geometry/object labels are insufficient;
9. audience/chat/game/OBS integration;
10. safe virtual-world action/environment layer;
11. comprehensive regression/evaluation harness across personality, voice, perception, motion, memory, and streamer behavior.

## Original blueprint status
The original blueprint remains useful as a broad target, but later decisions supersede details. In particular:
- modular providers/state ownership remain correct;
- Unity is optional rather than mandatory;
- fine-tuning remains deferred;
- memory implementation is much more mature than the blueprint;
- model-specific memory tuning is frozen until 5090 reproduction;
- human perception + reactive motion is now a core differentiator, not just a late feature.
