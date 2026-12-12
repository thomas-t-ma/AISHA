# AISHA Development Log

Append-only engineering record. Newest work may be added at the top, but do not silently rewrite historical results.

## 2026-12-11 — RTX 5090 handoff preparation
Goal:
- make AISHA robust to model/context changes and prepare source-to-PowerSpec-AI90 migration;
- preserve later decisions that supersede the original blueprint;
- elevate human observation + reactive/generative full-body motion to a core differentiator.

Known state:
- mature lineage is feature/semantic-recall-v1, not stale main;
- PowerSpec AI90 target has RTX 5090 32 GB;
- existing Windows bootstrap/launcher had earlier dependency-probe and backend-readiness problems; a prepared fix branch adds safer probes, Core readiness gating, Python 3.12/3.13 enforcement, and nvidia-5090 profile;
- initial 5090 control remains qwen3.5:35b + qwen3-embedding:4b;
- memory-specific tuning was intentionally paused until the permanent 5090;
- personality remains intentionally unsettled.

New product emphasis:
- excellent direct interaction with a real human is a primary differentiator;
- AISHA should observe human actions/behavior and scene state and respond both verbally and with her own coordinated physical behavior;
- research current real-time reaction/motion generation instead of relying indefinitely on canned animation.

Next:
1. source-machine Codex audit/export;
2. 5090 restore/bootstrap;
3. reproduce frozen baseline;
4. proceed autonomously through ROADMAP while updating this log.

## Historical baseline summary
- FastAPI Core + React Studio + SQLite/provider separation established.
- explicit and learned memory evolved into a provenance/revision/integrity ledger.
- snapshot/restore and deterministic memory audit added.
- test-conversation isolation added.
- hybrid lexical/semantic memory retrieval and relevance gating benchmarked.
- qwen3.5:35b retained as quality control after smaller reranker comparisons.
- renderer-independent embodiment/perception contract added.
- local MediaPipe face geometry + EfficientDet-Lite0 object detection added with ephemeral raw frames.
- bounded affect and renderer-local procedural life added.
- Kokoro ONNX local TTS + ephemeral audio + waveform mouth movement added.
- STT/faster-whisper scaffolding added.
- model-specific optimization paused for permanent 5090 migration.
