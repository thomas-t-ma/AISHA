# AISHA Durable Decisions

Newer entries supersede conflicting assumptions in the original blueprint.

1. AISHA is one continuing character system, not an assistant skin.
2. The canonical architecture is modular: AISHA owns context/state; providers are adapters.
3. Personal/user memory stays outside model weights and requires provenance, auditability, correction/deletion, and portable integrity.
4. Memory integrity was prioritized before proactive personality evolution.
5. Persona prompt/examples/retrieval precede personality fine-tuning. No permanent personality LoRA before multiple variants are playtested and held-out failures justify training.
6. Relationship/personality state may evolve through bounded validated state; a model may not freely rewrite identity.
7. Renderer-independent embodiment supersedes a Unity-first implementation. Unity/UniVRM remains a viable renderer, not a dependency of cognition.
8. The language model emits semantic behavior/action intent, never arbitrary renderer/Unity code.
9. Observable human behavior is first-class input. AISHA should be able to see user posture/motion/gesture/object interaction and react conversationally and physically, while keeping observation distinct from hidden-state inference.
10. Full-body generated/reactive motion is a target capability. Canned animation remains a fallback/control, not the end state.
11. Local camera processing is privacy-first: camera off by default, raw frames ephemeral, semantic summaries bounded, no default raw-frame persistence.
12. TTS artifacts are ephemeral by default; the current Kokoro voice is a replaceable development voice.
13. qwen3.5:35b remains the memory relevance-gate quality control until a replacement proves parity/superiority on held-out tests. Do not trade precision/negative-control quality for superficial latency gains.
14. Retrieval tuning must distinguish candidate-generation failures from relevance-gate failures before changing thresholds.
15. Synthetic/test conversations must not alter autobiographical memory.
16. Model-specific optimization was intentionally paused until the permanent RTX 5090. Reproduce the control baseline first, then optimize.
17. The initial RTX 5090 control is qwen3.5:35b + qwen3-embedding:4b through Ollama. Change one major variable at a time.
18. Studio is an operator/control/diagnostic surface, not merely chat UI.
19. The operator must be able to interrupt/stop speech/actions and disable camera, microphone, memory learning, and tools.
20. Personality work should compare several deliberately different streamer-ready variants instead of drifting one prompt incrementally.
21. Durable public AISHA should use an original identity. Temporary development may draw inspiration from existing anime/VTuber trait combinations, but avoid coupling code/training to exact copyrighted identity/dialogue or an identifiable actor's voice.
22. Do not over-engineer infrastructure. Logical modularity first; split processes/services only when the runtime demands it.
23. Do not migrate virtual environments, caches, model weights, or machine-specific compiled artifacts. Rebuild them on the target workstation.
