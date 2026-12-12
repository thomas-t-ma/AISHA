# AISHA Human Interaction + Motion

This is a core product pillar.

## Product requirement
AISHA should not merely talk while an avatar idles. She should perceive observable human behavior and scene changes, maintain short-lived interaction state, and respond through both language and coordinated physical behavior.

Examples:
- user waves -> AISHA notices and may wave back;
- user points toward an object -> AISHA can look/turn/gesture toward the referenced region/object;
- user leans closer -> AISHA may shift gaze/posture or comment if contextually useful;
- user stands/leaves/re-enters -> AISHA can react naturally;
- user offers or moves an object -> AISHA can track the object and later interact in a virtual environment if supported;
- user interrupts while AISHA speaks -> speech and motion adapt/cancel coherently.

## Perception stack
Keep a layered, replaceable design:
1. camera capture with explicit privacy state;
2. low-level local tracking: body pose, hands, face/head geometry, people, objects, motion;
3. temporal tracker/action-change detector;
4. InteractionObservation events with confidence and expiry;
5. optional selected-frame/video semantic model for ambiguous objects, OCR, or action semantics;
6. PerceptionPolicy selects only relevant transient context for cognition.

Never infer hidden emotion/diagnosis/protected traits from pose/face geometry.

## Motion stack
Use provider-neutral contracts:
- MotionIntent: semantic purpose (acknowledge, greet, point, recoil, celebrate, explain, idle, etc.)
- MotionConstraint: target, trajectory, key pose, timing, occupied hands, collision/scene constraints
- MotionContext: current avatar pose, prior motion, speech timing, observed-human motion, scene geometry
- MotionClip/stream: skeleton rotations/positions + timing + confidence/metadata

Pipeline:
cognition/interaction policy
-> semantic MotionIntent
-> motion planner/provider
-> retargeter
-> IK/contact/collision/joint-limit validation
-> renderer
-> completion/failure event back to Core.

The LLM never emits raw joint transforms.

## 2026 research candidates to benchmark
Do not blindly integrate all of them; build adapters/benchmarks.

- ARDY: real-time autoregressive diffusion with streaming text prompts and long-horizon kinematic constraints. Strong candidate for online locomotion/gesture planning.
- Human-X Interaction: reaction diffusion planner conditioned on observed actor motion plus physics-based tracking; directly relevant to human-to-avatar reactive interaction.
- ReMoGen: real-time interaction-to-reaction generation using observed human motion, scene geometry, and optional semantic inputs; directly aligned with AISHA's differentiator.
- Kimodo: high-quality constrained human motion generation; useful for offline generation, motion libraries, and quality baseline.
- Co-speech gesture models: evaluate only if they improve speech-synchronized upper/full-body expressiveness beyond a simpler semantic-gesture layer.

## Practical staged integration
Stage A: deterministic gesture vocabulary remains a fallback/control.
Stage B: generate high-quality clips offline and cache them under semantic labels.
Stage C: real-time co-speech/intent-conditioned gesture generation.
Stage D: observed-human-conditioned reaction generation.
Stage E: scene/object-grounded motion + virtual-world actions.
Stage F: continuous mixed planning with interruption/replanning.

## 5090 experiments
Run motion models in isolated environments initially so their PyTorch/CUDA requirements cannot destabilize AISHA Core. Prefer a local process/provider boundary if dependencies conflict.

Benchmark:
- motion start latency;
- steady-state generation rate vs 30/60 FPS needs;
- VRAM;
- continuity across prompt changes;
- reaction latency to new human observations;
- foot sliding/contact quality;
- self/body collision;
- retargeting quality to chosen avatar;
- semantic appropriateness;
- speech synchronization;
- cancellation/replan behavior.

A generated-motion model is not accepted solely because demos look good. It must work under AISHA's interactive latency and control requirements.
