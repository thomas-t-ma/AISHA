# AISHA Roadmap — RTX 5090 continuation

## M0 Durable project context
- [x] Codex operating contract
- [x] current-state and durable-decision docs
- [x] roadmap and development-log convention
- [x] 5090 migration plan
- [x] personality-lab plan
- [x] human interaction/motion research plan
- [ ] Codex validate these docs against the actual source-machine checkout

## M1 Audited migration to PowerSpec AI90 / RTX 5090
- [ ] inventory source checkout, branch, commit, remotes, uncommitted/untracked files
- [ ] run full tests/builds/audits on source
- [ ] create and verify audited SQLite state snapshot
- [ ] preserve .env and durable non-Git local files separately
- [ ] record Ollama/model/runtime inventory, benchmark artifacts, hashes
- [ ] push all intended source changes to a migration branch
- [ ] clone/restore on 5090 without copying venv/node_modules/model caches
- [ ] fresh Python 3.12/3.13 + Node/npm + CUDA-compatible local runtimes
- [ ] restore/audit local state
- [ ] green Core tests, Studio build, Body build, doctor, startup smoke

## M2 5090 baseline freeze
- [ ] record hardware, NVIDIA driver, CUDA/runtime, Python, Node, Ollama, package versions
- [ ] pull qwen3.5:35b + qwen3-embedding:4b
- [ ] reproduce frozen memory benchmarks
- [ ] measure TTFT, tok/s, gate latency, cold/warm load, RAM/VRAM
- [ ] validate Vision, Voice, Listen, Studio, Body concurrently
- [ ] create one-command smoke/regression runner
- [ ] freeze a reproducible baseline report

## M3 Memory/reranker optimization
- [ ] preserve the frozen control
- [ ] research current NVIDIA-compatible dedicated rerankers/cross-encoders
- [ ] benchmark candidates on existing smoke/full/noisy/held-out suites
- [ ] tune candidate generation separately from gate
- [ ] require unseen-case validation before replacing production gate
- [ ] optimize latency only with no meaningful quality regression

## M4 Personality Lab
- [ ] create 4 strongly differentiated original streamer personas
- [ ] versioned persona selector in config/Studio
- [ ] keep all trials in Test conversation mode
- [ ] build held-out personality + streamer evaluation set
- [ ] score banter, naturalness, initiative, humor, warmth/cuteness, deadpan, repetition, interruption recovery, silence handling, memory callbacks, assistant-isms
- [ ] export blind human-playtest packets
- [ ] choose primary and backup persona before any fine-tuning
- [ ] only then evaluate LoRA/SFT/preference tuning if prompt/retrieval remains insufficient

## M5 Natural full-duplex conversation
- [ ] validate faster-whisper path on 5090
- [ ] microphone abstraction + explicit privacy state
- [ ] VAD and partial transcripts
- [ ] streaming/chunked TTS
- [ ] barge-in/cancellation and unheard-output truncation
- [ ] acoustic/self-echo mitigation
- [ ] voice selector and synthetic voice benchmark
- [ ] voice latency/self-echo/interruption regression tests

## M6 Compelling 3D avatar baseline
- [ ] choose renderer after current ecosystem benchmark
- [ ] acquire/create original or permissively licensed anime-style VRM placeholder
- [ ] preserve renderer-independent semantic contract
- [ ] gaze, blink, breathing, head drift, lip sync, affect, posture
- [ ] retargetable skeleton/animation boundary
- [ ] hot-swappable avatar assets and voice
- [ ] Studio diagnostics for active semantic intent vs final animation

## M7 Human observation and grounded interaction
- [ ] body pose + hands + temporal tracking
- [ ] action/gesture/change detection
- [ ] object and scene-state persistence with expiry/confidence
- [ ] perception-to-cognition relevance policy
- [ ] selected-frame VLM adapter for semantic questions/OCR/ambiguous objects
- [ ] prompt-visible provenance: exactly what was observed and confidence
- [ ] tests for uncertainty, stale-state expiry, privacy, false inference
- [ ] interaction-state abstraction (user approaching, pointing, offering object, waving, sitting/standing, etc.) based on observables

## M8 Reactive/generative motion
- [ ] benchmark ARDY for real-time constrained motion generation
- [ ] benchmark Human-X Interaction / ReMoGen-style reaction generation conditioned on observed human motion
- [ ] benchmark Kimodo for high-quality constrained/offline motion and motion-library synthesis
- [ ] benchmark co-speech gesture approaches where useful
- [ ] define provider-neutral MotionIntent/MotionConstraint/MotionClip contracts
- [ ] retarget generated motion to avatar skeleton/VRM
- [ ] IK, collision, joint-limit, foot-contact and safety validation
- [ ] deterministic/cached gesture fallback if generator misses latency budget
- [ ] synchronize generated motion with AISHA speech and perceived human behavior
- [ ] evaluate reaction latency, appropriateness, jitter, collisions, continuity

## M9 Streamer/audience mode
- [ ] platform-neutral ChatSource and audience-event contracts
- [ ] message ranking/rate limiting and streamer turn scheduler
- [ ] audience memory policy separate from private-user autobiographical memory
- [ ] subs/donations/game/event adapters
- [ ] operator moderation/topic controls/emergency stop
- [ ] validated OBS/scene actions
- [ ] proactive bits and dead-air handling
- [ ] multi-party speaker/reference resolution
- [ ] streamer regression suite

## M10 Tools, games, and virtual world agency
- [ ] safe tool/action registry
- [ ] world-state API and object registry
- [ ] navigation and object interaction
- [ ] action result feedback into cognition
- [ ] validated computer/game integrations where appropriate
- [ ] emergency stop and permission scopes

## M11 Product hardening
- [ ] cross-subsystem end-to-end evals
- [ ] crash recovery and state consistency
- [ ] reproducible installer/update/migration
- [ ] release asset/license cleanup
- [ ] performance profiles
- [ ] observability and session export
- [ ] privacy/safety defaults
- [ ] documentation for replacing LLM, voice, avatar, motion model, and vision model
