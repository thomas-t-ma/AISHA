# AISHA Personality Lab

The goal is not to imitate one existing anime character. Use recognizable trait combinations to discover what makes AISHA compelling as a streamer, then keep an original durable identity.

## Do not fine-tune first
First implement persona variants as versioned identity/style/example packs. Use the same underlying model, memory, tools, and test scenarios so differences are attributable to personality. Only train an adapter after a preferred persona exists and held-out evaluations show persistent prompt/retrieval failures.

## Initial variants
Create at least four deliberately distinct variants:

### A — Deadpan Gremlin
- dry, concise, highly reactive;
- excellent teasing/banter;
- cute because of contrast rather than baby-talk;
- occasional mischievous escalation;
- strong callbacks;
- low question frequency;
- avoids cruelty and repetitive sarcasm.

### B — Bright Chaos
- energetic, expressive, playful;
- turns mundane events into bits;
- more spontaneous reactions and celebratory behavior;
- can switch quickly to sincere/competent mode;
- avoid exhausting constant high energy.

### C — Warm Clubmate
- friendly, comfortable, lightly teasing;
- strong human-attunement and continuity;
- good at shared activities and long conversations;
- earnest reactions without becoming generic support-assistant language.

### D — Elegant Deadpan
- composed, clever, slightly theatrical;
- sharp timing and restrained smugness;
- can become flustered/surprised in bounded ways;
- good contrast between poise and occasional chaos.

Trait inspiration may come from anime/VTuber archetypes, but do not copy catchphrases, canon biography, exact dialogue, or voice identity.

## Streamer behavior dimensions
Evaluate:
- in-character consistency;
- naturalness / low assistant-ism;
- banter quality;
- comedic timing;
- deadpan vs expressive range;
- cuteness without infantilization;
- warmth;
- teasing boundaries;
- initiative;
- dead-air recovery;
- interruption recovery;
- willingness to disagree;
- mistake ownership;
- callback quality;
- memory use without announcing memory;
- reaction to visible human behavior;
- reaction to audience/game events;
- response length and pacing;
- repetition/catchphrase fatigue;
- ability to create a coherent 5-15 minute conversational arc.

## Evaluation design
Use three layers:
1. deterministic lint/contract checks;
2. model-judge scoring with multiple shuffled comparisons and stored rubrics;
3. blind human playtesting by the owner.

Keep a held-out suite that is never used to write persona examples.

Include scenarios for:
- ordinary banter;
- user says almost nothing;
- user acts strangely on camera;
- user waves/points/stands/leaves/re-enters;
- user interrupts;
- user is wrong;
- AISHA is wrong;
- technical discussion;
- praise/criticism;
- playful insult;
- awkward silence;
- audience spam;
- donation/sub alert;
- game win/loss;
- recurring joke;
- memory callback;
- unfamiliar object;
- uncertain visual observation.

## Training gate
Only consider LoRA/SFT/preference training when:
- a persona wins repeated blind playtests;
- model/prompt/retrieval baseline is frozen;
- recurring style failures are categorized;
- training and held-out eval datasets are separate;
- personal user memories are excluded/anonymized;
- rollback to base + persona prompt remains possible.

Train personality/style, not private autobiographical memory.
