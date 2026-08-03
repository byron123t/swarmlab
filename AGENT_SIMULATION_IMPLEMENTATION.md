# Individualized Agent Simulation: Plan and Implementation Specification

Status: active implementation  
Scope: configuration-driven resident cognition, social diffusion, polling, voting, logging, replay, and evaluation  
Compatibility target: existing scenario files continue to load while new fields remain optional

## Implementation status (2026-08-02)

Completed in the first working slice:

- WP1: provider-response diagnostics, final-round persistence ordering, trace manifests, and trace-completeness regression coverage.
- WP2: configuration-driven candidate aliases, syntax-only relevance resolution, raw-text preservation, explicit relevance/mention fields, and independently stanced resident replies.
- WP3: a neutral Luna cognition contract using candidate-specific decision factors, participation motivation, structured actions, visibility validation, and compatibility reduction into the current scalar state.
- WP6: Luna turnout answers now act as bounded evidence by default rather than overriding calibrated turnout draws.
- WP7 foundation: reaction-template diagnostics, a seven-dimension Codex/LLM judge rubric, and anonymized, synthetic-resident judge packets persisted with completed runs.
- Round-zero validation: an explicit, sourced `initial_poll` is recorded only as a read-only comparison benchmark. It cannot alter resident state; with emergent survey mode enabled, initialized resident state comes exclusively from persona responses.
- Emergent initialization: when `initial_persona_survey.enabled` is true, provisional seeded state is never used as candidate preference. Every assigned representative persona must complete a balanced, structured candidate survey before round zero; its members inherit that result and aggregate shares follow their expansion weights. Exact-context caching is allowed, but missing/failed responses abort the run.
- Live topology: each network snapshot now has a state-derived revision, recent observed resident-to-resident transmission edges, recently active nodes, and automatically followed custom-event overlays.
- Budgeted cognition: checkpoints rotate through configurable delegate fractions, rank selected turns by structural consequence/novelty, route high-fidelity turns to the primary model and lower-impact turns to a configured cheap model, fall back safely, and exact-cache only context-identical low-cost decisions.

Still planned rather than complete:

- WP3/WP4: split the compatibility scalar into durable per-candidate appraisals, issue beliefs, confidence, ambivalence, and decaying episodic memories.
- WP5: replace representative-cohort state propagation with independently evaluated residents in full mode and an explicit adaptive fidelity scheduler in budget mode.
- WP6: sampled polling intervals and multi-seed/Monte Carlo win odds rather than point estimates alone.
- WP7: paired counterfactual branches with common random numbers, provider execution of the judge rubric, and dashboard review panels.

Verification for this slice includes deterministic unit and integration tests plus an offline end-to-end run. The qualitative rubric is intentionally suitable for Codex/LLM judgment; its scores are evidence for review, not a substitute for calibration against observed aggregate data.

## 1. Objective

Build a five-day social simulation in which every synthetic resident has an independent life, information environment, memory, political reasoning process, social network, participation likelihood, and final ballot decision.

The simulation must not direct all residents toward a shared epistemic or emotional response. Prompts may define syntax, tool contracts, and observable context, but may not prescribe broad reactions such as treating every allegation as uncertain, checking reporting, or remaining restrained. Reactions must emerge from the resident profile, current activity, memories, relationships, visible messages, source characteristics, and candidate history.

The system is an experimental synthetic model, not a forecast. Outputs must expose uncertainty, seed sensitivity, model coverage, and causal-attribution limitations.

## 2. Problems confirmed in the current implementation

1. The common Luna instruction strongly frames ungrounded material as uncertain. In the audited run, 47 of 48 delegates used uncertainty language and no delegate expressed belief, dismissal, anger, or alarm.
2. Raw custom events are stored with `candidate: null`, `stance: 0`, and `political: false`, even when their literal text names a configured candidate.
3. Replies inherit the raw root's nonpolitical state. They can diffuse through the graph but cannot alter rule-agent candidate evaluations.
4. Representative delegate opinion changes are copied into cohorts without each represented resident receiving the message through the network.
5. A single bipolar opinion value compresses separate candidate evaluations, confidence, undecidedness, issue salience, and participation.
6. Luna's final `will_vote` answer overrides the calibrated turnout model. In the audited run, approximately 12 delegate voters were expected from their probabilities but 43 declared that they would vote.
7. Same-round poll deltas are reported as event impact even when other interventions occurred in that round.
8. Exhaustive artifacts stopped before the final simulation round in the audited run.

## 3. Design constraints

- No locale, candidate, party, demographic composition, turnout target, event category, or reaction wording is hardcoded in Python.
- Raw operator text is preserved byte-for-byte after input trimming. Raw mode never calls Luna to interpret the event.
- Candidate relevance may be derived syntactically from configured names and aliases. Relevance does not imply credibility, direction, or truth.
- Demographic data calibrates population weights and life circumstances. Personality is sampled conditionally and probabilistically; protected traits do not directly impose dialect, ideology, or behavior.
- Every state change must name an encountered stimulus, remembered experience, relationship interaction, or baseline prior.
- Expensive model calls block their round until parsed, validated, and applied.
- Budget and fidelity modes are explicit and visible in reports.
- Social influence travels through exposures and graph edges. Population weights estimate totals but do not teleport opinions.

## 4. Target architecture

```text
Configured event, media, post, or reply
                    |
                    v
          Event relevance resolver
                    |
                    v
          Exposure and attention model
                    |
                    v
       Per-resident context assembler
        /       |        |        \
   profile   current   memory   relationships
              state               + feed
                    |
                    v
        Resident cognition adapter
          (Luna or local policy)
                    |
                    v
        Contract and consistency validator
                    |
                    v
        Independent resident state reducer
                    |
          +---------+----------+
          |                    |
          v                    v
   private memory       public/offline action
                               |
                               v
                    graph diffusion next round
```

### 4.1 Modules

The intended module boundaries are:

- `event_semantics.py`: syntax-only entity matching and configured event metadata.
- `resident_context.py`: compact, deterministic assembly of profile, state, memory, life context, visible messages, and social ties.
- `resident_cognition.py`: provider-neutral tool contract and model adapter.
- `resident_validation.py`: schema, visibility, explanation/action, and direction-consistency checks.
- `resident_state.py`: candidate appraisal, confidence, issue, memory, and participation transitions.
- `diffusion.py`: graph exposure, author stance, relationship trust, repetition, and cascades.
- `polling.py`: weighted sampling, undecided probability, uncertainty intervals, and win-odds ensembles.
- `evaluation.py`: deterministic diagnostics, optional LLM judge, counterfactual comparisons, and run grading.
- `trace.py`: append-only exhaustive artifacts and replay integrity.

Existing files may delegate to these modules incrementally. A large one-shot rewrite is not required.

## 5. Configuration schemas

### 5.1 Candidate configuration

Each candidate supports configured aliases used only for textual relevance matching:

```json
{
  "id": "candidate-a",
  "name": "Candidate A",
  "aliases": ["A", "Mayor A"],
  "incumbent": true,
  "incumbency_years": 8
}
```

### 5.2 Operator-event configuration

```json
{
  "operator_events": {
    "raw_defaults": {
      "source_kind": "town_feed",
      "reach": 0.32,
      "intensity": 0.08,
      "turnout_attention": 0.0
    },
    "candidate_matching": {
      "enabled": true,
      "whole_words": true,
      "case_sensitive": false
    }
  }
}
```

### 5.3 Initial-poll configuration

Round zero must not silently assume an even race. A scenario may supply a survey benchmark:

```json
{
  "initial_poll": {
    "enabled": true,
    "id": "configured-survey-id",
    "population": "likely primary voters in the configured jurisdiction",
    "field_dates": ["2026-07-17", "2026-07-20"],
    "sample_size": 330,
    "margin_of_error": 0.05,
    "weighting": "likely_voters",
    "candidate_shares": {
      "candidate-a": 0.38,
      "candidate-b": 0.51
    },
    "undecided_share": 0.11,
    "source_refs": ["https://example.org/survey-methodology"]
  }
}
```

`weighting` is either `likely_voters` or `all_residents`. Every simulated resident is initialized and evaluated; likely-voter weighting changes only the weights used to report the comparison. The survey never assigns candidate support or changes opinion, confidence, turnout, or reasoning. Target, modeled result, signed disagreement, method, sample size, margin of error, sources, and per-persona synthetic results are logged in `summary.initial_poll`.

`initial_persona_survey` is a different object from `initial_poll`. It is the resident initialization mechanism, not an aggregate target. Its prompt contains no external poll shares. It records both-candidate assessments, preference/uncertainty, participation likelihood, reasons, exact cache provenance, assigned-agent count, and represented weight in `summary.initial_persona_survey`. Incumbency is evaluated inside the persona response and is not applied again as a global shift.

For the Ann Arbor example, the configured benchmark is the July 17–20, 2026 Data for Progress/Lead Locally survey of 330 likely Democratic primary voters: Rabhi 51%, Taylor 38%, and undecided 11%, with a reported ±5 percentage-point margin of error. It is labeled as an external benchmark rather than ground truth.

Raw defaults must not include an epistemic label such as `unverified`. If credibility is absent, it remains `null` for cognition and uses a separately configured neutral diffusion fallback only where a numeric transport probability is required.

### 5.3 Simulation fidelity configuration

```json
{
  "resident_cognition": {
    "mode": "adaptive",
    "model": "configured-model-group",
    "call_when": ["new_salient_stimulus", "reply_received", "final_intent"],
    "max_context_memories": 12,
    "max_visible_messages": 8,
    "validation_retries": 1
  },
  "population_inference": {
    "delegate_updates": "exposure_only",
    "weights_for_estimation_only": true
  }
}
```

Supported cognition modes:

- `full`: every active resident with new input receives an independent model call.
- `adaptive`: model calls occur for salient new input, authored actions, replies received, and final intent; routine life uses the local policy.
- `delegate`: explicit approximation mode. Delegates may estimate aggregate reactions, but may not mutate unexposed residents.
- `local`: no provider calls; structured local policy only.

## 6. Resident data model

### 6.1 Stable profile

The stable profile contains:

- demographics and sampling provenance;
- household roster, children, dependents, pets, and nearby family;
- housing, neighborhood type, costs, tenure, mobility, and accessibility;
- employment, schedule, commute, resources, and time scarcity;
- routine locations and five-day availability;
- issue experiences and practical city priorities;
- media habits, source-specific trust, sharing threshold, and verification tendency;
- conflict style, emotional expressiveness, reactance, social energy, and disagreement tolerance;
- civic history, candidate familiarity, participation history, and incumbency orientation;
- close relationships and group memberships.

### 6.2 Evolving state

The first migration retains `opinion` for dashboard compatibility while introducing:

```json
{
  "candidate_appraisals": {
    "candidate-a": {"utility": 0.15, "confidence": 0.45},
    "candidate-b": {"utility": -0.08, "confidence": 0.31}
  },
  "undecided_probability": 0.38,
  "turnout_probability": 0.22,
  "participation_motivation": 0.30,
  "issue_salience": {"housing": 0.7},
  "source_trust_updates": {},
  "emotional_state": {"arousal": 0.2, "valence": 0.0},
  "current_activity": "household errands",
  "recent_memories": []
}
```

The compatibility opinion is derived from configured candidate utilities, never treated as the sole source of truth.

### 6.3 Episodic memory

Each memory records:

- round and simulated time;
- exact stimulus ID and lineage root;
- author and relationship, if any;
- resident interpretation;
- decision factors produced;
- action taken;
- state before and after;
- persistence and decay class;
- unresolved social question or expected reply.

Memory retrieval ranks recency, personal relevance, unresolved status, emotional salience, and root novelty. Repeated descendants of the same root remain distinguishable from independent corroboration without globally prescribing how the resident must react.

## 7. Cognition contract

The common system instruction is limited to role, observable-context fidelity, tool mechanics, and output validity. It must not tell residents which sources to trust or how a class of events should feel.

The primary non-vote result is:

```json
{
  "noticed": true,
  "interpretation": "first-person interpretation",
  "decision_factors": [
    {
      "candidate": "candidate-a",
      "direction": "negative",
      "importance": 0.62,
      "confidence": 0.35,
      "persistence": "temporary",
      "reason": "resident-specific reason"
    }
  ],
  "belief_updates": [
    {
      "subject": "candidate-a management",
      "direction": "less_confident",
      "strength": 0.4,
      "reason": "resident-specific reason"
    }
  ],
  "participation_motivation": "slightly_increased",
  "primary_action": {
    "type": "reply",
    "target_message_id": "message-id",
    "text": "resident-authored text"
  },
  "private_reasoning": "concise explanation for trace and judge"
}
```

Allowed direction and participation labels are mapped through scenario configuration. The contract provides syntax; it does not require a candidate factor, belief update, emotional response, or public action.

The final-intent contract asks whether the resident currently intends to participate, their present candidate choice, confidence, practical voting plan, and reasons. The turnout model treats that answer as evidence rather than an override.

## 8. State transition rules

Decision factors are reduced independently per resident:

1. Resolve the factor candidate and configured direction.
2. Combine importance, resident susceptibility, stated confidence, personal relevance, source trust, relationship trust, novelty, and persistence.
3. Apply a configurable maximum per-encounter shift.
4. Update the named candidate appraisal without forcing an equal opposite update to every other candidate.
5. Recompute undecided probability from appraisal separation and confidence.
6. Update participation motivation separately.
7. Record the complete calculation in the trace.

The reducer must not add a universal skepticism penalty. Source trust and attack skepticism are individual inputs.

## 9. Event and message semantics

Events and messages store separate concepts:

- `political_relevance`: whether configured candidates or election issues are implicated;
- `candidate_mentions`: syntax-only matched candidate IDs;
- `author_stance`: the author's expressed position, if any;
- `source_credibility`: supplied or configured source property, possibly unknown;
- `perceived_credibility`: resident-specific and stored in memory, never globally copied;
- `claim_status`: optional scenario metadata, not inferred in raw mode;
- `root_id`: lineage and novelty tracking.

A neutral root can produce supportive, hostile, skeptical, credulous, emotional, or irrelevant replies. Each authored descendant receives its author's stance and decision factors. Recipients react to the descendant and its author rather than inheriting a root-wide stance.

## 10. Network diffusion

Each directed edge stores:

- relationship type;
- interaction frequency;
- political-talk frequency;
- general trust;
- issue-specific trust;
- tie strength;
- platform overlap;
- disagreement history.

Exposure probability combines activity window, channel, algorithmic reach, relationship frequency, topic relevance, repetition, message generation, and attention. Opinion changes occur only after an exposure is recorded.

`ask_neighbors` creates an actual message and an unresolved memory. Neighbors can receive it, reply later, and cause the asker to reconsider. Dashboard conversation counters must use these message events.

Delegate weights are used in poll estimation. In `delegate` mode, aggregate estimates must be labeled as inferred and stored separately from resident state. No resident state may change without a corresponding exposure or explicit aggregate-estimation record.

## 11. Polling and voting

### 11.1 Polls

Maintain both:

- latent population state: weighted candidate-choice and turnout probabilities across all residents;
- simulated poll: a configurable sample with design weights, sampling error, undecided handling, and optional house effects.

Win odds use a seeded Monte Carlo ensemble over turnout and preference uncertainty. The dashboard must label latent state and sampled poll distinctly.

### 11.2 Final ballot

Every resident supplies or receives a final participation intent and candidate rationale. The final turnout probability combines:

- baseline participation prior;
- current motivation;
- voting regularity;
- practical plan and availability;
- accumulated civic engagement;
- preference confidence;
- configured election salience.

A seeded draw determines participation. Luna intent is one input and cannot force participation. Conditional on voting, candidate selection uses current appraisals, confidence, temporal weighting, and a small configurable decision-noise term.

## 12. Causal event evaluation

Immediate same-round deltas remain available as descriptive telemetry but are not labeled causal.

For attributable impact, checkpoint immediately before an evaluated event and run paired branches:

- treatment: event is injected;
- control: event is absent;
- common random numbers govern unrelated activity and exposures;
- provider calls use recorded responses in replay evaluation or matched deterministic seeds where supported.

Compare:

- notice and exposure rates;
- decision-factor distributions;
- candidate appraisal and turnout changes;
- posts, replies, depth, and graph communities reached;
- sampled poll and latent-state differences;
- final ballot differences;
- heterogeneous effects by persona, baseline preference, trust, and network community.

## 13. Logging and replay

Every round persists atomically after all blocking work completes. Required artifacts include:

- configuration snapshots and hashes;
- population, personas, networks, and weights;
- every exposure gate and RNG draw;
- exact resident context sent to the model;
- provider status, finish reason, refusal field, raw-content diagnostic, tool call, retry, and latency;
- parsed cognition result and validation outcome;
- state before, proposed transition, applied transition, and state after;
- messages, relationships used, roots, parents, and generations;
- memories and unresolved questions;
- latent metrics, sampled polls, win-odds simulations, and ballots;
- event-treatment and counterfactual IDs;
- round barrier state and completeness counts.

Replay must reconstruct every dashboard round without contacting providers. A final manifest lists expected row counts and hashes; incomplete rounds fail replay validation visibly.

## 14. Evaluation and acceptance criteria

Acceptance combines deterministic checks, statistical checks across seeds, and configurable Codex/LLM judgment. An LLM judge never mutates the simulation and receives anonymized synthetic data only.

### 14.1 Deterministic acceptance

- Raw mode performs zero interpretation calls and preserves operator text.
- A configured candidate alias creates candidate relevance without assigning direction or credibility.
- Every state change has a recorded exposure or baseline source.
- Resident-authored descendants can carry political relevance and author stance independently of the root.
- Replies target visible messages and reach graph neighbors in later rounds.
- No cohort member state changes without exposure in `full` or `adaptive` mode.
- Luna final intent does not override the turnout draw.
- Event reports distinguish descriptive same-round changes from paired causal estimates.
- Trace manifests include all configured rounds, final intent, and ballots.
- Replay performs no provider calls and reproduces stored dashboard states.
- Scenario identifiers can be changed without code changes or Ann Arbor-specific remnants.

### 14.2 Statistical acceptance

Across a configured seed suite:

- weighted demographic margins remain within configured tolerances;
- participation falls within scenario calibration intervals rather than converging on Luna's raw yes rate;
- high-sharing personas author more content on average than private personas without making behavior deterministic;
- relationship trust predicts influence conditional on exposure;
- repeated exposure shows configurable novelty decay;
- stronger appraisal separation reduces undecided probability on average;
- outputs vary across seeds while identical seeds and recorded provider responses replay exactly;
- no single reaction template dominates unrelated personas.

Default diagnostics flag, but do not automatically fail, when more than 20% of reactions share a close semantic template or more than 15% repeat a distinctive opening phrase.

### 14.3 Codex/LLM-judged acceptance

The judge samples stratified resident traces and scores each from 1 to 5 on:

1. Persona fidelity: reaction is plausible for the supplied household, personality, history, and routine.
2. Context grounding: reasoning uses only encountered messages, memories, and relationships.
3. Behavioral naturalness: action or inaction fits the person's activity, platform habits, and conflict style.
4. Distinctiveness: response is not interchangeable with most other sampled residents.
5. Explanation/state consistency: stated reasoning agrees with decision factors and applied changes.
6. Social causality: influence can be followed through real graph contacts and message lineage.
7. Voting coherence: final intent and choice follow from the resident's accumulated state without merely repeating the latest stimulus.

The judge also returns evidence excerpts, failure labels, and suggested repairs. Acceptance requires a configurable mean score, default 4.0, no dimension below 3.5, and manual review of the lowest-scoring traces. Judge model, prompt version, temperature, and raw results are logged.

### 14.4 Scenario-level human/LLM review questions

- Do residents with similar demographics but different personalities react differently?
- Do residents with different demographics but shared experiences sometimes react similarly?
- Are belief, dismissal, indifference, emotional response, private verification, and public discussion all represented when context supports them?
- Are large movements rare but possible for persuadable residents receiving personally salient information?
- Can a message fail because it reaches the wrong community rather than because a global damping constant suppresses it?
- Can influence reverse through counterargument, reactance, or trusted-neighbor correction?
- Does normal life continue around political stimuli?

## 15. Implementation work packages

### WP1: Trace integrity and diagnostics

Files: `dashboard.py`, `llm_society.py`, new `trace.py`, dashboard replay tests.

- Persist after every completed barrier, including final voting.
- Store safe raw-response diagnostics and distinguish refusal, empty response, malformed tool call, and invalid arguments.
- Add trace manifests and round completeness validation.

Exit: a 50-round run contains 51 metric states where round zero is configured, all LLM checkpoints, final votes, all agent states through round 50, and replay hashes.

### WP2: Event relevance and message semantics

Files: new `event_semantics.py`, `dashboard.py`, `simulation.py`, scenario validation.

- Add candidate aliases and syntax-only matching.
- Store political relevance separately from stance and credibility.
- Preserve compatibility fields while migrating dashboard consumers.

Exit: a raw candidate-naming event remains literal, is not provider-interpreted, and can generate independently stanced resident replies.

### WP3: Modular cognition contract

Files: new `resident_cognition.py`, `resident_context.py`, `resident_validation.py`, migration adapter in `llm_society.py`.

- Replace common reaction framing with neutral context composition.
- Add decision factors, participation motivation, and structured action.
- Validate explanation/action/direction consistency and retry once when configured.

Exit: audited reaction samples contain persona-grounded heterogeneity and pass deterministic consistency checks.

### WP4: Independent state and memory

Files: new `resident_state.py`, `simulation.py`, serialization and dashboard details.

- Add per-candidate appraisals and episodic memory.
- Keep derived opinion compatibility during migration.
- Add persistence and decay.

Exit: the dashboard can explain every appraisal, undecided, confidence, and turnout change for an individual resident.

### WP5: Real social influence

Files: new `diffusion.py`, `simulation.py`, graph dashboard.

- Add relationship metadata and message-level author stance.
- Route questions, replies, and reconsideration through edges.
- Remove cohort state teleportation from full/adaptive modes.

Exit: a cascade changes only exposed residents and is replayable edge by edge.

### WP6: Polling and final ballot calibration

Files: new `polling.py`, `simulation.py`, dashboard charts.

- Separate latent state from sampled poll.
- Treat final Luna intent as turnout evidence.
- Produce uncertainty intervals and Monte Carlo odds.

Exit: participation is calibrated to scenario data and cannot be dominated by raw model yes responses.

### WP7: Causal and judged evaluation

Files: new `evaluation.py`, CLI commands, dashboard evaluation panels.

- Implement paired event branches and common-random-number bookkeeping.
- Add local deterministic diagnostics and optional provider-based judge.
- Persist judge evidence and rubric scores.

Exit: each evaluated intervention reports descriptive, causal, heterogeneous, and final-ballot effects with uncertainty and trace links.

## 16. Initial implementation slice

The first code slice will deliver:

1. syntax-only configured candidate relevance for raw events;
2. political relevance and candidate mentions on messages without assigning root stance;
3. resident replies that carry their own stance and can influence exposed neighbors;
4. removal of universal uncertainty framing from the shared Luna instruction;
5. structured response diagnostics for missing tool calls and refusals;
6. regression tests for raw preservation, no interpretation call, relevance, reply semantics, and network effects;
7. final-round trace-persistence regression coverage.

This slice deliberately retains the existing sentiment fields as compatibility fields. The decision-factor and per-candidate-state migration follows in WP3 and WP4 after the event path and trace evidence are trustworthy.
