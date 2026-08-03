# SwarmLab

The active modular resident-cognition and social-influence redesign is specified in
[AGENT_SIMULATION_IMPLEMENTATION.md](AGENT_SIMULATION_IMPLEMENTATION.md). It includes
the migration plan, configuration contracts, deterministic/statistical acceptance
checks, and the optional Codex/LLM resident-trace judging rubric.

SwarmLab is a small, auditable alternative to the expensive part of MiroFish/Aaru-style
population simulation. It compresses weighted demographic records into a sparse synthetic
swarm, injects controlled posts, and measures aggregate opinion movement without making an
LLM call for every agent and round.

This is an experiment engine, not an election forecaster. Census data describes population
structure; it does **not** provide political opinions, persuasion effects, or a license to
predict a named person's behavior.

## What is implemented

- ACS PUMS person-CSV ingestion using `PWGTP` person weights.
- Aggregate composition JSON for places smaller than PUMS geography.
- Probability-proportional-to-size compression into equal-expansion synthetic agents.
- Explicit multiplicative presence adjustments for seasonal or venue-specific scenarios.
- Sparse social networks, local hashed semantic similarity, inspectable sentiment, bounded
  opinion updates, reactance, social posts, and cascades.
- Candidate strategy packages and typed creatives: policy promotion, community material,
  endorsements, testimonials, memes, sourced contrasts/criticism, rebuttals, invitations, and
  event recaps across image and text channels.
- Portable grounding snapshots with dated facts, attributed claims and claim status, short quotes,
  endorsements, places, prior events, and source URLs carried into the feed and audit trail.
- Traceable idea cascades: every repost retains its package, idea, parent, media source, and
  generation; immediate heuristic shifts are summarized by package and asset.
- Weighted round metrics and aggregate cohort reports.
- A dependency-free, JSON-configured two-candidate dashboard covering arbitrary timelines, with pause,
  deterministic replay, intermediate sentiment, and a final synthetic ballot.
- Seventy-two weighted fictional resident archetypes that allocate all 600 agents, with household
  rosters, children, pets, homes, housing costs, work/commute schedules, access needs, shopping,
  named fictional social ties, content-response traits, five-day routines, and normal posts.
- Seeded debates, forums, town halls, and voter-information events with bounded attendance,
  performance uncertainty, turnout attention, and auditable direct and downstream effects.
- An optional 48-person eligible delegate panel with rotating budgeted checkpoints, importance-based
  Luna/GPT-5.4-nano routing, exact-context response caching, explicit weighted representative cohorts,
  logged interpretations, and full-fidelity final delegate ballots.
- Optional GPT Image 2 pre-generation plus multimodal Luna resident-agent reactions inside
  the existing blocking society checkpoints.
- Optional cached GPT Image 2 fictional persona portraits, generated in a standalone resumable
  batch and loaded only into the dashboard presentation layer.
- Seeded, deterministic CLI runs with input hashes and event provenance; dashboard restarts may use
  a logged seed stride so repeated live runs vary while remaining exactly replayable.
- Zero runtime dependencies and zero LLM calls by default.

## Portable scenario configuration

Ann Arbor is an example data package, not a runtime assumption. The simulation and dashboard
read candidate IDs, names, colors, images, axis direction, locale language, neighborhoods,
timeline, population composition, persona allocation, strategy packages, media jobs, voting,
polling, incumbency, and Luna settings from JSON. The opinion model is currently a two-candidate
axis; candidate IDs can be any strings and become the keys in polls, win odds, tool schemas, and
final results.

A scenario can embed its components or split them into files:

```json
{
  "name": "my-local-election",
  "race_file": "race.json",
  "locale_file": "locale.json",
  "persona_catalog": "resident_personas.json",
  "strategy_library": "candidate_strategies.json",
  "component_files": {
    "timeline": "timeline.json",
    "population_adjustments": "seasonal_demographics.json",
    "voting": "voting_model.json",
    "polling": "polling_model.json",
    "media": "media_plan.json",
    "llm_society": "llm_society.json",
    "social_diffusion": "social_diffusion.json",
    "run_variation": "run_variation.json",
    "grounding": "grounding.json",
    "persona_priors": "persona_priors.json",
    "campaign_events": "campaign_events.json"
  }
}
```

`--population` separately selects either an aggregate composition JSON or ACS PUMS CSV.
`race.json` supplies `axis.positive`, `axis.negative`, and the matching `candidates` array.
`locale.json` supplies the place name, region, nearby area, resident label, and weighted or
unweighted neighborhoods. A configured persona catalog may preserve explicit `agent_assignments`;
if the current swarm IDs differ, every agent is reassigned deterministically by demographic fit.
Without `persona_catalog`, SwarmLab generates 50–100 detailed fictional archetypes using
`persona_count`, the configured locale, and optional persona-prior distributions. No place,
candidate, source, strategy type, or event outcome is hardcoded in the runtime.

## Ann Arbor summer example

The provided population starts with the July 2024 QuickFacts population estimate of 122,925.
Age/student segments use 2020-2024 ACS tables B01001 and B14007, then scale to that total.
The remaining supplied traits are independent margins, not a claimed joint distribution.

The summer scenario is intentionally a **counterfactual older-skewed locale**, not an Ann
Arbor citywide estimate. It excludes minors, retains 1% of the baseline 18–24 college segment
as a proxy for undergraduate presence, retains 12% of the 25–34 college segment as a proxy for
graduate/professional presence, and down-weights other younger groups. These age-to-student-level
crosswalks are explicit approximations. With the current assumptions, the modeled present adult
pool is about 50,531 people: 31.5% are 65+, 50.7% are 55+, 68.2% are White, 34.6% are White and
55+, 3.0% are college students, and 0.7% are undergraduates. The deterministic 600-agent panel
realizes those shares as 31.2%, 50.0%, 68.3%, 34.0%, 2.8%, and 0.3%, respectively. Change the
documented factors when better measured summer-presence data becomes available.

```bash
PYTHONPATH=src python3 -m swarmlab.cli inspect-population \
  --population examples/ann_arbor_population.json \
  --scenario examples/ann_arbor_summer_scenario.json \
  --traits age_band student race

PYTHONPATH=src python3 -m swarmlab.cli estimate \
  --scenario examples/ann_arbor_summer_scenario.json

PYTHONPATH=src python3 -m swarmlab.cli run \
  --population examples/ann_arbor_population.json \
  --scenario examples/ann_arbor_summer_scenario.json \
  --output runs/ann-arbor-summer
```

The run writes `summary.json`, `events.jsonl`, `agent-reasoning.jsonl`,
`demographic-audit.json`, `memetic-diffusion.json`, `custom-event-reactions.json`, and both impact reports. Set `log_exposures` to `true` only for small
debug runs; the reason ledgers and aggregate diffusion report remain available without duplicating
every exposure in the event stream.

## Live mayoral dashboard

The dashboard scenario models the August 4, 2026 Democratic mayoral primary between
Christopher Taylor and Yousef Rabhi. Its starting political distribution and message effects
are declared simulation priors—not measured support. Campaign copy, short quotations, records,
and endorsements are scenario inputs linked to the checked-in grounding snapshot; an attributed
claim remains a claim, and disputed or denied material retains that status throughout the run.

```bash
PYTHONPATH=src python3 -m swarmlab.cli dashboard \
  --population examples/ann_arbor_population.json \
  --scenario examples/ann_arbor_mayoral_dashboard.json
```

Open `http://127.0.0.1:8765`. The browser polls a local JSON API while the rule engine advances
through 50 seventy-two-minute active periods: ten periods on each of July 31 through Election Day,
August 4. Candidate cards use the images in `taylor/` and `rabhi/`; the line chart, ordinary-life
and political event stream, threaded resident posts/replies, idea movement, civic-event outcomes,
media state, deep personas, and sentiment update
during the run. Cadence is operation-driven: a round cannot commit until its local swarm work,
scheduled cached stimuli, Luna responses, and tool-result interpretation are terminal. GPT Image
2 generation is never part of a simulation round. The
default four-second `--tick-seconds` value is only a post-commit presentation hold; it never lets
an incomplete round advance. **Pause** stops after the current barrier and **Step once** releases
exactly one completed barrier into the next backend round.

Pausing enables the **Describe a custom event** panel. **Queue raw text** injects the submitted text
literally and makes no interpretation-model call. **Luna + queue** is the explicit opt-in that asks
the configured Luna model for a bounded structured event; both the original description and the
interpretation are logged. Either event enters the next rule-agent round. When the Luna society is
enabled, that round becomes a blocking checkpoint so resident delegates observe the event and can
post, reply, seek information, or take another configured action. Resume and step remain locked only
while an explicitly requested provider operation is outstanding.

Raw text remains candidate-neutral in the rule layer because it has not been interpreted. With
Luna enabled it is still a priority observation for every delegate; their logged sentiment
interpretations update their explicitly assigned representative cohorts, and any posts/replies
they create begin ordinary edge-by-edge diffusion. **Luna + queue** may additionally classify the
event as candidate-relevant and give it a larger configured broadcast reach.

The production dashboard uses a configured hybrid for its non-LLM population: most successful
engagements create short persona-shaped replies and the remainder are explicit reshares without
comment. Raw custom events have a higher configurable reply probability so a broad intervention can
turn into local discussion instead of a wall of copied root text. These rule replies are labeled as
rule-authored approximations; Luna delegates remain the high-fidelity individualized reasoning layer.
Repeated exposure to descendants of the same root is discounted, and Luna cohort
updates propagate only the delegate's newly reported reaction—never its pre-existing ideology.
The Luna panel reports how many feed items actually entered model context and how many model turns
produced public actions. Its `ask_neighbors` action makes source-checking or uncertainty visible as
a real graph reply instead of silently recording every concern as private lookup intent.
Each non-vote Luna turn has two independent channels: an internal/offline primary action and an
optional public reply/share. The latter is enabled by a deterministic per-resident opportunity
sample based on activity, share threshold, recent-post fatigue, priority-event presence, and visible
neighbor content; Luna still selects the exact source and authors the text. Custom events also
schedule a blocking next-round Luna follow-up so newly created posts can receive model-authored
responses after entering neighbors' feeds.
Priority-event and final-vote checkpoints enforce configurable minimum successful-response
fractions. A provider outage is logged as `llm_checkpoint_failed` and stops the run instead of
silently committing a round with zero resident reactions.

The **Resident network and event diffusion** canvas renders resident nodes and a bounded sample of
their actual configured ties. Selecting a custom event overlays direct viewers, lineage viewers,
public actors, Luna reactors, and observed reply/reshare transmission edges. The canvas is included
in new round traces, so its state follows live stepping and recorded replay.

Every committed dashboard round is atomically checkpointed under `runs/dashboard-runs/`. The
`latest.json` pointer identifies the newest run directory. The dashboard's **Recorded execution**
panel lists these bundles and can load any new-format run at its first recorded round, step backward
or forward, or jump with the round slider. Replay is read-only: it loads recorded JSON and copied
media only, never advances the simulation or calls Luna/GPT Image 2.

To open the dashboard for trace review without automatically launching a new simulation:

```bash
PYTHONPATH=src python3 -m swarmlab.cli dashboard \
  --population examples/ann_arbor_population.json \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --replay-only
```

Select a replay bundle in **Recorded execution** and click **Load from first round**. The same server
can still start a fresh simulation later with **New live run**.

Each run is a self-contained forensic bundle:

- `trace/round-NNNN.json.gz`: lossless gzip JSON containing exact dashboard state plus the complete
  mutable simulation state after each committed round; replay reads it directly;
- `agent-states.jsonl`: every agent at every recorded round, while `agents.jsonl` is the latest
  complete agent state;
- `messages.jsonl`, `events.jsonl`, and `metrics.jsonl`: complete message, event, and metric logs;
- `llm-traces.jsonl`: resident model contexts, visible stimulus metadata, selected tools, arguments,
  failures, and explicit custom-event interpretations;
- `operator-events.jsonl`: raw, Luna-interpreted, generated-media, and failed operator actions;
- `round-index.jsonl`: trace filenames, hashes, byte sizes, and per-round record counts;
- `expanded-scenario.json`, `profiles.json`, `demographic-audit.json`, and `inputs/population.*`:
  resolved inputs plus target-versus-realized demographic and persona-allocation statistics;
- `media/` plus `media-manifest.json`: copied candidate and generated-media assets with SHA-256
  hashes;
- `agent-reasoning.jsonl` and `memetic-diffusion.json`: every resident's current primary/secondary
  factors and the graph-level broadcast/reply/reshare lineages;
- `custom-event-reactions.json`: direct and lineage reach, descendant depth, rule and Luna
  reactions, weighted opinion movement, and immediate/three-round poll movement for every queued
  operator event;
- `run.json`, `summary.json`, `strategy-impact.json`, and `candidate-message-impact.json`: manifest,
  latest summary, creative evaluation, and candidate-selectable post/media/reply rankings.

Trace files retain one complete, independently loadable snapshot per round but are gzip-compressed
by default. Legacy raw JSON traces remain replayable. To losslessly compact an existing run root and
repair its hashes, byte counts, indexes, and manifests:

```bash
PYTHONPATH=src ./scripts/compact_logs.py --root runs/dashboard-runs --gzip-level 6
```

Runs created before round-trace logging remain visible in the selector but are marked
non-replayable because their missing intermediate state cannot be reconstructed.

The impact report records each creative's
exposures, engagement, candidate-aligned direct opinion movement, same-round turnout movement among
exposed agents, candidate-weighted mobilization and expected-vote movement, cumulative turnout
association, and contemporaneous poll/win-odds changes. Same-round metrics are explicitly marked as
descriptive because concurrent stimuli, civic events, ordinary activity, and diffusion overlap.
At the completed ballot, `candidate-message-impact.json` ranks top-level posts, media cascades, and
individual replies separately for either candidate. Immediate push is computed from exact
before/after exposure changes to the candidate's modeled poll share. Final push applies the ballot
opinion half-life to those round-specific movements; the report also includes same-round temporal
poll association and the actual terminal choices of exposed agents. These overlap and are not a
causal estimate. The non-dashboard `run` command writes both impact reports alongside its summary
and event log. Dashboard `run.json` also records whether the evaluation used the rule layer or Luna
multimodal delegates and exactly which cached media assets were ready.

Two persona layers are intentionally separate:

- The checked-in [72-archetype resident catalog](examples/ann_arbor_detailed_personas.json) is the
  actual dashboard, rule-agent, and Luna-agent initialization layer. Every one of the 600 agents is
  assigned exactly once to the closest seeded archetype by demographic traits and issue-interest
  similarity. Persona weights and represented headcounts are the sums of their assigned agents;
  the current deterministic allocation ranges from 1 to 30 agents per persona. Distributions have
  95% Wilson intervals across the 600-agent allocation (about ±4.0 points at 50%). Demographic
  fields originate in the adjusted composition; family names, household makeup, pets, homes,
  shopping, friendships, and routines are explicitly fictional deterministic draws.
- The [40-cell audit catalog](examples/ann_arbor_summer_profiles.json) crosses adjusted
  age/student strata with five race groupings. It reports exact scenario shares, represented
  headcounts, expected agent counts, and finite-swarm coverage intervals.

Neither interval includes ACS source error, summer-presence error, joint-distribution error,
invented lifestyle-prior error, political-response error, or turnout error.

The dashboard's demographic audit shows the unadjusted baseline, configured summer target,
realized equal-expansion agents, persona-assigned share, finite-swarm diagnostic, and percentage-
point error for every configured margin. It also shows weighted aggregate household size,
children, housing tenure/type, pets, city preferences, shopping, and media habits. Narrative
archetypes may summarize members with different secondary traits; every Luna context therefore
uses the individual resident record as its authoritative demographics while retaining the
archetype's fictional lifestyle context.

### Incumbent versus change context

Taylor is modeled as the incumbent because the City of Ann Arbor reports that he has served as
mayor since November 2014. Under emergent initialization, incumbent identity and tenure are supplied
to every persona alongside both candidate briefs. Each persona may treat that as experience,
accountability, continuity, desire for change, or irrelevant context. The former standalone
incumbency opinion shift is disabled so incumbency cannot be counted twice. `incumbency_model`
reports `handled_by: initial_persona_survey`, a zero direct shift, and the weighted proportions of
survey responses preferring the incumbent, change, or remaining conditional.

Regenerate both catalogs with:

```bash
PYTHONPATH=src python3 -m swarmlab.cli personas \
  --population examples/ann_arbor_population.json \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --count 72 \
  --output examples/ann_arbor_detailed_personas.json

PYTHONPATH=src python3 -m swarmlab.cli profiles \
  --population examples/ann_arbor_population.json \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --output examples/ann_arbor_summer_profiles.json
```

## Strategies, everyday life, and voting

[The strategy library](examples/ann_arbor_candidate_strategies.json) contains 13 reusable idea
packages—seven Rabhi and six Taylor—and a balanced matrix of 28 scheduled creatives: 14 per
candidate, comprising 16 cached images and 12 configured text stimuli. It includes positive policy
promotion, community biography material, endorsements, composite fictional testimonials,
good-natured memes, four issue-centered attack-position posters, sourced contrasts and record
critiques, rebuttals, event invitations, and recaps. Negative creatives must cite a configured fact, claim, or quotation; endorsements must
cite an endorsement record. [The grounding snapshot](examples/ann_arbor_grounding.json) preserves
the source URLs and the status of attributed, disputed, or denied claims. It is a dated scenario
snapshot, not an assertion that campaign claims were independently verified.

Agents can carry a semantically relevant idea into a new post, friends can encounter it through
the sparse network, and the cascade preserves its generation, creative type, media source, event,
and grounding references. Nonpolitical posts are sampled from each linked deep persona and have
an explicit zero political-opinion effect. During every thirty-six-minute period, all agents receive a
routine activity state from their archetype; active residents may publish a random daily thought,
reply to a neighbor, share an idea, attend a configured civic event, or simply continue their day.
Only sampled activities are logged, keeping the event stream manageable.

`social_diffusion` configures homophily, reciprocal ties, edge strength, reserved intervention feed
slots, broadcast/network reach multipliers, social proof, response rate, and maximum cascade depth.
An intervention receives broad initial availability but still passes an individual attention gate.
Resident replies and reshares then travel only across graph edges. The dashboard shows graph size
and leading lineages; traces retain edge weights, successful viewers, root exposure by round, and
complete parent chains.

Agent-authored content also carries a deterministic `persona_voice_id`. The voice profile uses
each fictional resident's configured posting habit, platform cadence, conflict style, verification
behavior, routines, interests, and personal context. It deliberately does not infer dialect from
age, race, sex, or ethnicity. Rule-agent replies use first-person persona-shaped templates; Luna
receives the same compact communication contract alongside the complete resident profile for every
post, share comment, reply, and media reaction. `messages.jsonl` and round traces retain the author
persona and voice IDs. Configured civic and operator events remain external stimuli and are never
rewritten into a persona voice.

[Campaign events](examples/ann_arbor_campaign_events.json) configure one sourced prior-forum
recap plus a simulated debate, two town halls, and a neutral voter Q&A. Attendance and performance
are deterministic for a given seed but sampled from configured distributions. Their direct
opinion movement is capped, and subsequent sharing and discussion use the ordinary feed model.

Every agent has an initial and current vote probability. It starts from declared age, civic-tie,
and activity priors, then changes with modeled opinion conviction, opinion movement, and feed
exposure. After round 50, a probability draw determines participation; participants choose using
recency-weighted opinion history and confidence. The dashboard and `vote_result.persona_turnout`
report initial/final probabilities and realized action for each persona. A Luna delegate's tool
ballot overrides only its matching synthetic agent. These are heuristic diagnostics, not estimated
Ann Arbor turnout or an election prediction.

Each resident maintains an opinion-reason ledger. Initial persona-survey reasoning,
civic-event attendance, feed exposure, Luna interpretation, and representative-cohort inference
record their before/after movement and provenance. Poll state exposes primary and secondary factors
plus a participation explanation; terminal ballots retain the same fields. Cohort inference is
explicitly labeled as an approximation, not a literal Luna call for every rule agent.

Every round also reports active-agent count, exposures, posts, routine activities, neighbor
conversations, and injected items. Synthetic likely-voter polling weights current preferences by
each agent's vote probability. Candidate win odds use the resulting stochastic margin plus an
explicit four-point model-error term. They are model-conditional diagnostics, not observed polling.
When `initial_poll.enabled` is true, round zero polls every initialized resident and compares that
synthetic result with the configured external survey. The survey is a read-only validation
benchmark: it never changes an agent's opinion, confidence, turnout, ordering, or explanation.
The report includes aggregate disagreement and a result for every assigned persona. The Ann Arbor
example compares against the July 17–20, 2026 survey recorded in the scenario (Rabhi 51%, Taylor
38%, undecided 11%; n=330, reported MOE ±5 points). A model that disagrees remains visibly in
disagreement; it is not shifted until it appears to agree.

The expanded strategy library also creates a symmetric `candidate_briefs` object containing every
configured biography, package, frame, idea, and topic for both candidates. Luna receives both
briefs on every resident turn, regardless of campaign scheduling. Briefs are context only and have
no rule-based mechanical opinion effect; the initial persona survey and later Luna turns interpret
them, while scheduled posts cause subsequent individually attributed changes.

### Emergent round-zero persona survey

The Ann Arbor scenario does not use a random candidate prior. Before round zero, every one of the
72 assigned representative personas receives its complete fictional life context plus the same
two-candidate briefing structure. A blocking structured LiteLLM call returns that persona's
preferred candidate or undecided state, preference strength, confidence, participation likelihood,
primary and secondary reasons, and a separate assessment of each candidate. Candidate ordering is
deterministically rotated across personas to reduce presentation-order effects. Race, sex,
ethnicity, language, and age are explicitly prohibited as political stereotypes; concrete life
circumstances may matter when the persona itself makes them relevant.

Each response initializes every synthetic resident assigned to that persona. Population totals are
then computed from those residents' expansion weights, so the aggregate is the weighted consequence
of persona answers rather than a requested target. The external poll is withheld from survey prompts
and used afterward only as a comparison. Incumbency is supplied as neutral factual context and no
second incumbency shift is added.

Survey responses are cached by an exact hash of the locale, complete cleaned persona, both candidate
briefs, incumbency facts, model/fallback route, namespace, and prompt version. Cache entries are also
validated against their stored input hash and structured response schema before reuse. Each run logs
before/after cache audits, actual model counts, fallback rate, duplicate-reason count, response
confidence/turnout summaries, and explicit quality warnings. One real persona is polled before
concurrent fan-out. With `require_primary_model`, a fallback-model cache row is reported as
structurally valid but ineligible and is repolled. A cache miss is blocking; if the primary canary
or all bounded routes fail, the run aborts before round zero rather than reverting to random preferences. The first Ann
Arbor run therefore needs `LITELLM_API_KEY` even without `--llm-agents`; later identical runs can use
the complete cache without provider access. Run logs preserve `initial-persona-survey.json` with
every response, weight, model, cache key, and rationale.
The temporal dashboard uses an explicitly labeled adaptive candidate-share scale plus a separate
undecided strip so small round-to-round movement remains visible. Before the terminal round, the
ballot card shows a live decided-preference and expected-participation preview; it switches to
realized synthetic participation and choices only after final ballots are resolved.
At the terminal round, all 600 agents produce separate `will_vote` and `candidate_choice` answers;
the full audit is stored in `vote_result.agent_ballots`.

## Optional GPT Image 2 media and Luna resident society

Enable the bounded Luna delegate panel with `--llm-agents`:

```bash
export LITELLM_API_KEY="<your LiteLLM key>"
PYTHONPATH=src python3 -m swarmlab.cli pregen-media \
  --scenario examples/ann_arbor_mayoral_dashboard.json

PYTHONPATH=src python3 -m swarmlab.cli dashboard \
  --population examples/ann_arbor_population.json \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --llm-agents \
  --live-media
```

The same pre-generation command is also available as a dedicated script:

```bash
PYTHONPATH=src ./scripts/pregen_media.py \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --max-attempts 3 \
  --allow-missing
```

Transient 408, 429, and 5xx image failures use bounded exponential-backoff retries; permanent
4xx failures are not retried. `--allow-missing` saves and reports the successful subset instead
of failing the command after retries are exhausted. A later invocation requests only missing
images. Omit `--allow-missing` when a complete cache is mandatory.

The final JSON and cache manifest retain sanitized per-item provider messages, HTTP status,
endpoint, retryability, and attempts. To diagnose or retry one item without launching every
missing image job:

```bash
PYTHONPATH=src ./scripts/pregen_media.py \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --only media-rabhi-housing-policy-image-r1 \
  --max-attempts 3 \
  --allow-missing
```

`--only` preserves the shared cache. Failed entries remain eligible for a later retry; their
`last_failure` is retained for diagnosis but is not treated as a completed artifact.

Image jobs are opt-in. The image backend is configured under `media.generator`: the example uses
the LiteLLM proxy with `azure-nairr-gpt-image-2`, while `"backend": "adjacent_script"` retains
support for `../llm-api/image_gen_gpt_image_2.py`. The separate `pregen-media` entry point calls
only GPT Image 2. It does not call Luna, start the server, or start a simulation. At most three
image jobs run concurrently by default (`media.preflight_concurrency`). One image canary runs
first so credentials or request-schema failures stop before all paid jobs fan out.

Images are stored under `runs/dashboard-media/` with a scenario fingerprint. Re-running a partial
build reuses completed images and requests only missing ones. Media IDs remain stable when only
timeline rounds change, so an exact previously generated creative can be reused from an older
fingerprint and copied into the next cache manifest. Image/text cache entries include a creative
specification fingerprint, so changing a persona fit cannot silently reuse an older generic image.
There are 16 configured image slots,
so a cold build makes at most 16 GPT Image 2 calls. Prompts require a visible `SIMULATED` label;
substantive points come from the configured creative plus its grounding records. Six portrait-led
jobs use project-local candidate reference images through the image-edit endpoint; the remaining
ten use generation, so candidate imagery is optional in other scenarios.

`media.persona_tailoring` optionally assigns every non-event creative a deterministic,
modeled-share-weighted persona fit. GPT Image 2 receives that resident's likely visual treatment and
every generated text variant receives the same communication contract. The content remains labeled
campaign material and does not claim that the persona authored or endorsed it. Set
`author_persona_id` or `target_persona_id` on an individual media item for an explicit assignment;
use `exempt_creative_types` and `exempt_content_kinds` for event or institutional copy. The Ann Arbor
example enables audience-fit targeting and exempts town-hall recaps.

### Optional fictional persona portraits

Persona portraits have their own entry point and never run inside a simulation round. Preview the
resolved profile-grounded prompts without making provider calls, then generate a small trial before
committing to the full configured catalog:

```bash
PYTHONPATH=src ./scripts/pregen_persona_images.py \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --limit 3 \
  --dry-run

PYTHONPATH=src ./scripts/pregen_persona_images.py \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --limit 3 \
  --max-attempts 3

PYTHONPATH=src ./scripts/pregen_persona_images.py \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --max-attempts 3 \
  --concurrency 2 \
  --allow-missing
```

The command uses the scenario's GPT Image 2 backend and model, reads every selected profile from
`persona_catalog`, and includes its synthetic age/life stage, appearance-relevant demographic
fields, work, household, pets, home, routine, social context, and city aesthetic in the prompt.
Each profile deterministically receives one coherent camera treatment drawn from configurable
phone, Sigma 24/85mm, Canon telephoto, sepia, and Autochrome presets. Prompts require an ordinary
fictional adult, natural skin and fabric texture, no known-person resemblance, no stereotypes, no
political material, and no text or watermark.

Generation is bounded, resumable, and separately cached under `runs/persona-portraits/`; completed
profiles are skipped on later invocations. Use `--only <persona-id> ...` for specific profiles,
`--force` after changing prompt settings, or configure `persona_portraits.camera_presets` and
`persona_portraits.defaults` in any scenario JSON. A 72-person cold build can make 72 paid image
calls, so the small trial is recommended.

Load matching cached portraits with:

```bash
PYTHONPATH=src python3 -m swarmlab.cli dashboard \
  --population examples/ann_arbor_population.json \
  --scenario examples/ann_arbor_mayoral_dashboard.json \
  --persona-images
```

Alternatively set `persona_portraits.load_in_dashboard` to `true`. Portraits are attached only
after the behavioral simulation has copied its persona data, so they never enter rule-agent or
Luna inputs and cannot change sentiment, communication, turnout, or ballots. New replay bundles
copy loaded portraits into their own media directory.

The dashboard remains cache-only during ordinary rounds. `--live-media` adds one explicit exception:
while the run is fully paused after a committed round, the operator composer offers **Generate image
+ queue**. The raw operator description goes directly into the GPT Image 2 prompt without Luna
preprocessing. The dashboard stays paused and disables Resume/Step until generation succeeds or reaches
a terminal failure after bounded retries. A successful artifact is attached to the next-round feed,
registered with the Luna society, and logged in the run artifacts. The next round blocks on an
immediate Luna checkpoint, so delegates inspect the actual pixels and their interpreted actions and
sentiment changes are applied before the round is published. The adjacent **Queue raw text** button
is provider-free; **Luna + queue** is the only text-event action that requests preprocessing. Omit
`--live-media` to prevent all dashboard-triggered image calls.

At each configured resident checkpoint, images scheduled since the previous checkpoint are distributed
across the sampled resident delegates. Each routed call receives one actual image together with that
agent's full fictional persona, current activity, turnout state, neighbors, and feed. The agent then
uses one required tool: post a local update, share or reply to a feed item, discuss an issue, seek
information, attend an activity or civic event, take no action, or cast a final vote.

The Ann Arbor scenario has 48 eligible representative delegates. Normal media checkpoints rotate
through 24 of them; routine checkpoints use roughly one third; priority custom events restore all
48; and the final ballot retains all 48. Within each checkpoint, consequence and novelty scores use
only structural signals—priority status, new media, visible political/reply content, public-action
opportunity, and resident persuadability. The most important turns use Luna, while lower-impact turns
route to `gpt-5-nano`. Before round one, a required-tool canary validates both configured model
aliases; failure stops the run with the exact HTTP, transport, or response diagnostic. A later
low-model failure retries through Luna, and if both fail the trace retains and counts both attempts. Delegates not selected
for a checkpoint remain active in the rule/network simulation; they are logged as rule-approximated
rather than silently counted as LLM observations.

Low-cost decisions may use the persistent `runs/llm-response-cache` cache. A hit requires an exact
hash match over model, full synthetic resident context, state, visible feed and message IDs, action
policy, final-vote flag, and media signature. Responses are never shared merely because two personas
look similar, high-importance responses are not cached by default, and the configured cache stops
adding entries at its `max_entries` bound. `swarmlab estimate` reports
the configured high/low call split before cache hits.

Each social tool call returns resident interpretation, decision factors, participation motivation,
and its action. The bounded update is recomputed into the same round's poll and turnout metrics before
publication. Each checkpoint remains a blocking fan-out/fan-in barrier.
All responses must finish or reach their timeout, and all successful actions are interpreted before
the round commits. Media-aware posts retain the image ID, strategy package, ideas, agent persona,
and opinion change; they enter the same social network and sentiment path as rule-agent posts.
This makes Luna interpretation part of resident behavior rather than a precomputed global label.

`SWARMLAB_LITELLM_BASE_URL` overrides the scenario proxy URL, and
`SWARMLAB_LITELLM_LOW_MODEL` can replace the configured cheap route without editing the scenario.
SwarmLab deliberately does not
import credentials from the adjacent helper scripts or serialize keys into state, events, or
generated files. Pre-generation and `--live-media` are both explicit opt-ins to paid image calls.

Run the tests with the system Python:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Why this is cheaper

MiroFish builds a document/knowledge-graph world and runs social agents through OASIS. OASIS's
published token reference reports 335,600 input tokens and 16,750 output tokens for only 100
agents at one fully active step. SwarmLab's 600-agent rule layer uses no tokens. The optional routed
layer rotates through a subset of 48 eligible delegates, reserves Luna for consequential contexts,
sends lower-impact turns to GPT-5.4 nano, and reuses only exact-context cached decisions. GPT Image 2
artifacts are built once, and image viewing is folded into those already-budgeted resident calls
rather than adding a separate vision/text generation pipeline.

A practical progression is:

1. Calibrate population margins and seasonal presence with observed local data.
2. Fit initial opinions and response coefficients from surveys, message tests, or prior outcomes.
3. Run control/treatment seeds and validate on held-out outcomes.
4. Compare rule-only and bounded-delegate runs before increasing the LLM sample.
5. Distill those sampled responses into the local response model and re-run cheaply.

We can reproduce much of MiroFish's simulation workflow cheaply. We cannot honestly reproduce
Aaru's claimed predictive fidelity without its licensed behavioral data, historical outcome
training, and validation program. Aaru itself emphasizes joint trait modeling and held-out
outcome validation; those are the expensive, scientifically important pieces.

## Data and modeling boundaries

- [Census QuickFacts for Ann Arbor](https://www.census.gov/quickfacts/fact/table/annarborcitymichigan/HSG860224)
  supplies the stated population and demographic/housing facts.
- [ACS PUMS documentation](https://www.census.gov/programs-surveys/acs/microdata/documentation.html)
  explains why person estimates require `PWGTP` and uncertainty requires replicate weights.
- [Census residence rules](https://www.census.gov/programs-surveys/decennial-census/decade/2020/about/residence-rule.html)
  mean resident counts are not real-time physical-presence counts.
- [U-M's 2026 calendar](https://ro.umich.edu/faculty-staff/curriculum) shows summer classes run
  from June 30 through August 17, so a literal zero-student assumption is not supported.
- [Pew's 2025 platform table](https://www.pewresearch.org/internet/fact-sheet/social-media/)
  supports Facebook as a broad adult channel relative to Instagram for ages 30+, but these are
  national “ever use” rates—not Ann Arbor reach, daily activity, or persuasion rates.
- [MiroFish](https://github.com/666ghj/MiroFish) is AGPL-3.0 and uses
  [OASIS](https://github.com/camel-ai/oasis), whose code is Apache-2.0. This repo is a clean,
  dependency-free implementation and does not copy MiroFish code.
- [Aaru's methodology page](https://aaru.com/simulation) is the right benchmark for population
  joints, training, and validation, not a source of reproducible proprietary internals.
- [Ann Arbor's 2026 candidate list](https://content.civicplus.com/api/assets/d0d9695f-a1d8-44d7-a105-a14f0b85b180)
  lists Taylor and Rabhi for the August 4 Democratic mayoral primary.
- [OpenAI's GPT Image 2 model page](https://developers.openai.com/api/docs/models/gpt-image-2)
  documents the generation/edit endpoints used by the adjacent helper.

Keep outputs synthetic and aggregate. Do not connect cohort results to individual identities,
ad-delivery lists, or automated political targeting. For consequential claims, pre-register the
outcome, preserve a control, report uncertainty, and validate against observations outside the
training data.
