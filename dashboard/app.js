const ui = {
  state: null,
  profiles: null,
  profileFetchPending: false,
  filters: { age: "", race: "" },
  openProfileIds: new Set(),
  customEventPending: false,
  customMediaPending: false,
  impactCandidate: null,
  impactMode: "immediate",
  recordedRuns: [],
  runsFetchPending: false,
  networkEventId: null,
  networkEventPinned: false,
  networkOptionKey: null,
  networkRenderKey: null,
  networkHitNodes: [],
  toastTimer: null,
};

const $ = (id) => document.getElementById(id);
const pct = (value, digits = 1) => `${((Number(value) || 0) * 100).toFixed(digits)}%`;
const number = (value) => Math.round(Number(value) || 0).toLocaleString();
const clean = (value) => String(value ?? "").replaceAll("_", " ");
const escapeHtml = (value) => String(value ?? "")
  .replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;")
  .replaceAll("'", "&#039;");
const safeUrl = (value) => {
  try {
    const url = new URL(String(value));
    return ["http:", "https:"].includes(url.protocol) ? url.href : "#";
  } catch (_error) {
    return "#";
  }
};

function groundingMarkup(rows = []) {
  if (!rows.length) return '<span class="source-pill synthetic-source">configured synthetic input</span>';
  return rows.slice(0, 3).map((row) => {
    const source = row.sources?.[0];
    const status = row.status ? ` · ${clean(row.status)}` : "";
    const label = `${row.kind || "source"}${status}`;
    return source
      ? `<a class="source-pill" href="${escapeHtml(safeUrl(source.url))}" target="_blank" rel="noreferrer" title="${escapeHtml(row.text || row.label || "")}">${escapeHtml(label)}</a>`
      : `<span class="source-pill" title="${escapeHtml(row.text || row.label || "")}">${escapeHtml(label)}</span>`;
  }).join("");
}

function toast(message) {
  const node = $("toast");
  node.textContent = message;
  node.classList.add("visible");
  clearTimeout(ui.toastTimer);
  ui.toastTimer = setTimeout(() => node.classList.remove("visible"), 3200);
}

function currentMetric(state) {
  const rounds = state?.summary?.rounds || [];
  return rounds.length ? rounds[rounds.length - 1] : null;
}

function simulationClock(state, roundNumber) {
  const timeline = state?.scenario?.timeline || {};
  const roundsPerDay = Number(timeline.rounds_per_day || 6);
  const duration = Number(timeline.round_duration_hours || 2);
  const startHour = Number(timeline.day_start_hour || 8);
  const normalized = Math.max(1, Number(roundNumber || 1)) - 1;
  const dayIndex = Math.min((timeline.days || []).length - 1, Math.floor(normalized / roundsPerDay));
  const slot = normalized % roundsPerDay;
  const totalMinutes = Math.round((startHour + slot * duration) * 60);
  const hour = Math.floor(totalMinutes / 60) % 24;
  const minute = totalMinutes % 60;
  const day = timeline.days?.[Math.max(0, dayIndex)] || { day: dayIndex + 1, label: `Day ${dayIndex + 1}` };
  const suffix = hour >= 12 ? "PM" : "AM";
  const displayHour = hour % 12 || 12;
  return { day: day.day || dayIndex + 1, label: day.label || `Day ${dayIndex + 1}`, time: `${displayHour}:${String(minute).padStart(2, "0")} ${suffix}` };
}

function raceConfig(state) {
  const race = state?.scenario?.race || {};
  const candidates = race.candidates || [];
  const axis = race.axis || { positive: "positive", negative: "negative" };
  return {
    race,
    positive: candidates.find((candidate) => candidate.id === axis.positive) || candidates[0] || { id: axis.positive, name: "Positive candidate" },
    negative: candidates.find((candidate) => candidate.id === axis.negative) || candidates[1] || { id: axis.negative, name: "Negative candidate" },
  };
}

function candidateAxisClass(state, candidateId) {
  const { positive, negative } = raceConfig(state);
  if (candidateId === positive.id) return "positive";
  if (candidateId === negative.id) return "negative";
  return "";
}

function renderStatus(state) {
  const metric = currentMetric(state);
  const round = metric?.round ?? 0;
  const rounds = Number(state.scenario?.rounds || 0);
  const status = state.replay?.active ? "replay" : state.paused ? "paused" : state.status;
  const clock = simulationClock(state, round);
  const barrier = state.round_barrier || {};
  const phase = clean(barrier.phase || "idle");
  const pendingMedia = barrier.pending?.media_items?.length || 0;
  const pendingCalls = Number(barrier.pending?.llm_calls || 0);
  const pendingInterpretations = Number(barrier.pending?.interpretations || 0);
  const chip = $("status-chip");
  chip.className = `status-chip ${escapeHtml(status)}`;
  chip.querySelector("span").textContent = status.charAt(0).toUpperCase() + status.slice(1);
  $("round-label").textContent = `${clock.label} · ${clock.time}`;
  $("progress-copy").textContent = `Day ${clock.day} · round ${round} / ${rounds}`;
  const pending = [];
  if (pendingMedia) pending.push(`${pendingMedia} media`);
  if (pendingCalls) pending.push(`${pendingCalls} Luna responses`);
  if (pendingInterpretations) pending.push(`${pendingInterpretations} interpretations`);
  $("barrier-copy").textContent = `Barrier · ${phase}${pending.length ? ` · waiting on ${pending.join(", ")}` : ""}`;
  $("progress-bar").style.width = `${rounds ? Math.min(100, round / rounds * 100) : 0}%`;
  $("pause-button").textContent = state.replay?.active ? "Replay loaded" : state.paused ? "Resume" : "Pause";
  const operatorPending = state.custom_event?.status === "interpreting"
    || ["interpreting", "generating"].includes(state.live_media?.status);
  $("pause-button").disabled = !["running", "paused"].includes(state.status) || operatorPending;
  $("step-button").disabled = !["running", "paused"].includes(state.status) || operatorPending;
  $("replay-button").disabled = ["running", "paused"].includes(state.status);
  $("updated-at").textContent = state.updated_at
    ? `Updated ${new Date(state.updated_at).toLocaleTimeString()}`
    : "Not yet updated";
  if (state.error) toast(state.error);
}

function renderRace(state) {
  const metric = currentMetric(state);
  const { race, positive, negative } = raceConfig(state);
  const positiveName = positive.short_name || positive.name || "Positive candidate";
  const negativeName = negative.short_name || negative.name || "Negative candidate";
  document.title = `${race.title || "Configured Race"} · SwarmLab`;
  $("scenario-room").textContent = `${race.jurisdiction || state.scenario?.locale?.name || "Configured"} scenario room`;
  document.documentElement.style.setProperty("--positive", positive.color || "#e2673f");
  document.documentElement.style.setProperty("--negative", negative.color || "#236e78");
  $("race-title").textContent = race.title || "Configured two-candidate race";
  $("represented-population").textContent = number(state.summary?.represented_population);
  $("agent-count").textContent = number(state.summary?.simulated_agents);
  $("positive-name").textContent = positive.name || positiveName;
  $("negative-name").textContent = negative.name || negativeName;
  $("positive-short").textContent = positiveName;
  $("negative-short").textContent = negativeName;
  $("positive-odds-name").textContent = positiveName;
  $("negative-odds-name").textContent = negativeName;
  $("positive-legend").textContent = positiveName;
  $("negative-legend").textContent = negativeName;
  $("vote-positive-name").textContent = positiveName;
  $("vote-negative-name").textContent = negativeName;
  if (positive.image) {
    $("positive-image").src = positive.image;
    $("positive-image").alt = `${positive.name} candidate photograph`;
  }
  if (negative.image) {
    $("negative-image").src = negative.image;
    $("negative-image").alt = `${negative.name} candidate photograph`;
  }

  const positiveShare = metric?.candidate_poll_shares?.[positive.id] ?? metric?.favorable_share ?? 0;
  const negativeShare = metric?.candidate_poll_shares?.[negative.id] ?? metric?.unfavorable_share ?? 0;
  const undecidedShare = metric?.poll_undecided_share ?? metric?.undecided_share ?? 1;
  $("positive-share").textContent = pct(positiveShare, 2);
  $("negative-share").textContent = pct(negativeShare, 2);
  $("undecided-share").textContent = pct(undecidedShare, 2);
  $("positive-bar").style.width = pct(positiveShare, 3);
  $("undecided-bar").style.width = pct(undecidedShare, 3);
  $("negative-bar").style.width = pct(negativeShare, 3);
  $("mean-opinion").textContent = metric ? metric.mean_opinion.toFixed(3) : "—";
  $("polarization").textContent = metric ? metric.polarization.toFixed(3) : "—";
  $("turnout-probability").textContent = metric ? pct(metric.mean_turnout_probability) : "—";
  $("exposures").textContent = number(metric?.exposures);
  $("positive-win-odds").textContent = metric ? pct(metric.candidate_win_probabilities?.[positive.id], 2) : "—";
  $("negative-win-odds").textContent = metric ? pct(metric.candidate_win_probabilities?.[negative.id], 2) : "—";
  const incumbency = state.summary?.incumbency_model;
  const initialPoll = state.summary?.initial_poll;
  const personaSurvey = state.summary?.initial_persona_survey;
  const weightedPersonaPoll = personaSurvey?.weighted_persona_poll?.preference_shares || {};
  const surveyQuality = personaSurvey?.quality_audit || {};
  const surveyModels = Object.entries(surveyQuality.model_counts || {})
    .map(([model, count]) => `${clean(model)} × ${number(count)}`)
    .join(", ") || clean(personaSurvey?.model);
  const surveyCache = personaSurvey?.cache_audit_before || {};
  const surveyAudit = personaSurvey?.applied_to_agents
    ? ` Models actually used: ${surveyModels}. Exact-context cache hits before polling: ${number(surveyCache.exact_context_hits)}/${number(surveyCache.expected_contexts)}.`
    : "";
  const surveyPrefix = personaSurvey?.applied_to_agents
    ? `Emergent initialization: ${number(personaSurvey.completed_personas)} representative personas independently evaluated both candidates; their ${number(personaSurvey.simulated_residents_initialized)} assigned residents were aggregated with population weights (${positiveName} ${pct(weightedPersonaPoll[positive.id], 1)}, ${negativeName} ${pct(weightedPersonaPoll[negative.id], 1)}, undecided ${pct(weightedPersonaPoll.undecided, 1)} before likely-voter weighting). No random candidate prior, external-poll shift, or separate incumbency shift was applied.${surveyAudit} `
    : "";
  if (initialPoll?.enabled) {
    const target = initialPoll.target || {};
    const modeled = initialPoll.modeled || {};
    const sample = initialPoll.sample_size ? ` · n=${number(initialPoll.sample_size)}` : "";
    const margin = initialPoll.margin_of_error != null ? ` · MOE ${pct(initialPoll.margin_of_error, 0)}` : "";
    $("initial-poll-note").textContent = `${surveyPrefix}External benchmark only—never applied to agents. Synthetic result: ${positiveName} ${pct(modeled.candidate_shares?.[positive.id], 1)}, ${negativeName} ${pct(modeled.candidate_shares?.[negative.id], 1)}, undecided ${pct(modeled.undecided_share, 1)}. Comparison benchmark: ${positiveName} ${pct(target.candidate_shares?.[positive.id], 1)}, ${negativeName} ${pct(target.candidate_shares?.[negative.id], 1)}, undecided ${pct(target.undecided_share, 1)}${sample}${margin}.`;
  } else {
    $("initial-poll-note").textContent = `${surveyPrefix}No external polling benchmark is configured.`;
  }
  const incumbent = [positive, negative].find((candidate) => candidate.id === incumbency?.incumbent_candidate);
  $("incumbency-note").textContent = incumbency?.enabled
    ? incumbency.handled_by === "initial_persona_survey"
      ? `Incumbency was included as neutral candidate context inside each persona survey; no separate incumbent opinion shift was added. ${pct(incumbency.orientation_shares?.incumbent_preferring)} selected the incumbent and ${pct(incumbency.orientation_shares?.change_preferring)} selected change.`
      : `Incumbency prior for ${incumbent?.short_name || incumbent?.name || incumbency.incumbent_candidate}: positive-axis shift ${Number(incumbency.weighted_mean_opinion_shift || 0) >= 0 ? "+" : ""}${Number(incumbency.weighted_mean_opinion_shift || 0).toFixed(3)} · ${pct(incumbency.orientation_shares?.incumbent_preferring)} incumbent-preferring · ${pct(incumbency.orientation_shares?.change_preferring)} change-preferring.`
    : "No incumbency prior is enabled.";
}

function chartPath(values, x, y) {
  return values.map((value, index) => `${index ? "L" : "M"} ${x(index).toFixed(1)} ${y(value).toFixed(1)}`).join(" ");
}

function adaptiveDomain(values, minimumSpan, paddingRatio = 0.25) {
  const finite = values.map(Number).filter(Number.isFinite);
  if (!finite.length) return [0, 1];
  const minimum = Math.min(...finite);
  const maximum = Math.max(...finite);
  const rawSpan = Math.max(minimumSpan, maximum - minimum);
  const center = (minimum + maximum) / 2;
  let low = Math.max(0, center - rawSpan * (0.5 + paddingRatio));
  let high = Math.min(1, center + rawSpan * (0.5 + paddingRatio));
  if (high - low < minimumSpan) {
    low = Math.max(0, high - minimumSpan);
    high = Math.min(1, low + minimumSpan);
  }
  return [low, high];
}

function renderChart(state) {
  const rounds = state.summary?.rounds || [];
  const { positive, negative } = raceConfig(state);
  if (!rounds.length) {
    $("chart").innerHTML = '<p class="empty">Waiting for round zero…</p>';
    return;
  }
  const width = 900;
  const height = 340;
  const left = 45;
  const right = 16;
  const top = 12;
  const mainBottom = 235;
  const undecidedTop = 264;
  const undecidedBottom = 309;
  const plotWidth = width - left - right;
  const maxRound = Math.max(1, Number(state.scenario?.rounds || rounds[rounds.length - 1].round));
  const xValue = (roundNumber) => left + roundNumber / maxRound * plotWidth;
  const x = (index) => xValue(rounds[index].round);
  const positiveValues = rounds.map((round) => Number(round.candidate_poll_shares?.[positive.id] || 0));
  const negativeValues = rounds.map((round) => Number(round.candidate_poll_shares?.[negative.id] || 0));
  const undecidedValues = rounds.map((round) => Number(round.poll_undecided_share || 0));
  const [candidateLow, candidateHigh] = adaptiveDomain(
    [...positiveValues, ...negativeValues],
    0.025,
  );
  const [undecidedLow, undecidedHigh] = adaptiveDomain(undecidedValues, 0.015);
  const candidateY = (value) => mainBottom - (value - candidateLow) / (candidateHigh - candidateLow) * (mainBottom - top);
  const undecidedY = (value) => undecidedBottom - (value - undecidedLow) / (undecidedHigh - undecidedLow) * (undecidedBottom - undecidedTop);
  const candidateTicks = Array.from({ length: 5 }, (_, index) => candidateLow + (candidateHigh - candidateLow) * index / 4);
  const grid = candidateTicks.map((value) => `
    <line class="chart-grid" x1="${left}" y1="${candidateY(value)}" x2="${width - right}" y2="${candidateY(value)}"></line>
    <text x="${left - 9}" y="${candidateY(value) + 3}" text-anchor="end">${pct(value, 1)}</text>
  `).join("");
  const xLabels = Array.from(new Set([0, Math.floor(maxRound / 2), maxRound])).map((value) => `
    <text x="${xValue(value)}" y="${height - 8}" text-anchor="middle">Round ${value}</text>
  `).join("");
  const candidateLines = [
    { values: positiveValues, color: positive.color || "#e2673f" },
    { values: negativeValues, color: negative.color || "#236e78" },
  ].map((item) => {
    const lastIndex = item.values.length - 1;
    return `
      <path class="chart-line" stroke="${item.color}" d="${chartPath(item.values, x, candidateY)}"></path>
      <circle class="chart-point" fill="${item.color}" cx="${x(lastIndex)}" cy="${candidateY(item.values[lastIndex])}" r="5"></circle>
    `;
  }).join("");
  const lastIndex = undecidedValues.length - 1;
  const undecidedStrip = `
    <rect class="chart-undecided-bg" x="${left}" y="${undecidedTop}" width="${plotWidth}" height="${undecidedBottom - undecidedTop}" rx="8"></rect>
    <path class="chart-undecided-line" d="${chartPath(undecidedValues, x, undecidedY)}"></path>
    <circle class="chart-point" fill="#d6c89f" cx="${x(lastIndex)}" cy="${undecidedY(undecidedValues[lastIndex])}" r="5"></circle>
    <text x="${left + 8}" y="${undecidedTop + 14}">Undecided · ${pct(undecidedValues[lastIndex], 2)}</text>
  `;
  $("chart").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Synthetic likely-voter candidate shares and undecided movement by round">${grid}${candidateLines}${undecidedStrip}${xLabels}</svg>`;
  $("chart-note").textContent = `Round ${rounds[lastIndex].round} committed · candidate panel uses an adaptive ${pct(candidateLow, 1)}–${pct(candidateHigh, 1)} scale; undecided is shown in its own adaptive strip.`;
}

function renderEvents(state) {
  const events = (state.events || []).slice().reverse().slice(0, 12);
  const metric = currentMetric(state) || {};
  $("event-count").textContent = `${number(state.summary?.event_counts?.agent_posts)} posts · ${number(state.summary?.event_counts?.neighbor_conversations)} replies`;
  $("step-active").textContent = number(metric.active_agents);
  $("step-exposures").textContent = number(metric.exposures);
  $("step-posts").textContent = number(metric.agent_posts);
  $("step-activities").textContent = number(metric.daily_activities);
  $("step-replies").textContent = number(metric.neighbor_conversations);
  $("step-injections").textContent = number(metric.injections);
  if (!events.length) {
    $("event-list").innerHTML = '<li class="empty">Waiting for the swarm…</li>';
    return;
  }
  $("event-list").innerHTML = events.map((event) => {
    const candidateClass = candidateAxisClass(state, event.candidate);
    let title = "Synthetic agent post";
    let detail = `${event.author || event.agent_id || "agent"}`;
    if (event.event === "injection") {
      title = event.strategy_package ? `Strategy seed · ${clean(event.strategy_package)}` : `Injected ${clean(event.label)}`;
      detail = `${event.candidate ? `${clean(event.candidate)} · ` : ""}reach ${pct(event.reach)}`;
    } else if (event.event === "routine_post") {
      title = "Daily-life post";
      detail = event.text || event.author;
    } else if (event.event === "daily_activity") {
      title = "Going about the day";
      detail = event.activity || event.agent_id;
    } else if (event.event === "civic_event") {
      title = `${event.simulated ? "Simulated" : "Sourced"} ${clean(event.event_type)}`;
      detail = `${event.title} · ${number(event.attendance_count)} attending agents`;
    } else if (event.event === "stimulus_barrier_complete") {
      title = "Stimulus barrier complete";
      detail = `${event.media?.length || 0} media items terminal`;
    } else if (event.event === "llm_checkpoint_complete") {
      title = "Luna checkpoint committed";
      detail = `${event.completed_calls || 0} responses · ${event.interpreted_actions || 0} interpreted`;
    } else if (event.event === "round_barrier_complete") {
      title = "Round committed";
      detail = `all operations terminal · axis Δ ${Number(event.mean_opinion_change || 0).toFixed(4)}`;
    } else if (event.event === "llm_action") {
      title = `Luna tool · ${clean(event.action)}`;
      detail = event.strategy_package || event.candidate || event.agent_id;
    } else if (event.event === "llm_vote") {
      title = `Luna ballot · ${clean(event.choice)}`;
      detail = event.agent_id;
    } else if (event.event === "custom_event_queued") {
      title = event.interpretation_mode === "raw"
        ? "Raw operator event queued"
        : "Operator event queued through Luna";
      detail = `${event.custom_event_id} · enters round ${event.target_round}`;
    } else if (event.event === "live_media_queued") {
      title = "Operator media generated and queued";
      detail = `${event.media_id} · ${event.image_model} · enters round ${event.target_round}`;
    } else if (event.event === "live_media_failed") {
      title = "Operator media generation failed";
      detail = `${event.media_id} · ${event.error}`;
    } else if (event.strategy_package) {
      title = `Idea carried · generation ${event.generation}`;
      detail = event.idea_ids?.[0] || event.strategy_package;
    } else if (event.reply_to_agent) {
      title = "Neighbor conversation";
      detail = `${event.author} replied to ${event.reply_to_agent}`;
    }
    return `<li class="${candidateClass}"><strong>${escapeHtml(title)}</strong><span>Round ${event.round} · ${escapeHtml(detail)}</span></li>`;
  }).join("");
}

function renderSocialFeed(state) {
  const feed = state.summary?.social_feed || {};
  const rows = feed.messages || [];
  $("feed-count").textContent = `${number(feed.total_messages || rows.length)} messages`;
  if (!rows.length) {
    $("social-feed").innerHTML = '<p class="empty">Resident posts appear after the first committed round.</p>';
    return;
  }
  const byId = new Map(rows.map((row) => [row.message_id, row]));
  const children = new Map();
  rows.forEach((row) => {
    if (!row.parent_id || !byId.has(row.parent_id)) return;
    const list = children.get(row.parent_id) || [];
    list.push(row);
    children.set(row.parent_id, list);
  });
  const roots = rows
    .filter((row) => !row.parent_id || !byId.has(row.parent_id))
    .sort((a, b) => Number(b.round) - Number(a.round) || String(b.message_id).localeCompare(String(a.message_id)))
    .slice(0, 45);
  function messageMarkup(row, depth = 0) {
    const replies = [...(children.get(row.message_id) || [])]
      .sort((a, b) => Number(a.round) - Number(b.round))
      .slice(-10);
    const kind = clean(row.content_kind || (row.political ? "political post" : "daily life"));
    const badges = [
      `<span class="feed-badge">${escapeHtml(kind)}</span>`,
      row.llm_generated ? '<span class="feed-badge">Luna</span>' : "",
      row.persona_voice_id ? '<span class="feed-badge">persona voice</span>' : "",
      row.target_persona_label ? `<span class="feed-badge">fit: ${escapeHtml(row.target_persona_label)}</span>` : "",
      row.media_id ? '<span class="feed-badge">media</span>' : "",
      Number(row.generation || 0) ? `<span class="feed-badge">cascade depth ${number(row.generation)}</span>` : "",
      row.diffusion_kind && row.diffusion_kind !== "original" ? `<span class="feed-badge">${escapeHtml(clean(row.diffusion_kind))}</span>` : "",
      Number(row.reply_count || 0) ? `<span class="feed-badge">${number(row.reply_count)} replies</span>` : "",
      Number(row.engagement_weight || 0) ? `<span class="feed-badge">${number(row.engagement_weight)} engagement weight</span>` : "",
    ].filter(Boolean).join("");
    const media = row.media_url
      ? `<img class="feed-media" src="${escapeHtml(row.media_url)}" alt="Synthetic media attached to this feed item" />`
      : "";
    const body = row.diffusion_kind === "reshare"
      ? '<p><em>Shared this item without adding a public comment.</em></p>'
      : `<p>${escapeHtml(row.text || "")}</p>`;
    const nested = depth < 4 && replies.length
      ? `<div class="feed-children">${replies.map((child) => messageMarkup(child, depth + 1)).join("")}</div>`
      : "";
    return `<div class="feed-thread">
      <article class="feed-card ${candidateAxisClass(state, row.candidate)}">
        <div class="feed-head"><strong>${escapeHtml(row.author_label || row.author || "Synthetic resident")}</strong><span>Round ${number(row.round)}${row.parent_id ? " · reply" : ""}</span></div>
        ${media}${body}
        <div class="feed-meta">${badges}</div>
      </article>${nested}
    </div>`;
  }
  $("social-feed").innerHTML = roots.map((row) => messageMarkup(row)).join("");
}

function renderCustomEvent(state) {
  const custom = state.custom_event || { status: "idle", history: [] };
  const liveMedia = state.live_media || { status: "idle", history: [] };
  const media = state.media || {};
  const society = state.llm_society || { enabled: false };
  const metric = currentMetric(state);
  const unfinished = Number(metric?.round || 0) < Number(state.scenario?.rounds || 0);
  const interpreting = custom.status === "interpreting" || ui.customEventPending;
  const generatingMedia = ["interpreting", "generating"].includes(liveMedia.status) || ui.customMediaPending;
  const enabled = Boolean(
    state.paused
    && state.status === "paused"
    && state.round_barrier?.phase === "paused_after_round"
    && unfinished
    && !interpreting
    && !generatingMedia
  );
  $("custom-event-button").disabled = !enabled;
  const lunaEnabled = enabled && society.enabled && society.available !== false;
  $("custom-luna-event-button").disabled = !lunaEnabled;
  const mediaEnabled = lunaEnabled && media.generation_enabled && media.adapter_available;
  $("custom-media-button").disabled = !mediaEnabled;
  $("custom-event-description").disabled = interpreting || generatingMedia;
  $("custom-event-status").textContent = generatingMedia
    ? liveMedia.status === "generating" ? "GPT Image 2 rendering…" : "Luna structuring media…"
    : interpreting
    ? "Luna interpreting…"
    : liveMedia.status === "queued"
      ? `Media queued · round ${liveMedia.target_round}`
      : liveMedia.status === "error"
        ? "Media generation failed"
    : custom.status === "queued"
      ? `Queued · round ${custom.target_round}`
      : custom.status === "error"
        ? "Interpretation failed"
        : enabled
          ? "Ready while paused"
          : "Pause to enable";
  $("custom-event-help").textContent = liveMedia.error || custom.error
    || (lunaEnabled
      ? media.generation_enabled
        ? media.adapter_available
          ? "Raw text stays candidate-neutral in the rule layer but is shown to Luna delegates. Luna + queue structures candidate, stance, credibility, and reach. Image uses the raw prompt, then resident Luna agents inspect the completed pixels next round."
          : media.adapter_unavailable_reason || "GPT Image 2 is not available with the current provider configuration."
        : "Raw candidate-neutral and Luna-interpreted text are ready. Restart with --live-media to enable explicit GPT Image 2 generation."
      : enabled
        ? "Raw text is ready. Start with --llm-agents to enable Luna + queue and resident image reactions."
        : "Pause after the current round commits to enable intervention controls.");
  const history = [
    ...(custom.history || []).map((row) => ({ ...row, operatorKind: "text" })),
    ...(liveMedia.history || []).map((row) => ({ ...row, operatorKind: "image" })),
  ].sort((a, b) => Number(b.round) - Number(a.round)).slice(0, 7);
  const impactById = Object.fromEntries(
    (state.summary?.strategy_impact?.creatives || []).map((row) => [row.creative_id, row])
  );
  const reactionById = Object.fromEntries(
    (state.summary?.custom_event_reactions?.events || []).map((row) => [row.event_id, row])
  );
  $("custom-event-history").innerHTML = history.length
    ? history.map((row) => {
      const id = row.custom_event_id || row.media_id;
      const impact = impactById[id] || {};
      const reaction = reactionById[id];
      const result = reaction
        ? ` · ${number(reaction.direct_viewers)} direct viewers · ${number(reaction.rule_reshares)} silent reshares · ${number(reaction.authored_discussion_posts)} authored discussion posts · Luna ingested ${number(reaction.llm_successful_inputs)}/${number(reaction.llm_scheduled_inputs)}, explicitly reacted ${number(reaction.llm_explicit_event_reactions)}, ignored ${number(reaction.llm_ignored_after_ingest)}, failed ${number(reaction.llm_failed_inputs)} · ${escapeHtml(clean(reaction.discussion_diagnostic || reaction.interpretation_mode))}`
        : impact.observed
        ? ` · ${number(impact.exposures)} exposures · aligned direct Δ ${Number(impact.candidate_aligned_direct_opinion_delta_per_exposure || 0).toFixed(5)}`
        : " · waiting to enter";
      const thumbnail = row.operatorKind === "image" && row.url
        ? `<img src="${escapeHtml(row.url)}" alt="Generated synthetic media thumbnail" />`
        : "";
      const mode = row.interpretation_mode || row.operatorKind;
      return `<div class="custom-event-row ${row.operatorKind}">${thumbnail}<div><strong>${escapeHtml(row.payload?.headline || row.payload?.text || id)}</strong><span>${escapeHtml(clean(mode))} · queued at round ${number(row.round)} · enters ${number(row.target_round)} · ${escapeHtml(clean(row.payload?.creative_type || "event"))}${result}</span></div></div>`;
    }).join("")
    : '<p class="empty">No operator events queued.</p>';
}

function renderReplay(state) {
  const replay = state.replay || { active: false };
  const select = $("recorded-run-select");
  const selected = replay.active ? replay.run : select.value;
  const options = ui.recordedRuns.map((run) => {
    const label = `${run.started_at ? new Date(run.started_at).toLocaleString() : run.id} · ${run.status || "unknown"} · ${number(run.trace_count)} traced rounds`;
    return `<option value="${escapeHtml(run.id)}" ${run.id === selected ? "selected" : ""} ${run.replayable ? "" : "disabled"}>${escapeHtml(label)}</option>`;
  }).join("");
  select.innerHTML = options || '<option value="">No replay bundles found</option>';
  const selectedRun = ui.recordedRuns.find((run) => run.id === select.value);
  $("load-replay-button").disabled = replay.active || !selectedRun?.replayable;
  $("previous-trace-button").disabled = !replay.active || !replay.has_previous;
  $("next-trace-button").disabled = !replay.active || !replay.has_next;
  $("exit-replay-button").disabled = !replay.active;
  select.disabled = replay.active;
  const slider = $("trace-round-slider");
  const rounds = replay.available_rounds || [];
  slider.min = "0";
  slider.max = String(Math.max(0, rounds.length - 1));
  slider.value = String(replay.index ?? 0);
  slider.disabled = !replay.active || rounds.length < 2;
  $("trace-replay-status").textContent = replay.active
    ? `Read-only replay · round ${replay.round}`
    : "Live state";
  $("trace-round-copy").textContent = replay.active
    ? `Recorded round ${replay.round} · snapshot ${Number(replay.index || 0) + 1} of ${number(replay.count)}`
    : selectedRun?.replayable
      ? `${number(selectedRun.trace_count)} recorded rounds available.`
      : "No recorded trace loaded.";
  $("trace-bundle-copy").textContent = replay.active
    ? `Read-only bundle: ${replay.bundle_directory} · ${replay.trace_file}. Dashboard values come from the log snapshot; no simulation or provider calls are running.`
    : "Each new run logs exact per-round dashboard state plus full agents, messages, exposures, metrics, model contexts/actions, operator events, inputs, profiles, and media artifacts.";
}

function renderSociety(state) {
  const society = state.llm_society || { enabled: false };
  const routing = society.routing || {};
  const providerPreflight = society.provider_preflight || {};
  const personaCount = Object.keys(society.delegate_persona_counts || {}).length;
  const progress = society.pending_calls
    ? ` · ${society.completed_calls || 0}/${society.scheduled_calls || 0} returned`
    : society.pending_interpretations
      ? ` · ${society.pending_interpretations} to apply`
      : "";
  const routeLabel = routing.enabled
    ? ` · ${clean(society.models?.high || "high")} + ${clean(society.models?.low || "low")}`
    : "";
  const preflightLabel = providerPreflight.enabled
    ? ` · provider ${clean(providerPreflight.status || "not run")}`
    : "";
  $("society-status").textContent = society.enabled ? `${clean(society.status || "ready")}${progress} · ${personaCount} profiles${routeLabel}${preflightLabel}` : "Disabled";
  $("society-delegates").textContent = number(society.delegate_count);
  $("society-calls").textContent = number(society.total_model_calls ?? society.calls);
  $("society-actions").textContent = number(society.actions?.length);
  $("society-cache-hits").textContent = number(routing.cached_decisions);
  $("society-skipped").textContent = number(routing.skipped_delegate_turns);
  $("society-feed-items").textContent = number(society.feed_ingestion?.feed_items_in_context);
  $("society-action-opportunities").textContent = number(society.feed_ingestion?.public_action_opportunities);
  $("society-public-actions").textContent = number(society.feed_ingestion?.public_actions);
  const recentErrors = society.errors || [];
  const failedRoutes = (providerPreflight.routes || []).filter((row) => row.status === "error");
  $("society-error").textContent = failedRoutes.length
    ? `Provider preflight failed: ${failedRoutes.map((row) => `${clean(row.route)} ${clean(row.model)} — ${clean(row.error?.message || row.error?.type)}`).join(" | ")}`
    : recentErrors.length
      ? `Latest resident-model error: ${clean(recentErrors[recentErrors.length - 1])}`
      : "";
  const actions = (society.actions || []).slice().reverse().slice(0, 6);
  $("society-action-list").innerHTML = actions.length
    ? actions.map((event) => {
      const sentiment = event.reported_candidate_sentiment == null
        ? ""
        : ` · sentiment ${Number(event.reported_candidate_sentiment).toFixed(2)}`;
      const sentimentChange = event.reported_sentiment_change == null
        ? ""
        : ` · new Δ ${Number(event.reported_sentiment_change) >= 0 ? "+" : ""}${Number(event.reported_sentiment_change).toFixed(2)}`;
      const salientSource = event.salient_source_id
        ? ` · source ${clean(event.salient_source_id)}`
        : "";
      const observation = event.observation ? ` · ${event.observation}` : "";
      return `<li class="${candidateAxisClass(state, event.candidate)}"><strong>${escapeHtml(clean(event.action || event.event))}</strong><span>${escapeHtml(event.agent_id)}${event.model ? ` · ${escapeHtml(clean(event.model))}` : ""}${sentiment}${sentimentChange}${escapeHtml(salientSource)}${escapeHtml(observation)}${event.strategy_package ? ` · ${escapeHtml(clean(event.strategy_package))}` : ""}</span></li>`;
    }).join("")
    : `<li class="empty">${society.enabled ? "Waiting for the next Luna checkpoint…" : "Start with --llm-agents to enable tool-using delegates."}</li>`;
}

function renderMemeticDiffusion(state) {
  const report = state.summary?.memetic_diffusion || {};
  const graph = report.graph || state.summary?.social_graph || {};
  $("graph-nodes").textContent = number(graph.nodes);
  $("graph-edges").textContent = number(graph.directed_edges);
  $("meme-lineages").textContent = number(report.total_lineages);
  const rows = (report.lineages || [])
    .filter((row) => row.political || row.root_source_type === "intervention")
    .sort((a, b) => Number(b.unique_exposed_agents || 0) - Number(a.unique_exposed_agents || 0) || Number(b.message_count || 0) - Number(a.message_count || 0))
    .slice(0, 8);
  if (!rows.length) {
    $("memetic-diffusion").innerHTML = '<p class="empty">Cascades appear after messages receive exposure.</p>';
    return;
  }
  $("memetic-diffusion").innerHTML = rows.map((row) => `<div class="spread-row ${candidateAxisClass(state, row.candidate)}">
    <span><strong>${escapeHtml(String(row.root_text || row.root_id).slice(0, 110))}</strong><small>rounds ${number(row.first_round)}–${number(row.last_round)} · ${escapeHtml(clean(row.root_source_type))}</small></span>
    <span><strong>${number(row.unique_exposed_agents)} residents</strong><small>${number(row.network_propagated_agents)} via local descendants</small></span>
    <span><strong>${number(row.message_count)} messages</strong><small>${number(row.reply_count)} replies · depth ${number(row.max_generation)}</small></span>
  </div>`).join("");
}

function stableNetworkUnit(value) {
  let hash = 2166136261;
  for (const character of String(value || "")) {
    hash ^= character.charCodeAt(0);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0) / 4294967295;
}

function renderSocialNetwork(state) {
  const network = state.summary?.social_network;
  const canvas = $("social-network-canvas");
  const select = $("network-event-select");
  if (!network?.nodes?.length || !canvas) {
    $("network-summary-copy").textContent = "Network nodes and ties appear after the simulation initializes.";
    return;
  }
  const customEvents = network.custom_events || [];
  const availableIds = new Set(customEvents.map((event) => event.event_id));
  if (ui.networkEventId && !availableIds.has(ui.networkEventId)) {
    ui.networkEventId = null;
    ui.networkEventPinned = false;
  }
  if (!ui.networkEventPinned && customEvents.length) {
    ui.networkEventId = customEvents[customEvents.length - 1].event_id;
  }
  const selectedValue = ui.networkEventId || "";
  const optionKey = customEvents.map((event) => `${event.event_id}|${event.round}|${event.text}`).join("||");
  if (ui.networkOptionKey !== optionKey) {
    select.innerHTML = [
      '<option value="">All network activity</option>',
      ...customEvents.map((event) => `<option value="${escapeHtml(event.event_id)}">Round ${number(event.round)} · ${escapeHtml(String(event.text || event.event_id).slice(0, 110))}</option>`),
    ].join("");
    ui.networkOptionKey = optionKey;
  }
  if (select.value !== selectedValue) select.value = selectedValue;
  const event = customEvents.find((row) => row.event_id === selectedValue) || null;
  const renderKey = [
    state.run_id,
    currentMetric(state)?.round,
    state.replay?.round,
    selectedValue,
    network.revision,
    network.nodes.length,
    network.edges?.length,
    event?.lineage_viewer_ids?.length,
    event?.public_actor_ids?.length,
  ].join("|");
  if (renderKey === ui.networkRenderKey) return;
  ui.networkRenderKey = renderKey;

  const direct = new Set(event?.direct_viewer_ids || []);
  const lineage = new Set(event?.lineage_viewer_ids || []);
  const actors = new Set(event?.public_actor_ids || []);
  const replyActors = new Set(event?.reply_actor_ids || []);
  const lunaReactors = new Set(event?.llm_reactor_ids || []);
  const lunaPublic = new Set(event?.llm_public_actor_ids || []);
  const transmission = event?.transmission_edges || [];
  const activityEdges = network.activity_edges || [];
  $("network-summary-copy").textContent = event
    ? `Live round ${number(network.round)} · ${number(direct.size)} directly viewed · ${number(lineage.size)} reached across the lineage · ${number(actors.size)} publicly shared/replied · ${number(replyActors.size)} authored replies · ${number(lunaReactors.size)} Luna residents reacted · ${number(lunaPublic.size)} Luna residents posted`
    : `Live round ${number(network.round)} · ${number(network.nodes.length)} residents · ${number(network.edge_count_total)} structural ties · ${number(network.activity_edge_count)} active transmissions in the last ${number(network.activity_window_rounds)} rounds`;

  const context = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const padX = 56;
  const padY = 34;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "rgba(255,255,255,.32)";
  context.fillRect(0, 0, width, height);
  context.strokeStyle = "rgba(80,75,65,.14)";
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(width / 2, padY);
  context.lineTo(width / 2, height - padY);
  context.stroke();

  const positions = new Map();
  for (const node of network.nodes) {
    const opinion = Math.max(-1, Math.min(1, Number(node.opinion || 0)));
    const opinionJitter = (stableNetworkUnit(`${node.id}|x`) - 0.5) * 22;
    const x = padX + ((opinion + 1) / 2) * (width - padX * 2) + opinionJitter;
    const personaBase = stableNetworkUnit(node.persona_id || node.id);
    const residentJitter = (stableNetworkUnit(`${node.id}|y`) - 0.5) * 86;
    const y = padY + personaBase * (height - padY * 2) + residentJitter;
    positions.set(node.id, {
      x: Math.max(padX - 15, Math.min(width - padX + 15, x)),
      y: Math.max(padY, Math.min(height - padY, y)),
      node,
    });
  }

  if (activityEdges.length) {
    context.lineWidth = 1.05;
    context.strokeStyle = event ? "rgba(78,143,171,.14)" : "rgba(78,143,171,.52)";
    context.beginPath();
    for (const edge of activityEdges) {
      const source = positions.get(edge.source);
      const target = positions.get(edge.target);
      if (!source || !target) continue;
      context.moveTo(source.x, source.y);
      context.lineTo(target.x, target.y);
    }
    context.stroke();
  }
  const { positive, negative } = raceConfig(state);
  context.font = "12px system-ui, sans-serif";
  context.fillStyle = negative.color || "#236e78";
  context.fillText(negative.short_name || negative.name || "Negative", 12, 20);
  context.fillStyle = positive.color || "#e2673f";
  context.textAlign = "right";
  context.fillText(positive.short_name || positive.name || "Positive", width - 12, 20);
  context.textAlign = "left";

  context.lineWidth = 0.55;
  context.strokeStyle = event ? "rgba(75,72,65,.025)" : "rgba(75,72,65,.055)";
  context.beginPath();
  for (const edge of network.edges || []) {
    const source = positions.get(edge.source);
    const target = positions.get(edge.target);
    if (!source || !target) continue;
    context.moveTo(source.x, source.y);
    context.lineTo(target.x, target.y);
  }
  context.stroke();

  if (transmission.length) {
    context.lineWidth = 1.4;
    context.strokeStyle = "rgba(217,95,89,.58)";
    context.beginPath();
    for (const edge of transmission) {
      const source = positions.get(edge.source);
      const target = positions.get(edge.target);
      if (!source || !target) continue;
      context.moveTo(source.x, source.y);
      context.lineTo(target.x, target.y);
    }
    context.stroke();
  }

  const hitNodes = [];
  for (const [id, position] of positions) {
    const node = position.node;
    const isActor = actors.has(id);
    const isDirect = direct.has(id);
    const isLineage = lineage.has(id);
    const isLuna = Boolean(node.llm_delegate);
    const isRecentlyActive = Boolean(node.recently_active);
    let radius = isActor ? 5.2 : isLuna ? 3.8 : isRecentlyActive ? 2.9 : 2.25;
    let fill = Number(node.opinion || 0) >= 0
      ? (positive.color || "#e2673f")
      : (negative.color || "#236e78");
    context.globalAlpha = event && !isLineage && !lunaReactors.has(id) ? 0.13 : 0.72;
    if (isDirect) fill = "#d8a62e";
    if (isLineage && !isDirect) fill = "#e4bd58";
    if (isActor) fill = "#d95f59";
    context.beginPath();
    context.arc(position.x, position.y, radius, 0, Math.PI * 2);
    context.fillStyle = fill;
    context.fill();
    if (isRecentlyActive && !isLuna) {
      context.globalAlpha = event && !isLineage ? 0.22 : 0.75;
      context.strokeStyle = "#4e8fab";
      context.lineWidth = 0.9;
      context.stroke();
    }
    if (isLuna) {
      context.globalAlpha = event && !lunaReactors.has(id) ? 0.28 : 0.95;
      context.strokeStyle = lunaPublic.has(id) ? "#d95f59" : "#6d52a3";
      context.lineWidth = lunaPublic.has(id) ? 2.6 : 1.4;
      context.stroke();
    }
    context.globalAlpha = 1;
    hitNodes.push({ ...position, radius: Math.max(7, radius + 3), eventFlags: { isActor, isDirect, isLineage, isLuna, isRecentlyActive, replied: replyActors.has(id), lunaReacted: lunaReactors.has(id), lunaPublic: lunaPublic.has(id) } });
  }
  ui.networkHitNodes = hitNodes;
}

function renderVoteReasons(state) {
  const rows = (state.summary?.agent_reasoning?.primary_factor_summary || [])
    .slice()
    .sort((a, b) => Number(b.represented_weight || 0) - Number(a.represented_weight || 0))
    .slice(0, 7);
  if (!rows.length) {
    $("vote-reasons").innerHTML = '<p class="empty">Resident reasoning appears with polling state.</p>';
    return;
  }
  const total = Number(state.summary?.represented_population || 0);
  $("vote-reasons").innerHTML = rows.map((row) => `<div class="spread-row ${candidateAxisClass(state, row.modeled_preference)}">
    <span><strong>${escapeHtml(String(row.factor || "baseline uncertainty").slice(0, 130))}</strong><small>primary factor · ${escapeHtml(clean(row.modeled_preference))}</small></span>
    <span><strong>${number(row.agent_count)} agents</strong><small>${number(row.represented_weight)} represented</small></span>
    <span><strong>${total ? pct(Number(row.represented_weight || 0) / total) : "—"}</strong><small>population weight</small></span>
  </div>`).join("");
}

function renderVote(state) {
  const vote = state.summary?.vote_result;
  const metric = currentMetric(state);
  const { positive, negative } = raceConfig(state);
  const positiveName = positive.short_name || positive.name || positive.id;
  const negativeName = negative.short_name || negative.name || negative.id;
  if (!vote) {
    if (!metric) {
      $("vote-status").textContent = `Awaiting round ${state.scenario?.rounds || "—"}`;
      $("vote-positive").textContent = "—";
      $("vote-negative").textContent = "—";
      $("vote-positive-bar").style.width = "50%";
      $("vote-negative-bar").style.width = "50%";
      $("winner-banner").textContent = "Final modeled result appears after all agents answer.";
      $("vote-asked").textContent = "0";
      $("vote-yes").textContent = "—";
      $("vote-no").textContent = "—";
      $("vote-undecided").textContent = "—";
      $("vote-method").textContent = "Waiting for the initial resident state.";
      return;
    }
    const positivePoll = Number(metric.candidate_poll_shares?.[positive.id] || 0);
    const negativePoll = Number(metric.candidate_poll_shares?.[negative.id] || 0);
    const undecidedPoll = Number(metric.poll_undecided_share || 0);
    const decidedTotal = positivePoll + negativePoll;
    const positivePreview = decidedTotal ? positivePoll / decidedTotal : 0.5;
    const negativePreview = decidedTotal ? negativePoll / decidedTotal : 0.5;
    const agents = Number(state.summary?.simulated_agents || 0);
    const expectedVoters = agents * Number(metric.mean_turnout_probability || 0);
    $("vote-status").textContent = `Live decision preview · round ${metric.round}`;
    $("vote-positive").textContent = pct(positivePreview, 2);
    $("vote-negative").textContent = pct(negativePreview, 2);
    $("vote-positive-bar").style.width = pct(positivePreview, 3);
    $("vote-negative-bar").style.width = pct(negativePreview, 3);
    $("winner-banner").textContent = `Current decided preference only · ${pct(undecidedPoll, 2)} remain undecided; no final ballot has been asked yet.`;
    $("vote-asked").textContent = "0";
    $("vote-yes").textContent = `≈${number(expectedVoters)}`;
    $("vote-no").textContent = `≈${number(Math.max(0, agents - expectedVoters))}`;
    $("vote-undecided").textContent = `≈${number(agents * undecidedPoll)}`;
    $("vote-method").textContent = `Live preview normalizes current likely-voter preferences among decided agents. All ${number(agents)} final participation and candidate-choice decisions are resolved synchronously at round ${state.scenario?.rounds || "—"}.`;
    return;
  }
  const positiveShare = vote.candidate_vote_share?.[positive.id] || 0;
  const negativeShare = vote.candidate_vote_share?.[negative.id] || 0;
  const responses = vote.agent_responses || {};
  $("vote-status").textContent = `${number(responses.asked)} / ${number(state.summary?.simulated_agents)} agents answered`;
  $("vote-positive").textContent = pct(positiveShare, 2);
  $("vote-negative").textContent = pct(negativeShare, 2);
  $("vote-positive-bar").style.width = pct(positiveShare, 3);
  $("vote-negative-bar").style.width = pct(negativeShare, 3);
  const winner = positiveShare === negativeShare ? "Tie" : positiveShare > negativeShare ? positiveName : negativeName;
  const winningShare = Math.max(positiveShare, negativeShare);
  $("winner-banner").textContent = winner === "Tie"
    ? "Final modeled result: tie among cast candidate votes"
    : `Final modeled result: ${winner} leads with ${pct(winningShare, 2)} of cast candidate votes`;
  $("vote-asked").textContent = number(responses.asked);
  $("vote-yes").textContent = number(responses.will_vote_yes);
  $("vote-no").textContent = number(responses.will_vote_no);
  $("vote-undecided").textContent = number(responses.undecided);
  $("vote-method").textContent = `${vote.method}; ${pct(vote.expected_participation_share)} expected participation and ${pct(vote.abstain_share)} realized modeled abstention. ${vote.llm_delegate_votes} Luna delegate ballots overrode their matching synthetic agents.`;
}

function renderEvaluation(state) {
  const actions = (state.llm_society?.actions || []).filter((row) => row.stimulus_media_id);
  if (!actions.length) {
    $("evaluation-results").innerHTML = '<p class="empty">Media-aware resident actions appear at Luna checkpoints.</p>';
    return;
  }
  const attributionRows = state.summary?.influence_attribution?.generated_media || [];
  const attribution = Object.fromEntries(attributionRows.map((row) => [row.id, row]));
  const grouped = new Map();
  actions.forEach((action) => {
    const id = action.stimulus_media_id;
    const row = grouped.get(id) || { reactions: 0, posts: 0, directDelta: 0 };
    row.reactions += 1;
    if (action.message_id) row.posts += 1;
    row.directDelta += Number(action.opinion_after || 0) - Number(action.opinion_before || 0);
    grouped.set(id, row);
  });
  $("evaluation-results").innerHTML = [...grouped.entries()].map(([id, row]) => {
    const effect = attribution[id] || {};
    const swarmDelta = Number(effect.mean_opinion_delta_per_exposure || 0);
    return `<div class="evaluation-row"><strong>${escapeHtml(clean(id.replace(/^image:/, "")))}</strong><span>${row.reactions} Luna views · ${row.posts} posts · resident Δ ${row.directDelta.toFixed(4)} · swarm exposure Δ ${swarmDelta.toFixed(4)}</span></div>`;
  }).join("");
}

function renderStrategyImpact(state) {
  const target = $("strategy-impact");
  const rows = (state.summary?.strategy_impact?.creatives || [])
    .filter((row) => row.observed && Number(row.exposures || 0) > 0)
    .sort((a, b) => Number(b.candidate_aligned_direct_opinion_delta_per_exposure || 0) - Number(a.candidate_aligned_direct_opinion_delta_per_exposure || 0))
    .slice(0, 10);
  if (!rows.length) {
    target.innerHTML = '<p class="empty">Creative diagnostics appear after the first scheduled stimulus.</p>';
    return;
  }
  target.innerHTML = rows.map((row) => {
    const direct = Number(row.candidate_aligned_direct_opinion_delta_per_exposure || 0);
    const turnout = Number(row.candidate_mobilization_delta_same_round_per_exposure || 0) * 100;
    const odds = Number(row.candidate_win_probability_delta_same_round || 0) * 100;
    const concurrency = [
      ...(row.concurrent_creatives || []),
      ...(row.concurrent_civic_events || []),
    ];
    return `<div class="impact-row ${candidateAxisClass(state, row.candidate)}">
      <strong>${escapeHtml(row.headline || clean(row.creative_id))}</strong>
      <span>${escapeHtml(clean(row.candidate))} · ${escapeHtml(clean(row.channel))} · ${escapeHtml(clean(row.creative_type))} · ${number(row.exposures)} exposures</span>
      <small>aligned direct axis Δ ${direct >= 0 ? "+" : ""}${direct.toFixed(5)} / exposure · candidate-weighted turnout ${turnout >= 0 ? "+" : ""}${turnout.toFixed(2)} pp · same-round odds ${odds >= 0 ? "+" : ""}${odds.toFixed(2)} pp${concurrency.length ? ` · concurrent: ${escapeHtml(concurrency.map(clean).join(", "))}` : ""}</small>
    </div>`;
  }).join("");
}

function renderCandidateImpact(state) {
  const report = state.summary?.candidate_message_impact;
  const { positive, negative } = raceConfig(state);
  const candidates = [positive, negative];
  const candidateSelect = $("impact-candidate-select");
  const available = report?.candidate_ids || candidates.map((candidate) => candidate.id);
  if (!ui.impactCandidate || !available.includes(ui.impactCandidate)) {
    ui.impactCandidate = available.includes(positive.id) ? positive.id : available[0];
  }
  candidateSelect.innerHTML = candidates
    .filter((candidate) => available.includes(candidate.id))
    .map((candidate) => `<option value="${escapeHtml(candidate.id)}" ${candidate.id === ui.impactCandidate ? "selected" : ""}>${escapeHtml(candidate.short_name || candidate.name || candidate.id)}</option>`)
    .join("");
  $("impact-mode-select").value = ui.impactMode;

  const selectedName = candidates.find((candidate) => candidate.id === ui.impactCandidate)?.short_name
    || candidates.find((candidate) => candidate.id === ui.impactCandidate)?.name
    || clean(ui.impactCandidate);
  const complete = Boolean(report?.complete);
  $("candidate-impact-status").textContent = report
    ? complete
      ? `${selectedName} · final ballot committed · immediate scores use exact exposure changes; final scores apply the ${Number(report.final_vote_half_life_rounds || 0).toFixed(1)}-round ballot half-life.`
      : `${selectedName} · live immediate attribution through round ${number(report.current_round)}. Final-vote rankings unlock after every terminal ballot is committed.`
    : "Impact rankings appear after political messages receive exposure.";
  $("candidate-impact-warning").textContent = report?.warning
    || "These are synthetic within-model diagnostics, not empirical causal effects.";

  const categories = report?.by_candidate?.[ui.impactCandidate]?.categories || {};
  const rankingKey = ui.impactMode === "final"
    ? "strongest_final_push"
    : "strongest_immediate_push";
  const metricField = ui.impactMode === "final"
    ? "final_temporally_weighted_poll_push_estimate"
    : "immediate_candidate_poll_push";
  const emptyCopy = ui.impactMode === "final" && !complete
    ? "Final ranking is available when the ballot is committed."
    : "No positive attributed movement in this category yet.";

  ["posts", "media", "replies"].forEach((category) => {
    const target = $(`candidate-impact-${category}`);
    const rows = (categories[category]?.[rankingKey] || [])
      .filter((row) => Number(row[metricField] || 0) > 0)
      .slice(0, 8);
    if (!rows.length) {
      target.innerHTML = `<p class="empty">${escapeHtml(emptyCopy)}</p>`;
      return;
    }
    target.innerHTML = rows.map((row, index) => {
      const immediate = Number(row.immediate_candidate_poll_push || 0) * 100;
      const finalPush = row.final_temporally_weighted_poll_push_estimate == null
        ? null
        : Number(row.final_temporally_weighted_poll_push_estimate) * 100;
      const temporal = Number(row.temporal_candidate_poll_change_after_exposure || 0) * 100;
      const terminalShare = row.realized_candidate_vote_share_among_exposed_voters == null
        ? null
        : pct(row.realized_candidate_vote_share_among_exposed_voters, 1);
      const terminalDelta = row.final_ballot_delta_share_of_final_votes == null
        ? null
        : Number(row.final_ballot_delta_share_of_final_votes) * 100;
      const selectedMetric = Number(row[metricField] || 0) * 100;
      const title = row.text || clean(row.id);
      const reachCopy = [
        Number(row.exposures || 0) ? `${number(row.exposures)} feed exposures` : "",
        Number(row.luna_media_views || 0) ? `${number(row.luna_media_views)} Luna views` : "",
      ].filter(Boolean).join(" · ") || "no recorded exposure";
      return `<div class="candidate-impact-row ${candidateAxisClass(state, ui.impactCandidate)}">
        <strong>#${index + 1} · ${escapeHtml(title)}</strong>
        <span>${escapeHtml(clean(row.content_kind || category))} · round ${number(row.round)} · ${escapeHtml(reachCopy)}${row.message_count > 1 ? ` · ${number(row.message_count)} cascade messages` : ""}</span>
        <small>${ui.impactMode === "final" ? "final weighted push" : "immediate direct push"} <b>${selectedMetric >= 0 ? "+" : ""}${selectedMetric.toFixed(4)} pp</b> · immediate ${immediate >= 0 ? "+" : ""}${immediate.toFixed(4)} pp${finalPush == null ? "" : ` · final ${finalPush >= 0 ? "+" : ""}${finalPush.toFixed(4)} pp`} · same-round poll association ${temporal >= 0 ? "+" : ""}${temporal.toFixed(3)} pp${terminalShare == null ? "" : ` · ${terminalShare} of exposed terminal voters chose ${escapeHtml(selectedName)}`}${terminalDelta == null ? "" : ` · terminal exposed-cohort association ${terminalDelta >= 0 ? "+" : ""}${terminalDelta.toFixed(3)} pp of final votes`}</small>
      </div>`;
    }).join("");
  });
}

function renderStrategySpread(state) {
  const spread = state.summary?.strategy_spread?.packages || [];
  const attributionRows = state.summary?.influence_attribution?.strategy_packages || [];
  const attribution = Object.fromEntries(attributionRows.map((row) => [row.id, row]));
  const rows = [...spread]
    .filter((row) => Number(row.agent_reposts || 0) > 0)
    .sort((a, b) => Number(b.agent_reposts || 0) - Number(a.agent_reposts || 0))
    .slice(0, 8);
  if (!rows.length) {
    $("strategy-spread").innerHTML = '<p class="empty">Strategy packages enter across the five-day run.</p>';
    return;
  }
  $("strategy-spread").innerHTML = rows.map((row) => {
    const effect = attribution[row.package] || {};
    const meanDelta = Number(effect.mean_opinion_delta_per_exposure || 0);
    const signedDelta = `${meanDelta >= 0 ? "+" : ""}${meanDelta.toFixed(4)}`;
    return `<div class="spread-row ${candidateAxisClass(state, row.candidate)}">
      <span><strong>${escapeHtml(row.headline || clean(row.package))}</strong><small>${escapeHtml(clean(row.candidate))} · round ${row.scheduled_round}</small></span>
      <span><strong>${number(row.agent_reposts)} reposts</strong><small>max generation ${number(row.max_generation)}</small></span>
      <span><strong>${signedDelta}</strong><small>axis Δ / exposure</small></span>
    </div>`;
  }).join("");
}

function renderCampaignEvents(state) {
  const rows = state.summary?.campaign_events || [];
  const target = $("campaign-events");
  if (!target) return;
  if (!rows.length) {
    target.innerHTML = '<p class="empty">Configured forums and town halls enter during the five-day run.</p>';
    return;
  }
  target.innerHTML = rows.map((row) => {
    const scores = Object.entries(row.performance_scores || {})
      .map(([candidate, score]) => `${clean(candidate)} ${pct(score)}`).join(" · ");
    const delta = Number(row.mean_opinion_delta || 0);
    return `<div class="event-result-row">
      <span><strong>${escapeHtml(row.title)}</strong><small>round ${row.round} · ${row.simulated ? "simulated scenario" : "sourced prior event"}</small></span>
      <span><strong>${number(row.attendance_count)} agents</strong><small>${escapeHtml(scores || "neutral information event")}</small></span>
      <span><strong>${delta >= 0 ? "+" : ""}${delta.toFixed(4)}</strong><small>mean attendee axis movement</small></span>
    </div>`;
  }).join("");
}

function renderMedia(state) {
  const media = state.media || {};
  const cacheAudit = media.cache_audit || {};
  const imageRoute = media.image_backend === "litellm"
    ? `${media.image_model || "image model"} via LiteLLM`
    : "adjacent image helper";
  const cacheState = media.cache_complete ? "prebuilt cache ready" : "cache incomplete — run pregen-media";
  const rejectionNote = Number(cacheAudit.rejection_count || 0)
    ? ` · ${number(cacheAudit.rejection_count)} stale/mismatched cache rows rejected (see run log cache audit)`
    : "";
  $("media-mode").textContent = `${cacheState}${rejectionNote} · ${imageRoute} · Luna viewing occurs inside agent checkpoints`;
  const imageItems = media.items || [];
  const imageByCreative = Object.fromEntries(imageItems.map((item) => [item.creative_id, item]));
  const manifest = state.scenario?.strategy_manifest || [];
  const manifestItems = manifest.length
    ? manifest.map((creative) => {
      const image = imageByCreative[creative.creative_id];
      return image ? { ...creative, ...image, channel: "image" } : creative;
    })
    : imageItems.map((item) => ({ ...item, channel: "image" }));
  const manifestIds = new Set(manifestItems.map((item) => item.creative_id));
  const items = [
    ...manifestItems,
    ...imageItems.filter((item) => !manifestIds.has(item.creative_id)).map((item) => ({ ...item, channel: "image" })),
  ];
  if (!items.length) {
    $("media-grid").innerHTML = '<p class="empty">No media jobs are configured.</p>';
    return;
  }
  $("media-grid").innerHTML = items.map((item) => {
    const targetProfile = (ui.profiles?.profiles || []).find((profile) => profile.id === item.target_persona_id);
    const personaFit = item.persona_voice_id
      ? `persona-fit ${targetProfile?.alias || item.target_persona_id || item.author_persona_id} · ${clean(item.persona_tailoring_mode)}`
      : item.persona_tailoring_mode === "event_exempt" ? "event copy · persona tone exempt" : "institutional creative";
    const visual = item.channel === "image" && item.url
      ? `<img src="${escapeHtml(item.url)}" alt="Synthetic ${escapeHtml(item.candidate || "civic")} media artifact" />`
      : item.channel === "image"
        ? `<div class="media-placeholder"><strong>${item.status === "generating" ? "Rendering…" : `Round ${item.round}`}</strong><span>${escapeHtml(clean(item.status))}</span></div>`
        : `<div class="media-placeholder text-creative"><strong>${escapeHtml(clean(item.creative_type))}</strong><span>text-only feed stimulus · round ${item.round}</span></div>`;
    const pipelineStatus = item.channel === "image"
      ? `image ${clean(item.status)} · resident-agent stimulus at round ${item.round}`
      : `configured text · resident-agent stimulus at round ${item.round}`;
    const failureDetail = item.error_details
      ? `${item.error_details.category || "provider error"} · ${number(item.error_details.attempts || 0)}/${number(item.error_details.max_attempts || 0)} attempts${item.error_details.status_code ? ` · HTTP ${item.error_details.status_code}` : ""}`
      : "";
    const statusText = item.error
      ? `${item.error}${failureDetail ? ` · ${failureDetail}` : ""}`
      : (item.channel === "image" ? `${item.model} · cached before simulation` : "deterministic configured copy");
    const feedText = item.feed_text || item.text || "";
    return `
      <article class="media-card ${candidateAxisClass(state, item.candidate) || "neutral"}">
        <div class="media-visual">${visual}<span class="simulated-ribbon">SIMULATED</span></div>
        <div class="media-copy">
          <p><strong>${escapeHtml(item.caption || item.headline)}</strong><br>${escapeHtml(feedText)}</p>
          <div class="source-row">${groundingMarkup(item.grounding || [])}</div>
          <div class="media-meta"><span title="${escapeHtml(statusText)}">${escapeHtml(statusText)}</span><span>${escapeHtml(pipelineStatus)}</span><span>${escapeHtml(personaFit)}</span></div>
        </div>
      </article>`;
  }).join("");
}

function buildProfileFilters() {
  if (!ui.profiles?.profiles?.length) return;
  const ages = [...new Set(ui.profiles.profiles.map((profile) => profile.demographics.age_band))];
  const races = [...new Set(ui.profiles.profiles.map((profile) => profile.demographics.race))];
  $("age-filter").innerHTML = '<option value="">All age groups</option>' + ages.map((value) => `<option value="${escapeHtml(value)}">${escapeHtml(clean(value).replace("|", " · "))}</option>`).join("");
  $("race-filter").innerHTML = '<option value="">All race groups</option>' + races.map((value) => `<option value="${escapeHtml(value)}">${escapeHtml(clean(value))}</option>`).join("");
}

function renderDemographicAudit(state, catalog) {
  const audit = catalog.demographic_audit || state.profile_summary?.demographic_audit;
  if (!audit?.margins) {
    $("demographic-audit-summary").innerHTML = '<p class="empty">This older replay does not contain a demographic representativeness audit.</p>';
    $("demographic-headlines").innerHTML = "";
    $("demographic-margin-list").innerHTML = "";
    return;
  }
  const representation = audit.representativeness || {};
  const fidelity = Object.entries(audit.persona_assignment_fidelity || {});
  const fidelityCopy = fidelity.map(([trait, row]) => `${clean(trait)} ${pct(row.match_rate)}`).join(" · ");
  const status = representation.all_margin_cells_within_finite_swarm_diagnostic
    ? "All configured margin cells fall within the finite-swarm diagnostic band."
    : "At least one margin cell falls outside the finite-swarm diagnostic band; inspect the table below.";
  $("demographic-audit-summary").innerHTML = `
    <strong>${number(audit.simulated_agent_count)} agents represent approximately ${number(audit.summer_target_population)} summer-present adults</strong>
    <span>${escapeHtml(status)} Maximum target-to-agent difference: ${Number(representation.maximum_agent_error_percentage_points || 0).toFixed(2)} percentage points.</span>
    <span>Persona assignment fidelity: ${escapeHtml(fidelityCopy || "not available")}.</span>`;

  $("demographic-headlines").innerHTML = (audit.headline_cohorts || []).map((row) => `
    <article class="demographic-card">
      <span>${escapeHtml(row.label)}</span>
      <strong>${pct(row.realized_share, 1)}</strong>
      <small>summer target ${pct(row.summer_target_share, 1)} · ${number(row.realized_agents)} agents · ${Number(row.agent_error_percentage_points || 0) >= 0 ? "+" : ""}${Number(row.agent_error_percentage_points || 0).toFixed(2)} pp</small>
      ${row.note ? `<small>${escapeHtml(row.note)}</small>` : ""}
    </article>`).join("");

  $("demographic-margin-list").innerHTML = Object.entries(audit.margins).map(([trait, rows]) => `
    <section class="demographic-margin-table">
      <h3>${escapeHtml(clean(trait))}</h3>
      <div class="demographic-margin-row heading"><span>Category</span><span>Baseline</span><span>Summer target</span><span>Agents</span><span>Persona weight</span><span>Error</span></div>
      ${rows.map((row) => `
        <div class="demographic-margin-row">
          <strong>${escapeHtml(clean(row.value))}</strong>
          <span>${pct(row.baseline_share, 1)}</span>
          <span>${pct(row.summer_target_share, 1)}</span>
          <span>${pct(row.realized_share, 1)} <small>(${number(row.realized_agents)})</small></span>
          <span>${pct(row.persona_assigned_share, 1)}</span>
          <span class="${row.within_finite_swarm_diagnostic ? "within" : "outside"}">${Number(row.agent_error_percentage_points || 0) >= 0 ? "+" : ""}${Number(row.agent_error_percentage_points || 0).toFixed(2)} pp</span>
        </div>`).join("")}
    </section>`).join("");
}

function renderPersonaAggregates(catalog) {
  const demographicKeys = new Set(["age_band", "student", "student_level", "race", "sex", "hispanic", "nativity", "home_language"]);
  const distributions = Object.entries(catalog.distributions || {}).filter(([key]) => !demographicKeys.has(key));
  $("persona-aggregate-list").innerHTML = distributions.map(([trait, rows]) => `
    <section class="persona-aggregate-table">
      <h3>${escapeHtml(clean(trait))}</h3>
      ${rows.map((row) => `
        <div class="persona-aggregate-row">
          <strong>${escapeHtml(clean(row.value))}</strong>
          <span>${pct(row.represented_share ?? row.share, 1)}</span>
          <small>${number(row.agent_count ?? row.count)} assigned agents · ≈ ${number(row.represented_population)} residents</small>
        </div>`).join("")}
    </section>`).join("") || '<p class="empty">No persona aggregate distributions were recorded.</p>';
}

function renderProfiles(state) {
  const catalog = ui.profiles;
  if (!catalog?.profiles?.length) return;
  const { positive, negative } = raceConfig(state);
  const positiveName = positive.short_name || positive.name || positive.id;
  const negativeName = negative.short_name || negative.name || negative.id;
  const simulatedAgents = Number(state.summary?.simulated_agents || catalog.simulated_agent_count || 0);
  const portraitCount = Number(catalog.persona_portraits?.attached || 0);
  renderDemographicAudit(state, catalog);
  renderPersonaAggregates(catalog);
  $("profile-heading").textContent = `${number(catalog.profile_count || catalog.profiles.length)} deep resident personas`;
  $("profile-description").textContent = `Weighted fictional archetypes allocate all ${number(simulatedAgents)} resident agents.${portraitCount ? ` ${number(portraitCount)} optional GPT Image 2 fictional portraits are loaded for presentation only.` : ""} Their homes, families, routines, social ties, live sentiment, activities, and turnout probabilities drive the swarm.`;
  $("uncertainty-copy").textContent = `All ${number(simulatedAgents)} resident agents are assigned once to ${number(catalog.profile_count || catalog.profiles.length)} configured or generated archetypes. Aggregate persona proportions use the assigned residents' authoritative sampled demographics; a narrative archetype label can summarize members with different secondary traits. Displayed finite-swarm intervals do not cover source, seasonal, joint-distribution, lifestyle-prior, behavioral, or turnout-model error.`;
  const live = state.profile_summary?.live || {};
  const personaFactorWeights = {};
  (state.summary?.agent_reasoning?.agents || []).forEach((row) => {
    const personaId = row.persona_id || "unassigned";
    const label = row.primary_factor?.label || "baseline uncertainty";
    personaFactorWeights[personaId] ||= {};
    personaFactorWeights[personaId][label] = Number(personaFactorWeights[personaId][label] || 0) + Number(row.represented_weight || 0);
  });
  const rows = catalog.profiles.filter((profile) =>
    (!ui.filters.age || profile.demographics.age_band === ui.filters.age) &&
    (!ui.filters.race || profile.demographics.race === ui.filters.race)
  );
  const profileList = $("profile-list");
  profileList.querySelectorAll("details.persona-card[open]").forEach((node) => {
    if (node.dataset.personaId) ui.openProfileIds.add(node.dataset.personaId);
  });
  const activeCard = document.activeElement?.closest?.("details.persona-card");
  const activeProfileId = activeCard?.dataset?.personaId || null;
  const scrollTop = profileList.scrollTop;
  profileList.innerHTML = rows.map((profile) => {
    const pulse = live[profile.id]?.race_axis_distribution || { negative_lean: 0, undecided: 1, positive_lean: 0 };
    const household = profile.household;
    const pets = profile.pets;
    const home = profile.home;
    const work = profile.work_and_resources;
    const preferences = profile.preferences;
    const relationships = profile.relationships;
    const media = profile.media_and_trust;
    const voice = profile.communication_style || {};
    const routine = profile.daily_routine;
    const identity = profile.identity_and_life_stage || {};
    const ageCopy = identity.synthetic_exact_age
      ? `age ${number(identity.synthetic_exact_age)} · `
      : "";
    const residentRoster = household.resident_roster || [];
    const nonresidentFamily = household.nonresident_family || [];
    const petRoster = pets.pet_roster || [];
    const connections = relationships.fictional_connection_roster || [];
    const householdCopy = residentRoster.length
      ? residentRoster.map((person) => `${person.fictional_name} (${person.relationship}; ${person.life_stage}; ${person.daytime_role})`).join(" · ")
      : "Lives alone; no other resident household members";
    const familyCopy = nonresidentFamily.length
      ? nonresidentFamily.map((person) => `${person.fictional_name} (${person.relationship}; ${person.location}; ${person.contact_pattern})`).join(" · ")
      : "No adult children elsewhere in this synthetic draw";
    const petCopy = petRoster.length
      ? petRoster.map((pet) => `${pet.fictional_name}, ${pet.description} ${pet.species} (${pet.routine})`).join(" · ")
      : "No pets in this synthetic draw";
    const connectionCopy = connections.map((person) => `${person.fictional_name}, ${person.relationship} (${person.shared_context}; political talk is ${person.political_talk})`).join(" · ");
    const liveOpinion = live[profile.id]?.mean_opinion;
    const turnout = live[profile.id]?.mean_turnout_probability;
    const initialTurnout = live[profile.id]?.initial_turnout_probability;
    const currentActivities = live[profile.id]?.current_activities || [];
    const finalVotes = live[profile.id]?.final_vote_distribution || {};
    const decisionFactors = Object.entries(personaFactorWeights[profile.id] || {})
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .slice(0, 2);
    const portrait = profile.portrait_url
      ? `<img class="persona-portrait" src="${escapeHtml(profile.portrait_url)}" alt="Synthetic portrait for ${escapeHtml(profile.alias)}" loading="lazy" />`
      : `<span class="persona-portrait placeholder" aria-hidden="true">${escapeHtml(String(profile.alias || "R").slice(0, 1))}</span>`;
    return `
      <details class="persona-card" data-persona-id="${escapeHtml(profile.id)}" ${ui.openProfileIds.has(profile.id) ? "open" : ""}>
        <summary class="profile-row">
          <div class="profile-title">${portrait}<div><strong>${escapeHtml(profile.alias)}</strong><span>${ageCopy}${escapeHtml(clean(profile.demographics.age_band))} · ${escapeHtml(work.occupation)} · ${escapeHtml(profile.issue_interests.join(" · "))}</span></div></div>
          <div class="interval"><strong>${household.household_size} people · ${household.children_at_home} kids · ${home.bedrooms} bedrooms</strong><small>${pets.dogs} dogs · ${pets.cats} cats · ${escapeHtml(home.housing_type)}</small></div>
          <div class="profile-number"><strong>${pct(profile.modeled_share, 2)}</strong><span>${number(profile.agent_count)} agents · ≈ ${number(profile.represented_population)} residents</span></div>
          <div class="sentiment-cell">
            <div class="sentiment-mini"><span style="width:${pct(pulse.negative_lean, 3)}"></span><span style="width:${pct(pulse.undecided, 3)}"></span><span style="width:${pct(pulse.positive_lean, 3)}"></span></div>
            <div class="sentiment-labels"><span>${escapeHtml(negativeName)}</span><span>axis ${Number(liveOpinion ?? profile.behavioral_parameters.initial_opinion).toFixed(3)} · turnout ${pct(turnout)}</span><span>${escapeHtml(positiveName)}</span></div>
          </div>
        </summary>
        <div class="persona-story">${escapeHtml(profile.life_story)}</div>
        <div class="persona-details">
          <div><strong>Home in detail</strong><span>${escapeHtml(home.tenure)} · ${escapeHtml(home.neighborhood_area)} · ${home.bedrooms} bedrooms · ${escapeHtml(home.approximate_era)}</span><span>${escapeHtml(home.outdoor_space)} · ${escapeHtml(home.years_at_address)} · cost pressure ${escapeHtml(home.cost_pressure)}</span><span>${escapeHtml((home.features_and_constraints || []).join(" · "))}</span></div>
          <div><strong>Resident household</strong><span>${escapeHtml(householdCopy)}</span><span>${escapeHtml(household.caregiving_role)}</span></div>
          <div><strong>Pets</strong><span>${escapeHtml(petCopy)}</span></div>
          <div><strong>Family elsewhere</strong><span>${escapeHtml(familyCopy)}</span><span>Family is ${escapeHtml(relationships.family_proximity)}</span></div>
          <div><strong>Work and resources</strong><span>${escapeHtml(work.education)} · ${escapeHtml(work.household_income_band)}</span><span>${escapeHtml(preferences.transport_pattern)}</span></div>
          <div><strong>Work schedule and commute</strong><span>${escapeHtml(work.sector || "configured sector unavailable")} · ${escapeHtml(work.schedule || work.occupation)}</span><span>${number(work.remote_days_per_week)} remote days · ${number(work.one_way_commute_minutes)} minute commute · ${escapeHtml(work.time_scarcity || "unknown")} time pressure</span></div>
          <div><strong>Housing finances</strong><span>${escapeHtml(profile.housing_finances?.monthly_housing_cost_band || "not configured")} · utilities ${escapeHtml(profile.housing_finances?.utility_cost_pressure || "unknown")}</span><span>${escapeHtml(profile.housing_finances?.maintenance_backlog || "maintenance detail unavailable")}</span></div>
          <div><strong>Life stage</strong><span>${identity.synthetic_exact_age ? `Synthetic age ${number(identity.synthetic_exact_age)} · ` : ""}${escapeHtml(identity.life_stage || "adult life stage")}</span><span>${escapeHtml(identity.years_at_address || home.years_at_address)} at this address</span></div>
          <div><strong>Synthetic portrait</strong><span>${profile.portrait_url ? `${escapeHtml(clean(profile.portrait_camera_preset?.id || "configured camera"))} · ${escapeHtml(profile.portrait_model || "GPT Image 2")} · fictional visualization only` : "No cached portrait loaded; profile behavior is unchanged."}</span></div>
          <div><strong>Friends and social ties</strong><span>${relationships.close_local_friends} close local friends · ${escapeHtml(relationships.social_circle)}</span><span>${escapeHtml(connectionCopy)}</span></div>
          <div><strong>Shopping and errands</strong><span>${escapeHtml(preferences.shopping_pattern)}</span><span>${escapeHtml((preferences.shopping_destinations || []).join(" · "))}</span></div>
          <div><strong>Preferred city aesthetic</strong><span>${escapeHtml(preferences.city_aesthetic)}</span><span>Must-haves: ${escapeHtml((preferences.city_must_haves || []).join(" · "))}</span><span>Largest friction: ${escapeHtml(preferences.largest_city_friction)}</span></div>
          <div><strong>Media and trust</strong><span>${escapeHtml(media.media_habit)} · ${escapeHtml(media.posting_style)}</span><span>Trusts ${escapeHtml(media.trusted_sources.join(" and "))}</span></div>
          <div><strong>Persona writing style</strong><span>${escapeHtml(voice.voice_id || "assigned when simulation starts")} · ${escapeHtml(voice.sentence_shape || media.posting_style)}</span><span>${escapeHtml(voice.punctuation_style || relationships.conflict_style)} · ${escapeHtml(voice.personal_reference_style || "uses configured daily-life context")}</span></div>
          <div><strong>Content response</strong><span>Verification ${pct(profile.content_reception?.verification_tendency)} · attack skepticism ${pct(profile.content_reception?.attack_skepticism)} · share threshold ${pct(profile.content_reception?.share_threshold)}</span><span>${escapeHtml(profile.civic_behavior?.voting_regularity || "voting regularity unavailable")} · familiarity ${escapeHtml(profile.civic_behavior?.candidate_familiarity || "unknown")}</span></div>
          <div><strong>Access and devices</strong><span>${escapeHtml(profile.access_and_digital_life?.mobility_access || "access detail unavailable")} · ${escapeHtml(profile.access_and_digital_life?.broadband || "broadband detail unavailable")}</span><span>${escapeHtml((profile.access_and_digital_life?.devices || []).join(" · "))}</span></div>
          <div><strong>Typical week</strong><span>Morning: ${escapeHtml(routine.weekday_morning)}. Afternoon: ${escapeHtml(routine.weekday_afternoon)}. Evening: ${escapeHtml(routine.weekday_evening)}.</span><span>Weekend: ${escapeHtml(routine.weekend_pattern)} · ${escapeHtml((routine.recurring_places || []).join(" · "))}</span><span>${escapeHtml(preferences.civic_tie)}</span></div>
          <div><strong>Simulation allocation and turnout</strong><span>${number(profile.agent_count)} of ${number(simulatedAgents)} resident agents · ${pct(profile.modeled_share, 2)} modeled share</span><span>Mean vote probability: ${pct(initialTurnout)} initially → ${pct(turnout)} now</span><span>${Object.keys(finalVotes).length ? `Final actions: ${escapeHtml(Object.entries(finalVotes).map(([choice, share]) => `${clean(choice)} ${pct(share)}`).join(" · "))}` : "Final ballot not reached"}</span></div>
          <div><strong>Incumbent versus change prior</strong><span>Mean positive-axis shift: ${Number(live[profile.id]?.mean_incumbency_opinion_shift || 0) >= 0 ? "+" : ""}${Number(live[profile.id]?.mean_incumbency_opinion_shift || 0).toFixed(3)} · familiarity ${pct(live[profile.id]?.mean_incumbent_familiarity)}</span><span>${escapeHtml(Object.entries(live[profile.id]?.incumbency_orientations || {}).map(([orientation, share]) => `${clean(orientation)} ${pct(share)}`).join(" · ") || "No incumbency model")}</span></div>
          <div><strong>Current primary and secondary decision factors</strong><span>${decisionFactors.length ? decisionFactors.map(([label, weight], index) => `${index ? "Secondary" : "Primary"}: ${escapeHtml(String(label).slice(0, 180))} (≈${number(weight)} represented)`).join("</span><span>") : "Reasoning initializes when the simulation starts."}</span></div>
          <div><strong>What members are doing now</strong><span>${currentActivities.length ? escapeHtml(currentActivities.map((row) => row.activity).join(" · ")) : "No sampled activity currently displayed"}</span></div>
        </div>
        <div class="normal-posts"><strong>Normal feed examples</strong>${profile.normal_post_examples.map((post) => `<span>${escapeHtml(post)}</span>`).join("")}</div>
      </details>`;
  }).join("") || '<p class="empty">No archetypes match these filters.</p>';
  profileList.scrollTop = scrollTop;
  if (activeProfileId && window.CSS?.escape) {
    profileList.querySelector(`details[data-persona-id="${CSS.escape(activeProfileId)}"] > summary`)?.focus({ preventScroll: true });
  }
}

async function ensureProfiles(state) {
  if (ui.profiles || ui.profileFetchPending || !state.profile_summary?.count) return;
  ui.profileFetchPending = true;
  try {
    const response = await fetch("/api/profiles", { cache: "no-store" });
    if (!response.ok) throw new Error(`Profile request failed (${response.status})`);
    ui.profiles = await response.json();
    buildProfileFilters();
    renderProfiles(state);
  } catch (error) {
    toast(error.message);
  } finally {
    ui.profileFetchPending = false;
  }
}

function render(state) {
  ui.state = state;
  renderStatus(state);
  renderRace(state);
  renderChart(state);
  renderEvents(state);
  renderSocialFeed(state);
  renderCustomEvent(state);
  renderReplay(state);
  renderSociety(state);
  renderMemeticDiffusion(state);
  renderSocialNetwork(state);
  renderVote(state);
  renderVoteReasons(state);
  renderEvaluation(state);
  renderStrategyImpact(state);
  renderCandidateImpact(state);
  renderStrategySpread(state);
  renderCampaignEvents(state);
  renderMedia(state);
  renderProfiles(state);
  ensureProfiles(state);
}

async function fetchRecordedRuns() {
  if (ui.runsFetchPending) return;
  ui.runsFetchPending = true;
  try {
    const response = await fetch("/api/runs", { cache: "no-store" });
    if (!response.ok) throw new Error(`Recorded-run request failed (${response.status})`);
    const body = await response.json();
    ui.recordedRuns = body.runs || [];
    if (ui.state) renderReplay(ui.state);
  } catch (error) {
    toast(error.message);
  } finally {
    ui.runsFetchPending = false;
  }
}

async function fetchState() {
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error(`State request failed (${response.status})`);
    render(await response.json());
  } catch (error) {
    const chip = $("status-chip");
    chip.className = "status-chip error";
    chip.querySelector("span").textContent = "Disconnected";
  } finally {
    setTimeout(fetchState, 450);
  }
}

async function post(path, payload = null) {
  const options = { method: "POST", headers: {} };
  if (payload !== null) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.message || `Request failed (${response.status})`);
  if (body.state) render(body.state);
  return body;
}

$("pause-button").addEventListener("click", async () => {
  try { await post("/api/toggle-pause"); } catch (error) { toast(error.message); }
});

$("step-button").addEventListener("click", async () => {
  try { await post("/api/step"); } catch (error) { toast(error.message); }
});

$("replay-button").addEventListener("click", async () => {
  try {
    ui.profiles = null;
    await post("/api/replay");
    await fetchRecordedRuns();
  } catch (error) { toast(error.message); }
});

$("load-replay-button").addEventListener("click", async () => {
  const run = $("recorded-run-select").value;
  if (!run) return;
  try {
    ui.profiles = null;
    const body = await post("/api/replay-load", { run });
    toast(body.message);
  } catch (error) { toast(error.message); }
});

$("previous-trace-button").addEventListener("click", async () => {
  try { await post("/api/replay-step", { delta: -1 }); } catch (error) { toast(error.message); }
});

$("next-trace-button").addEventListener("click", async () => {
  try { await post("/api/replay-step", { delta: 1 }); } catch (error) { toast(error.message); }
});

$("exit-replay-button").addEventListener("click", async () => {
  try {
    ui.profiles = null;
    await post("/api/replay-exit");
  } catch (error) { toast(error.message); }
});

$("trace-round-slider").addEventListener("change", async (event) => {
  const replay = ui.state?.replay;
  const index = Number(event.target.value);
  const round = replay?.available_rounds?.[index];
  if (!replay?.active || round == null || round === replay.round) return;
  try {
    await post("/api/replay-load", { run: replay.run, round });
  } catch (error) { toast(error.message); }
});

$("custom-event-button").addEventListener("click", async () => {
  const description = $("custom-event-description").value.trim();
  if (!description) {
    toast("Enter the raw simulated event text first.");
    return;
  }
  ui.customEventPending = true;
  if (ui.state) renderCustomEvent(ui.state);
  try {
    const body = await post("/api/custom-event", { description });
    $("custom-event-description").value = "";
    toast(body.message || "Raw event queued.");
  } catch (error) {
    toast(error.message);
  } finally {
    ui.customEventPending = false;
    if (ui.state) renderCustomEvent(ui.state);
  }
});

$("custom-luna-event-button").addEventListener("click", async () => {
  const description = $("custom-event-description").value.trim();
  if (!description) {
    toast("Describe a simulated event first.");
    return;
  }
  ui.customEventPending = true;
  if (ui.state) renderCustomEvent(ui.state);
  try {
    const body = await post("/api/custom-event-luna", { description });
    $("custom-event-description").value = "";
    toast(body.message || "Luna-interpreted event queued.");
  } catch (error) {
    toast(error.message);
  } finally {
    ui.customEventPending = false;
    if (ui.state) renderCustomEvent(ui.state);
  }
});

$("custom-media-button").addEventListener("click", async () => {
  const description = $("custom-event-description").value.trim();
  if (!description) {
    toast("Describe the simulated media first.");
    return;
  }
  ui.customMediaPending = true;
  if (ui.state) renderCustomEvent(ui.state);
  try {
    const body = await post("/api/custom-media", { description });
    $("custom-event-description").value = "";
    toast(body.message || "Generated media queued.");
  } catch (error) {
    toast(error.message);
  } finally {
    ui.customMediaPending = false;
    if (ui.state) renderCustomEvent(ui.state);
  }
});

$("age-filter").addEventListener("change", (event) => {
  ui.filters.age = event.target.value;
  if (ui.state) renderProfiles(ui.state);
});

$("race-filter").addEventListener("change", (event) => {
  ui.filters.race = event.target.value;
  if (ui.state) renderProfiles(ui.state);
});

$("impact-candidate-select").addEventListener("change", (event) => {
  ui.impactCandidate = event.target.value;
  if (ui.state) renderCandidateImpact(ui.state);
});

$("impact-mode-select").addEventListener("change", (event) => {
  ui.impactMode = event.target.value === "final" ? "final" : "immediate";
  if (ui.state) renderCandidateImpact(ui.state);
});

$("network-event-select").addEventListener("change", (event) => {
  ui.networkEventId = event.target.value;
  ui.networkEventPinned = true;
  ui.networkRenderKey = null;
  if (ui.state) renderSocialNetwork(ui.state);
});

$("social-network-canvas").addEventListener("click", (event) => {
  const canvas = event.currentTarget;
  const bounds = canvas.getBoundingClientRect();
  const x = (event.clientX - bounds.left) * canvas.width / bounds.width;
  const y = (event.clientY - bounds.top) * canvas.height / bounds.height;
  const nearest = ui.networkHitNodes
    .map((row) => ({ row, distance: Math.hypot(row.x - x, row.y - y) }))
    .filter(({ row, distance }) => distance <= row.radius)
    .sort((a, b) => a.distance - b.distance)[0]?.row;
  if (!nearest) return;
  const node = nearest.node;
  const flags = nearest.eventFlags;
  const roles = [
    flags.isDirect ? "direct viewer" : flags.isLineage ? "lineage viewer" : null,
    flags.isActor ? flags.replied ? "authored reply" : "shared event" : null,
    flags.isRecentlyActive ? "recent network activity" : null,
    flags.isLuna ? flags.lunaPublic ? "Luna public action" : flags.lunaReacted ? "Luna private reaction" : "Luna delegate" : null,
  ].filter(Boolean).join(" · ") || "no selected-event action";
  $("network-node-detail").textContent = `${node.id} · ${clean(node.persona_id || "unassigned persona")} · opinion ${Number(node.opinion || 0).toFixed(3)} · turnout ${pct(node.turnout_probability)} · degree ${number(node.degree)} · ${number(node.exposures)} exposures (${number(node.political_exposures)} political) · ${number(node.posts)} posts (${number(node.replies)} replies, ${number(node.reshares)} reshares) · ${roles}`;
});

$("profile-list").addEventListener("toggle", (event) => {
  const card = event.target.closest?.("details.persona-card");
  if (!card?.dataset?.personaId) return;
  if (card.open) ui.openProfileIds.add(card.dataset.personaId);
  else ui.openProfileIds.delete(card.dataset.personaId);
}, true);

fetchRecordedRuns();
setInterval(fetchRecordedRuns, 5000);
fetchState();
