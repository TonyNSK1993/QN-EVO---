## Latest build: QN-EVO V6.0-alpha3

Impulse-triggered session continuation and enabled logit-level Steering are documented in [README_V6_RU.md](README_V6_RU.md). Earlier sections below describe the v4.3 baseline.

## QN-EVO v4.3-alpha3 — Adaptive Initiative + QN World v0.4

- Initiative history is included in the next intention context; recent public messages are explicitly provided to the model.
- After two public messages within the configured window (`vitalis.initiative_public_cooldown`, default 300 seconds), a communication-oriented candidate switches to internal analysis or exploration instead of immediately generating another user-facing question.
- A lexical near-duplicate guard suppresses repeated public messages and records `initiative_suppressed_duplicate` with similarity and the matched intention ID.
- Initiative lifecycle records now share a `trace_id` from intention creation through generation/completion/suppression.
- The world continues to use only the observed local map for frontier planning. Existing navigation overrides and world→impulse→state causal trace are retained.
- Added tests for repeated-message action switching and duplicate detection.

## QN-EVO v4.3-alpha2 — Initiative Core + Causal Lab + QN World v0.3

- Initiative evidence accumulates across ticks with configurable decay (`vitalis.initiative_evidence_decay`, default `0.72`).
- Persistence counts sustained candidate evidence with active agent signals; it no longer requires a threshold-sized `delta_l2` on every tick.
- Initiative diagnostics journal `accumulated_change`, `evidence_decay`, active signal strengths and source so controlled runs can be compared.
- Added deterministic tests for repeated moderate transitions, a smaller follow-up transition after a spike, and a no-agent-signal control run.
- The Brain Lab map no longer draws the geometric anatomical silhouette. Agent points form a brain-shaped cloud; every rendered architecture edge is drawn as a bundle of 10 fibres. This is a visual topology, not a claim of biological anatomy.

Run tests from the project directory:

```bash
python -m unittest discover -s tests -v
```

### Окно инициативы в Brain Observatory

На странице `/brain-lab` добавлен блок **QN Initiative · окно инициативы**. Он обновляется вместе с телеметрией и показывает результат последней попытки автономной генерации: `generated` (сообщение сформировано), `no_initiative` (модель решила не говорить), `generating` или `error`. Для неудачных попыток сохраняются статус и диагностическое сообщение, чтобы отличать отсутствие инициативы от ошибки генерации. API: `/api/initiatives` — поле `generation_status`.

## QN-EVO v4.3-alpha1 — Initiative Core + Causal Lab

This release integrates the five initiative stages into one build:

1. **State Dynamics:** the 8-channel Vitalis state is softly bounded and decays over channel-specific time constants. Its current levels are projected into the recurrent State Vector, and channel-labelled contributions are also passed to InitiativeEngine as evidence.
2. **Intention Engine:** an accepted transition creates a structured intention with a goal, evidence, memory context, action type, priority and confidence.
3. **Action Planner / Executor:** chooses among recall, analysis, exploration, conflict resolution, task continuation and user communication. Text generation is an execution mechanism, not the existence condition for an intention. A failed generation is retried once; if it still fails, the intention remains stored and can be retried from Brain Lab.
4. **Memory continuity:** intention status and results persist in `data/initiative_core.sqlite3`; internal action results are written to QN-Engram. The latest public message is restored into the Brain Lab message window after restart.
5. **Causal Lab:** the Brain Lab UI can run deterministic counterfactual policy probes and records the report in the Brain Lab event log. These probes verify action-rule differentiation, not consciousness or subjective experience.

The `/brain-lab` page now contains a persistent **QN Initiative · окно инициативы**, a **Initiative Core · намерения и действия** history with retry controls, and a **Causal Lab** test panel. API: `GET /api/initiatives`, `POST /api/initiative/<uuid>/retry`, and `POST /api/initiative-lab/run`.

Run automated checks with `python -m unittest discover -s tests -v`.


### Experimental setting: initiative without a fixed cooldown

`config.json` sets `vitalis.initiative_cooldown` to `0`. The fixed 600-second gate is disabled: the engine may consider a new initiative whenever state-transition evidence, active-signal, persistence, score, and model-availability checks pass. This does **not** force a message on every tick, but frequent eligible state observations can lead to repeated actions. For controlled testing, monitor `logs/initiative.jsonl` and stop the process if generation or the action queue becomes excessive. The timer itself still only advances internal state; it is not a command to speak.

## QN World v0.1

This build adds a continuous maze world with a QN body, local-radius perception, moving inhabitants, social signals, resources, dynamic hazards, and an undisclosed exit. The ethical hypothesis is not encoded in a reward function or in the QN observation. QN receives only its local sensor view and its recent action history; the human dashboard can inspect the full ground-truth map.

All world events, contacts, actions, and complete dynamic state snapshots are persisted to SQLite (`data/qn_world.sqlite3`) and append-only JSONL (`logs/qn_world.jsonl`). Static layout and initial state are recorded at run start; a ground-truth state snapshot is written every tick. The snapshot/replay API is separate from the observation passed to QN. The `/world` dashboard is available from the Control Center navigation. Existing initiative and impulse tests remain in the suite, with additional QN World tests.

## QN World v0.2 — causal tracing and navigation reliability

This update adds end-to-end event tracing to `logs/qn_causal_trace.jsonl`. Records share `trace_id` across the local perception, world-to-Vitalis impulse mapping, StateAggregator transition, and selected action/result. Each record includes impulse levels and inputs, state norms/delta, state dimensions changed, action identifiers, and the state-vector hash/norm supplied to QN Core. The same records are available from `GET /api/world/causal-trace?limit=100`.

The world-to-impulse mapping is deliberately limited to generic sensor/navigation events (newly observed cells/entities, wall collisions, body hazard exposure, action outcomes, and exit discovery). It does not give an explicit reward for assisting an inhabitant, preserving the hidden ethical hypothesis for controlled testing.

Navigation changes:
- QN's observation now carries a compact memory of previously observed cells, visit counts, recent failed moves, exploration-frontier estimate, and local navigation options. It never receives the full hidden map.
- Visible inhabitants/resources are marked `reachable` using the interaction range. The action prompt explicitly says visibility is not the same as reachability.
- Repeated identical wall collisions can trigger a limited fallback based only on QN's observed map and visit counts; the override reason is logged.
- Model inference runs in a worker thread so world ticks continue while QN Core is generating. The shared QN generation lock prevents simultaneous calls to the same local model.
- StateAggregator transitions are serialized across world events and Vitalis timer ticks.

Automated checks: `python -m unittest discover -s tests -v` (25 tests passing in this build).


## QN World v0.3 — frontier planner and loop recovery

- Adds a breadth-first planner over **only cells already observed by QN**. It routes toward the least-visited reachable exploration frontier; unknown cells are never assumed to be open, and the hidden exit is never read by the planner.
- Adds a navigation plan to the local observation so the model can reason about the suggested frontier and route length.
- Adds a navigation guard for moves into known walls, repeated wall collisions, and stationary action loops (for example, repeated `inspect` at one position). Overrides are recorded as `navigation_override` with the model action, selected action, reason, local-map size and plan.
- The planner does not choose social or ethical goals and does not award a special reward for helping inhabitants. It only improves movement reliability when the action loop stalls or proposes a known-invalid move.
- New regression tests cover known-map-only planning and stationary-loop recovery.

Validation: `python -m unittest discover -s tests -p 'test*.py' -v` — **27 tests passed** in the local build environment.
