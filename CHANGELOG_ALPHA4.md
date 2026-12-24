# QN-EVO v4.3-alpha4

## Added
- Persistent SQLite hypothesis/experiment registry (`qn/learning/hypothesis_engine.py`).
- API to create hypotheses, plan/start experiments, append observations and evaluate results.
- Evaluation is rejected unless an experiment is running and has at least one recorded observation.
- Confidence changes are bounded; outcomes distinguish supported, rejected and inconclusive.
- Brain Lab event records for hypothesis creation, experiment planning and evaluation.
- Regression tests for lifecycle invariants.

## Notes
- The registry does not autonomously invent measurements; an experiment runner or caller must supply actual observations.
- `supported` means supported by the recorded experiment, not proven universally true.
- Existing Brain Lab remains a schematic mapping of QN populations onto a brain-like 3D canvas, not an anatomical human-brain model.

## Neural Space UI update
- Replaced the schematic circular connectome layout with a node-and-edge brain-shaped canvas visualization.
- Removed pause control and automatic camera rotation; neural activity animation remains active.
- Added mouse rotation, wheel zoom, reset, flow toggle and fullscreen controls.
- Note: this view currently uses demo-generated geometry and edges; integration with the live FlyConnectome graph is still a separate step.


## Causal decision logging update
- Added durable `qn_generation_started` records with the exact prompt, observation snapshot, recent episodes, Vitalis impulse levels, and the full StateAggregator input vector/hash.
- Added `qn_generation_completed` records with raw model output, inference duration, tick age, and prompt hash.
- Added `qn_decision_parsed` records to distinguish JSON parsing from fallback text matching and preserve the model-selected action before navigation overrides.
- Added `qn_action_selected` records with the actual executed action, override reason, and pre-action world snapshot.
- Expanded `autonomous_decision_completed` and `world_causal_trace` evidence with prompt, observation, vector, model output, selected/executed action and result.
- Diagnostic generation/parse events are written to the durable world journal only; they are not bridged back into the swarm, avoiding logging-only feedback into state dynamics.
- Validation: 37 existing tests passed; Python syntax compilation passed.
