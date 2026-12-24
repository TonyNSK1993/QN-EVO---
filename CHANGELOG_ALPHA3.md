# QN-EVO V6.0-alpha3

## Steering
- Replaced the mean of `state[16:32]` and positive/negative word lists with a reproducible sparse projection from the full state vector to vocabulary logits.
- Each nonzero vector axis creates signed logit shifts over its fixed token subset; zero state leaves logits unchanged.
- Steering diagnostics report dimensions used, maximum applied shift, changed-logit count, and first-logit delta.
- Updated Control Center settings and profile restore to remove semantic token lists.

## QN World
- QN now spawns at the center of a carved clearing called `echo_clearing`; four inhabitants are seeded nearby and population grows from 8 to 12.
- White inhabitants periodically emit songs. Any inhabitant death emits a `death_roar`.
- A continuous hearing pass queues sounds heard within 10 cells, including through walls, until the next model observation. The observation only receives sound type, source, distance, and age/count; it does not receive hidden health or need state.
- Added sound events to world logs, QN perception, and the observer map.

## Validation
- Python modules parse successfully.
- A fake-model probe confirmed a zero vector leaves logits unchanged and signed state values change logits in both directions.
- A world smoke check confirmed a song at 10 cells is heard outside the 4-cell visual radius.
- GGUF runtime behavior and Windows startup still need confirmation on the target machine.
