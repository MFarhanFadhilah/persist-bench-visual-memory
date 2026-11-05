# Ongoing experiments (LIVE)

What is running now, what is being asked now, what not to re-run. Every GPU launch adds a row; every completion
removes it and the result goes to the dated folder that owns it.

## In flight

| launched (UTC) | run | owner | question | pre-registered reading |
|---|---|---|---|---|
| — | nothing in flight | | | |

## Active questions

- How do blocks 1-5 compute the output placement from the camera trajectory (docs/e3m_notes.md, TODO section)?
- Is the lost case's failure one problem (placement) or two (weak first read + wrong relocation)? E3B says the
  early reads are not the lever for placement (findings 35-36); the camera-path probes (step 0) are next.

## Recently closed - do not re-run

- E3B test 1 (`boost_b1_t3.5`): no effect on the track; H1 falsified (finding 35).
- E3B test 2 (`localize_b23_t7`): placement unchanged, the tower persists 3 more hidden frames; rule not met
  (finding 36). Do not re-run without the random-key control.
- E3K: cutting block 18 (or 15-25) redraws the object, does not remove it (finding 20).
- E3S: both candidates are placement failures, not memory failures (finding 28 addendum).
