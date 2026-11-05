# Ongoing experiments (LIVE)

What is running now, what is being asked now, what not to re-run. Every GPU launch adds a row; every completion
removes it and the result goes to the dated folder that owns it.

## In flight

| launched (UTC) | run | owner | question | pre-registered reading |
|---|---|---|---|---|
| 2026-11-05 ~17:45, relaunched after an OOM fix | E3B `localize_b23_t7` + `boost_b1_audit_s0` (`configs/e3b_boost.yaml`, lost case) | Jiwon | does localising and lifting the early read of the input object at blocks 2-3 (steps 0-9) keep the tower in place? | helps if the SAM2 track's IoU with the requested footprint over frames 4-14 rises by >= 0.15 and >= 2 more hidden frames hold the object (prereg/E3B.md, amendments 1-4) |

## Active questions

- How do blocks 1-5 compute the output placement from the camera trajectory (docs/e3m_notes.md, TODO section)?
- Is the lost case's failure one problem (placement) or two (weak first read + wrong relocation)? E3B test 1 says
  the first read is not the lever (finding 35); test 2 pending.

## Recently closed - do not re-run

- E3B test 1 (`boost_b1_t3.5`): no effect on the track; H1 falsified (finding 35).
- E3K: cutting block 18 (or 15-25) redraws the object, does not remove it (finding 20).
- E3S: both candidates are placement failures, not memory failures (finding 28 addendum).
