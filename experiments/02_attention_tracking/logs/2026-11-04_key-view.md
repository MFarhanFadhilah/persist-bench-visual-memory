# Key view - where the input object's information goes, per region

- **Owner:** Jiwon · **Started:** 2026-11-04 · **Status:** closed (superseded per token by E3R)
- **Question:** seen from the key side, which regions of both videos read the input's object, at every block?
- **Pre-registration:** analysis of E3M data, no new clips.
- **Results:** at block 3, 84% of what the input object gives out stays inside the input video (the object reads
  itself in other frames ~20x); at block 18 more than half goes to the generated video, kept putting 30% into the
  generated object regions (hidden object 7.8x) against lost's 10% (0.3x). Verified only by the readout matching the
  printed sums. This motivated E3R: the reverse direction existed only per region.
- **Findings:** 23 in `docs/e3m_notes.md`.
- **Files:** `scripts/key_view.py` -> `analysis/key_view.json` (the E3M site's item 4.1).
