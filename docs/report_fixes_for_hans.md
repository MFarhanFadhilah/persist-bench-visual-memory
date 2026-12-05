# Report fixes to make by hand

The course does not allow GenAI to write report text. Every prose edit an AI-assisted session made to
`report/main.tex` was reverted on 4 Dec 2026, so `report/main.tex` is again the human-written version added in
`c8d32eb`. This file lists **facts only**, so the authors can write the text themselves. It contains no ready-made
sentences. Line numbers refer to `report/main.tex` at the commit that adds this file. Each item names its TODO.

## 1. Reverted AI edits

| # | Where | Reverted change (commit) | Fact to state | Why | Owner · TODO |
|---|---|---|---|---|---|
| R1 | lines 52, 56 (title block, short authors) and 934 (Author contributions) | "Jong" → "Jeong" (`92efcaf`) | The author's surname is **Jeong**: git author `Jiwon Jeong <jj835@cornell.edu>`, NetID jj835 | The printed name is misspelled in three places | Jiwon · T59 |
| R2 | line 656 (§6.2, balanced screen), the sentence "Counted per case, …" | the per-case count, its rule and a caveat sentence with `Table~\ref{tab:balanced}` (`25f1a0c`) | Per case, count the seeds in place at ×0.1794 and at ×1.0. In place means Hans's E2 rule: present in ≥ half the hidden frames, and hidden IoU ≥ 0.15, the rule Table 4 also uses. Result: **5 improved, 8 unchanged, 5 worse** of 18. Source: `experiments/07_translation_downscaling/scripts/e2c_per_case.py` → `results/e2c_per_case.csv`. Per-case counts are not per-generation counts (Table 3, `\ref{tab:balanced}`): one seed changing moves a case | The printed 8 / 8 / 2 has no rule behind it (tallied 30 Nov from per-cell totals; T35) | Hans · T60 |

## 2. Draft text that prints in the PDF

`\drafttrue` (line 38) makes every `\todo{…}` print in red brackets. There are no placeholder figures
(`\placeholderfig` is defined but unused).

### Hans
| Line | Section | Prints | Facts / pointer | TODO |
|---|---|---|---|---|
| 635 | §6.2 Results, "Case studies" | "[TO DO for next review: this paragraph conflicts with the E3P runs …]" | The case-study numbers are the 15 Nov camera-units run: ×0.1794 at **seed 0** only (`prereg/hans_e1_PREREG.md` lines 99–124). At seeds 1 and 2, ×0.1794 kept the tower in place (hidden IoU 0.35 and 0.26; same prereg, line 434). E3P used seeds 1 and 2 (0.41 and 0.28), not seed 0 (`prereg/E3P.md` lines 28–32, 112). The note must be resolved or removed before submission | T65 (T24 was closed as won't do, but the note still prints) |
| 943 | Reproducibility | "[Add the repository URL if it is to be shared.]" | The course takes code as a Google Drive folder. Repository: `https://github.com/MFarhanFadhilah/persist-bench-visual-memory`. Tag `v1.0-report` does not exist yet | T25 |
| 967 | Appendix A, row "Path length across the archive" | "[file]" | §5.4 is exploratory, with no pre-registration; its code and output are in `experiments/06_path_length_archive/` | T19 |

### Jiwon
| Line | Section | Prints | TODO |
|---|---|---|---|
| 139 | §1 Introduction | "[If attention is logged on a downscaled generation, state whether the intervention also restores input-object tracking.]" | T23 |
| 881 | §8.2 Future Directions | "[Confirm the source of the rotation-only generation (deck slide 5).]" (E3I amendment 9b) | T20 |
| 888 | §8.2 Future Directions | "[Add a one-line preliminary result.]" (E3J / E3W) | T30 |

### All three
| Line | Section | Prints | TODO |
|---|---|---|---|
| 938 | Author contributions | "[All three: confirm this division.]" | T14 |
| 38 | preamble | `\drafttrue`: switching it to `\draftfalse` hides every note above. Do this last, once the notes are resolved | T62 |

## 3. Title block, abstract, length

- **NetIDs:** present for all three authors (mff64, jj835, sh2769).
- **E-mails:** missing for all three; there is no `\email{…}` in the title block. The fields to add:
  - Muhammad Farhan Fadhilah: `mff64@cornell.edu` (from the NetID; no Cornell address appears in git).
  - Jiwon Jeong: `jj835@cornell.edu` (git author).
  - Shifeng Hong: Shifeng chooses whether to add one (the address in `prereg/E3U.md` is redacted, T53).
  - Owner: all three, each their own · T61.
- **Abstract:** 199 words (limit 300).
- **Length:** the rebuilt PDF has 13 pages. The body runs to page 10, the references start on page 10 and the
  appendices on page 11 (guideline: about 10 pages).
- **Template:** ACM `acmart` (`sigconf,nonacm`).

## 4. Other facts the team may want in the text (each was an AI-drafted edit that was never committed)

| # | Where | Fact | Source | Owner · TODO |
|---|---|---|---|---|
| F1 | §7.3, the sentence ending "visible permanence fell by 0.055" | The registered guardrail for visible permanence is ≥ −0.05; the observed −0.055 fails it | `experiments/08_scaling_ablations/results/p6_verdict.txt` line 3 | Hans · T64 |
| F2 | Author contributions | Shifeng owned E3P amendment 3 (blocks 9–14 and what they need; §7.4) | `prereg/E3P.md` lines 162–166 | Shifeng confirms · T21 |
| F3 | Appendix A, Hans's rows | The "Phases 3–4" row is the Depth check and Phase 4 (Time-to-Move Phase 3 is not used). The registration file is `prereg/hans_e1_PREREG.md`, not `notebooks/hans_e1/PREREG.md`. The logistic regression in §7.2 is exploratory | `docs/path_map.md`; prereg headings "Depth check", "Phase 4", "Exploratory, NOT pre-registered: path and depth as separate predictors" | Hans · T18, T19 |
| F4 | an appendix | The course requires the GenAI use to be acknowledged in an appendix | [`docs/genai_use.md`](genai_use.md) | all · T63 |
| F5 | an appendix or Reproducibility | Links to code collected online | [`docs/code_sources.md`](code_sources.md) | all · T63 |

## 5. Shifeng's items (checked 4 Dec 2026 against `report/main.tex` @ `3f1a669`)

Facts only, for Shifeng to write by hand. Line numbers are `report/main.tex` @ `3f1a669`; the TODO entries quote
older numbers.

### T51: blocks 9–14 and the seed

What the data say (lost case `vwTFM`, step-10 previews; `experiments/09_blockwise_camera/results/e3p_results.json` and
`e3p_h3_results.json`):

| Claim | Seed 1 | Seed 2 |
|---|---|---|
| 9–14 **needed** (`ex_b09-14` not in place) | yes (0.00) | yes (0.00) |
| 9–14 **enough** alone (`win_b09-14` in place) | yes (0.41) | no (0.00) |
| 0–14 enough (`pre_b00-14`) | yes (0.30) | no (0.01) |
| 9–20 enough (`win_b09-20`) | yes (0.36) | no (0.00) |
| block 18 needed (`ex_b18` not in place) | no (0.41) | no (0.25) |
| 15–20 needed (`ex_b15-20` not in place) | no (0.76) | yes (0.02) |

So "needed" holds at both seeds; "enough on its own" and "mainly / most strongly in 9–14" rest on seed 1. At seed 2
only all 30 blocks (`units`, 0.28) placed the tower. Lines that state 9–14 without the seed: 76 (abstract, "acts
mainly in blocks 9--14"), 166–167 (contributions), 210 (§2, "most strongly in blocks 9--14"), 831 (§7.4 discussion,
"strongest in blocks 9--14"), 873–874 (§8.1, "strongest in the same middle blocks"), 900 (§8.1, "acts mainly through
blocks 9--14"), 942 (§8.2, "acts mainly in blocks 9--14"). Line 147 (§1) gives the necessity reason ("scaling every
block except these does not keep the lost tower in place"), which holds at both seeds. Table 6 (relation to prior work): 1116 ("Placement acts mainly through blocks
9--14") and 1120 ("found blocks 9--14"). Already caveated: 823–826 (§7.4), Table 4's caption (seed 1), 910–911 (§8.1),
and the caption of `fig:app-blocks` (1184–1185, names seed 2).

### T19: §8.2's residual-stream paragraph (lines 950–961)

- Object direction (5–140 of 1,536 channels; 0.48 at block 17): exploratory, no pre-registration, one clip, one seed
  (`experiments/10_residual_stream/object_direction/`).
- Head circuits (block 18, heads 5, 8, 11; writes against the direction): exploratory, no pre-registration, one clip,
  one seed, group means rather than tokens (`head_circuits/`).
- Direction removal (blocks 12–23): pre-registered (`prereg/E3U.md`, stage 1). Registered decision: the rule is not
  met, because the near-ring control also fell below 50%; stage 2 was not run. The "selective edit" in lines 959–961
  is the follow-up proposed in the prereg, not registered.
- The paragraph currently says "a parallel interpretability analysis" and does not use the word exploratory; the
  E3J paragraph above it does (line 946).
- T18's Appendix A table no longer exists: Appendix A is now case selection (lines 1017–1080). There is no table of
  pre-registrations in the report to add E3U to.

### T14 / T21: Author contributions (lines 1001–1002)

- The line now reads that S. Hong ran the residual-stream and head-level analyses (§8.2) and designed the block-18
  and blocks 15–20 conditions (§7.4). No `[All three: confirm]` note is left.
- Amendment 3 record (`prereg/E3P.md` lines 162–231): owner Shifeng; H3 (block 18 / blocks 15–20) is Hans's
  hypothesis from his `E2-H3.md` draft; Shifeng registered the amendment (`7bc56cb`), ran the 9 previews on
  `vmem-e3m` (30 Nov 00:16–01:40 UTC) and read the result.
- E3U (§8.2, the direction removal) is a generation experiment Shifeng ran (4 clips, 19 Nov), not only an analysis.

### T61: e-mail in the title block

Shifeng chose to redact the address in `prereg/E3U.md` (T53). Whether to print one in the title block is separate.

### T63: GenAI appendix, Shifeng's facts

[`docs/genai_use.md`](genai_use.md): all 12 of Shifeng's own commits carry a Claude co-author line; the §8.2 analyses
were done with Claude (Claude Code), as the old contributions paragraph said. The 4 Dec additions (the E3U readout
script, the E3P amendment-3 results file, the `Clip.load` merge and this section) were made in a Claude Code session.
