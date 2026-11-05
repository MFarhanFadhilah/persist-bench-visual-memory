# experiments/

One folder per experiment or analysis, **per person, by date**: `experiments/<person>/YYYY-MM-DD_<slug>/`. Each folder
co-locates everything about that piece of work - the run log, the analysis scripts, and (small) figures - so the
"what / why / how / what happened" lives in one place. The model code stays in `vmem/`, configs in `configs/`,
pre-registrations in `prereg/`; a folder here points at them. Outputs (clips, maps, tracks, page data) never live
here: they stay under `$E3M_RESULTS` (see `vmem_paths.py`) and the bucket.

```
experiments/
├── README.md                 this file
├── _log-conventions.md       what a log.md records
├── ongoing_experiments.md    LIVE ledger: what is running now, what is being asked now, what not to re-run
├── vmem_paths.py             shared locations for the analysis scripts (from the environment)
├── jiwon/                    ablation & evaluation: E3M -> E3K/E3S -> E3R -> E3B
│   ├── README.md             index of Jiwon's folders and every script in them
│   └── YYYY-MM-DD_<slug>/
│       ├── log.md            the record (per _log-conventions.md)
│       ├── scripts/          the scripts behind the numbers (each with a one-line _paths.py shim)
│       └── figures/          optional, small
├── shifeng/                  attention (see shifeng/README.md)
└── hans/                     data & splits (see hans/README.md)
```

Naming: `YYYY-MM-DD_short-slug/`, the date the work started; one folder may cover a tightly related group of runs
(a logging run plus its analysis), not unrelated work from the same week. Findings keep their numbers in
`docs/e3m_notes.md`, the chronological notebook; a log.md says which findings it owns and links there.

Running a script: `cd` anywhere, set `E3M_RESULTS` (and `E3M_MEDIA`, `SAM2_CHECKPOINT` where needed), then
`python experiments/<person>/<date>_<slug>/scripts/<script>.py`.
