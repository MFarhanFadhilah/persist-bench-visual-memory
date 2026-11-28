"""hans_e1: draw the Time-to-Move Phase 3 cases (PREREG.md, "Time-to-Move Phase 3", Cases). No GPU, no media.

Pool, as counted on the Mac on 23 Nov 2026 (68 cases):
  - every case in the candidate tables below, minus dev.csv and the Test candidates;
  - static only;
  - its source video not used by any hans_e1 file, scanned at commit USED_AT, the last commit before Phase 3 was
    registered. Phase 3's own files name the dev cases, so the scan must not see them. The three CPU-only
    analysis tables, which list every archive case, are left out.
The 5 dev cases are the static dev.csv cases whose video is unused (the registration lists them; checked here).

One case per source video, among the 24 and their alternates: spare cases from a dev case's video are dropped,
then the pool is shuffled with seed 5787 and the first case of each video is kept.

Stratum, from ReCamMaster's archive result in Guangzhao's per_case_scores.csv (used only to choose cases):
  lost  hidden-frame object permanence < 0.5, or hidden-frame motion continuity missing;
  kept  otherwise.
Each stratum is shuffled with the same generator (lost first, then kept, each sorted by uid first). The first 14
lost and 5 kept are drawn, and the rest are alternates in order. If a stratum runs short, the other stratum's next
cases are drawn instead, and the shortfall is printed. The dev cases get a stratum too, for dev replacements.

The output holds no score, only the stratum label.

    python notebooks/hans_e1/select_p3.py --scores ~/Downloads/per_case_scores.csv
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
REPO = HERE.parent.parent
SEED = 5787
N_DRAW = {"lost": 14, "kept": 5}
LOST_BELOW = 0.5
USED_AT = "fdcea9b"                     # last commit before "Register TTM Phase 3" (a1c0dde)
SCANNED = {".csv", ".yaml", ".ipynb", ".py", ".md"}
ANALYSIS = {"archive_camera_paths.csv", "start_offsets.csv", "camera_paths.csv"}
CANDIDATE_TABLES = [f"data/cases/{f}" for f in (
    "dev.csv", "contrast_cases.csv", "human_check_40.csv", "rebuild_list.csv", "request_46.csv",
    "gen3c_manifest.csv", "matching_variables.csv", "selection_manifest.csv")] + [f"notebooks/hans_e1/{f}" for f in (
    "step5_cases.csv", "step5b_cases.csv", "e2c_cases.csv", "e2c_selection.csv", "short_path_failures.csv")]
DEV_TABLE = "data/cases/dev.csv"
TEST_TABLE = "data/cases/test_candidates.csv"
REGISTERED_DEV = [
    "Science_Technology_ZliGc5gke4A_0000002_obj_0000", "Travel_Events_2CSiJw4a0-Y_0000048_obj_0000",
    "Science_Technology_NCV9Zaha1uY_0000035_obj_0016", "People_Blogs_cj9lsW8a3RA_0000060_obj_0012",
    "Film_Animation_-z6sQledZC0_0000022_obj_0022"]
UID = re.compile(r"(?<![A-Za-z0-9_-])([A-Z][A-Za-z0-9_-]*?_\d{7}_obj_\d{4})(?![0-9])")
SUFFIX = re.compile(r"_\d{7}_obj_\d{4}$")


def video_id(uid: str) -> str:
    return SUFFIX.sub("", uid)


def uids_in(text: str) -> set[str]:
    return set(UID.findall(text))


def used_at(rev: str, repo: Path = REPO) -> set[str]:
    """Every uid named in a hans_e1 file at commit `rev`, except the analysis tables."""
    git = ["git", "-C", str(repo)]
    names = subprocess.run(git + ["ls-tree", "-r", "--name-only", rev, "notebooks/hans_e1"],
                           capture_output=True, text=True, check=True).stdout.split()
    used: set[str] = set()
    for name in names:
        p = Path(name)
        if p.suffix in SCANNED and p.name not in ANALYSIS:
            used |= uids_in(subprocess.run(git + ["show", f"{rev}:{name}"], capture_output=True, text=True,
                                           errors="ignore", check=True).stdout)
    return used


def candidates(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """table, uid, subset for every row of the candidate tables (first table's subset wins)."""
    rows = [pd.DataFrame({"table": name, "uid": t["uid"],
                          "subset": t["subset"] if "subset" in t else "?"}) for name, t in tables.items()]
    return pd.concat(rows, ignore_index=True)


def pools(cands: pd.DataFrame, used: set[str], test: set[str]) -> tuple[list[str], list[str]]:
    """(dev uids, spare uids), both static, not used, not reserved, from videos neither used nor Test."""
    used_v, test_v = {video_id(u) for u in used}, {video_id(u) for u in test}
    c = cands[~cands["uid"].isin(used | test) & (cands["subset"] == "static")]
    c = c[~c["uid"].map(video_id).isin(used_v | test_v)]
    dev_all = set(cands.loc[cands["table"] == DEV_TABLE, "uid"])
    dev = list(dict.fromkeys(c.loc[c["table"] == DEV_TABLE, "uid"]))
    spare = sorted(set(c["uid"]) - dev_all)
    return dev, spare


def one_per_video(spare: list[str], dev: list[str], rng: np.random.Generator) -> list[str]:
    taken = {video_id(u) for u in dev}
    s = [u for u in sorted(spare) if video_id(u) not in taken]
    s = [s[i] for i in rng.permutation(len(s))]
    keep, seen = [], set()
    for u in s:
        if video_id(u) not in seen:
            seen.add(video_id(u))
            keep.append(u)
    return sorted(keep)


def strata(uids: list[str], scores: pd.DataFrame) -> pd.Series:
    """'lost' / 'kept' per uid from ReCamMaster's static archive rows; a uid without a row raises."""
    r = scores[(scores["method"] == "recammaster") & (scores["subset"] == "static")].set_index("uid")
    missing = [u for u in uids if u not in r.index]
    if missing:
        raise ValueError(f"no ReCamMaster archive row for {missing}")
    r = r.loc[uids]
    lost = (r["object_permanence_invisible"] < LOST_BELOW) | r["motion_continuity_invisible"].isna()
    return pd.Series(np.where(lost, "lost", "kept"), index=uids)


def draw(spare: pd.Series, rng: np.random.Generator, n_draw: dict[str, int] = N_DRAW) -> tuple[pd.DataFrame, dict]:
    """Ordered list per stratum; the first n are drawn. Returns (rows, shortfall per stratum)."""
    order = {}
    for s in n_draw:
        u = sorted(spare.index[spare == s])
        order[s] = [u[i] for i in rng.permutation(len(u))]
    short = {s: max(0, n - len(order[s])) for s, n in n_draw.items()}
    take = dict(n_draw)
    for s, k in short.items():
        if k:
            other = next(o for o in n_draw if o != s)
            take[s] -= k
            take[other] += k
    rows = [{"uid": u, "source": "spare", "stratum": s, "rank": i + 1,
             "role": "drawn" if i < take[s] else "alternate"}
            for s in n_draw for i, u in enumerate(order[s])]
    return pd.DataFrame(rows), short


def select(cands: pd.DataFrame, used: set[str], test: set[str], scores: pd.DataFrame,
           seed: int = SEED) -> tuple[pd.DataFrame, dict, dict]:
    rng = np.random.default_rng(seed)
    dev, spare = pools(cands, used, test)
    n_pool = len(spare)
    spare = one_per_video(spare, dev, rng)
    rows, short = draw(strata(spare, scores), rng)
    dev_rows = pd.DataFrame({"uid": dev, "source": "dev", "stratum": strata(dev, scores).values,
                             "rank": range(1, len(dev) + 1), "role": "drawn"})
    out = pd.concat([dev_rows, rows], ignore_index=True)
    return out, short, {"pool": n_pool, "one_per_video": len(spare)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, required=True, help="Guangzhao's per_case_scores.csv (never commit)")
    ap.add_argument("--used-at", default=USED_AT)
    ap.add_argument("--out", type=Path, default=HERE / "p3_selection.csv")
    a = ap.parse_args(argv)
    read = lambda p: pd.read_csv(REPO / p, dtype=str, keep_default_na=False)  # noqa: E731
    cands = candidates({p: read(p) for p in CANDIDATE_TABLES})
    test = set(read(TEST_TABLE)["uid"])
    out, short, n = select(cands, used_at(a.used_at), test, pd.read_csv(a.scores))
    dev = out.loc[out["source"] == "dev", "uid"].tolist()
    if dev != REGISTERED_DEV:
        raise SystemExit(f"dev cases {dev} differ from the registration's {REGISTERED_DEV}")
    out.to_csv(a.out, index=False)
    sp = out[out["source"] == "spare"]
    print(f"pool {n['pool']} static spare cases; {n['one_per_video']} after one case per video (dev videos out)")
    print("spare per stratum:", sp.groupby("stratum").size().to_dict(),
          "| drawn:", sp[sp["role"] == "drawn"].groupby("stratum").size().to_dict())
    print("dev per stratum:", out[out["source"] == "dev"].groupby("stratum").size().to_dict())
    print("shortfall:", {s: k for s, k in short.items() if k} or "none")
    print(f"wrote {a.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
