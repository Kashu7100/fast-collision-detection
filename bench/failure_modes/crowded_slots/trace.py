#!/usr/bin/env python3
"""Never qualified or missed? Splits the queries of the first crossing, at the last search before it.

    python bench/failure_modes/crowded_slots/trace.py .build/crowded-slots-out/trace bvh8k4 6

Takes the pairs between the two sheets whose coplanarity volume changes sign from search s to s + 1 in the
reference run, and for each VT query vertex and EE owner edge asks, at search s, whether an opposing-sheet
entry is in the frozen oracle's Top-4, its Top-8, among all filtered pairs within r, and in each recorded
arm's list. All arms share bit-identical positions up to the first divergence, which the script checks.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score  # noqa: E402
import verify  # noqa: E402


def main():
    out, ref, s = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    d = np.load(out / f"{ref}.npz")
    q, tris, layer = d["q"], d["tris"], int(d["nv_layer"])
    newton_edges, det_edges = d["edges"], d["det_edges"].reshape(-1, 2)
    to_det = {tuple(sorted(e)): i for i, e in enumerate(det_edges.tolist())}
    sw = verify.swept(q[s], q[s + 1], tris, newton_edges, layer)
    vt_q = sorted({v for v, _, _ in sw["vt"]})
    ee_q = sorted({min(to_det[tuple(sorted(newton_edges[a]))], to_det[tuple(sorted(newton_edges[b]))]) for a, b, _ in sw["ee"]})
    print(f"{ref}: search {s} -> {s + 1}: {len(sw['vt'])} VT and {len(sw['ee'])} EE sign changes between the sheets; "
          f"{len(vt_q)} query vertices, {len(ee_q)} owner edges")

    # Frozen oracle, per query
    with tempfile.TemporaryDirectory() as tmp:
        b, qf = Path(tmp) / "in.bin", Path(tmp) / "q.txt"
        score.export(out / f"{ref}.npz", b)
        qf.write_text("".join(f"vt {v}\n" for v in vt_q) + "".join(f"ee {e}\n" for e in ee_q))
        rows = subprocess.run([str(score.ROOT / ".build/crowded-slots/score"), str(b), "0.0075", str(s), str(qf)],
                              check=True, capture_output=True, text=True).stdout.split()[1:]  # fmt: skip
    orc = {(k, int(i)): tuple(map(int, rest)) for k, i, *rest in (r.split(",") for r in rows)}
    for kind, qs in (("vt", vt_q), ("ee", ee_q)):
        o = np.array([orc[(kind, x)] for x in qs])
        print(f"  {kind.upper()} queries with an opposing-sheet entry: oracle Top-4 {int((o[:, 0] > 0).sum())}/{len(qs)} "
              f"(Top-4 slots on the query's own sheet: {int((o[:, 1] - o[:, 0]).sum())}/{int(o[:, 1].sum())}), "
              f"oracle Top-8 {int((o[:, 2] > 0).sum())}, all pairs within r {int((o[:, 3] > 0).sum())}")

    # Each recorded arm at the same search
    for f in sorted(out.glob("*.npz")):
        a = np.load(f)
        if not np.array_equal(a["q"][: s + 1], q[: s + 1]):
            print(f"  {f.stem}: positions differ before search {s + 1}; skipped")
            continue
        vt_off, ee_off = np.r_[0, np.cumsum(a["vt_n"])], np.r_[0, np.cumsum(a["ee_n"])]
        vt, ee = a["vt"][vt_off[s]:vt_off[s + 1]], a["ee"][ee_off[s]:ee_off[s + 1]]
        opp_vt = {int(v) for v, t in vt if (v >= layer) != (tris[t, 0] >= layer)}
        opp_ee = set()
        for e0, e1 in ee:
            lo, hi = min(e0, e1), max(e0, e1)
            if (det_edges[lo, 0] >= layer) != (det_edges[hi, 0] >= layer):
                opp_ee.add(int(lo))
        print(f"  {f.stem:16s} VT queries listing the other sheet {sum(v in opp_vt for v in vt_q):4d}/{len(vt_q)}, "
              f"EE owners {sum(e in opp_ee for e in ee_q):4d}/{len(ee_q)}")


if __name__ == "__main__":
    main()
