"""Tables for the Metal multi-environment run (bench/multi_env/metal/README.md).

    python3 analyze.py rounds r1.csv r2.csv ... > rounds.csv    # concatenate, adding a round column
    python3 analyze.py median rounds.csv > results.csv           # per point, the median-batch round's row
    python3 analyze.py profile counters.csv trace.csv > profile.csv
    python3 analyze.py shared results/m5_shared                     # independent vs cloned worlds
    python3 analyze.py [results_dir [earlier_dir ...]]           # Markdown tables

results.csv has the CUDA sweep's columns and passes ../summarize.py. The tables also use, when
present: rounds.csv, extra.csv (--extra rows of every round), cold.csv and cold_extra.csv (no
pre-heat), variants.csv, audit.csv, profile.csv, check.csv and big.csv.
"""
import csv
import itertools
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import summarize  # noqa: E402  (bench/multi_env/summarize.py)

MODES = summarize.MODES
# Outside the default sweep: worlds 1... clone world 0 and share its read-only ST-kNN topology.
SHARED = {"hash-shared": "hash", "fast-shared": "fast"}
ALL_MODES = MODES + tuple(SHARED)
SIZES = summarize.SIZES
WORLDS = summarize.WORLDS
MIB = 1048576
med = statistics.median


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["mode"], int(r["vertices"]), int(r["worlds"]), int(r["streams"])


def order(k):
    return (k[1], ALL_MODES.index(k[0]), *k[2:])


def by_key(rs, extra=()):
    out = defaultdict(list)
    for r in rs:
        out[key(r) + tuple(r[e] for e in extra)].append(r)
    return out


def spread(xs):
    return (max(xs) - min(xs)) / med(xs)


# ---------------------------------------------------------------- subcommands

def cmd_rounds(paths):
    w = None
    for i, p in enumerate(paths, 1):
        for r in rows(p):
            if w is None:
                w = csv.DictWriter(sys.stdout, ["round"] + list(r), lineterminator="\n")
                w.writeheader()
            w.writerow({"round": i, **r})


def cmd_median(path):
    rs = rows(path)
    cols = [c for c in rs[0] if c != "round"]
    w = csv.DictWriter(sys.stdout, cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for k, group in sorted(by_key(rs).items(), key=lambda kv: order(kv[0])):
        group.sort(key=lambda r: float(r["batch_ms"]))
        # Odd counts: the median row. Even counts: the lower middle (a real measured row).
        w.writerow(group[(len(group) - 1) // 2])


def cmd_profile(counters_path, trace_path=None):
    """One row per point: GPU overlap from encoder timestamps, latency from the trace."""
    enc = defaultdict(lambda: defaultdict(list))
    batch = {}
    for r in rows(counters_path):
        k = key(r) + (r["variant"],)
        enc[k][int(r["step"])].append((float(r["enc_gpu_start_us"]), float(r["enc_gpu_end_us"])))
        batch[k, int(r["step"])] = float(r["batch_us"])
    trace = defaultdict(list)
    if trace_path:
        for r in rows(trace_path):
            trace[key(r) + (r["variant"],)].append(r)
    cols = ["mode", "vertices", "worlds", "streams", "variant", "steps", "world_gpu_us", "overlap",
            "max_concurrent", "busy_over_batch", "idle_in_span_us", "first_start_us",
            "cb_encode_us", "cb_commit_to_start_us", "cb_gpu_us"]
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(cols)
    for k in sorted(enc, key=order):
        durs, overlap, peak, busyfrac, idle, first = [], [], [], [], [], []
        for step, iv in enc[k].items():
            iv.sort()
            durs += [e - s for s, e in iv]
            busy, cs, ce = 0.0, None, None
            for s, e in iv:
                if ce is None or s > ce:
                    if ce is not None:
                        busy += ce - cs
                    cs, ce = s, e
                else:
                    ce = max(ce, e)
            busy += ce - cs
            events = sorted([(s, 1) for s, _ in iv] + [(e, -1) for _, e in iv], key=lambda x: (x[0], x[1]))
            cur = top = 0
            for _, d in events:
                cur += d
                top = max(top, cur)
            span = max(e for _, e in iv) - min(s for s, _ in iv)
            overlap.append(sum(e - s for s, e in iv) / busy)
            peak.append(top)
            busyfrac.append(busy / batch[k, step])
            idle.append(span - busy)
            first.append(min(s for s, _ in iv))
        tr = trace.get(k, [])
        cb = [(float(r["enc_end_us"]) - float(r["enc_start_us"]), float(r["gpu_start_us"]) - float(r["enc_end_us"]),
               float(r["gpu_end_us"]) - float(r["gpu_start_us"])) for r in tr]
        tcol = [f"{med([c[i] for c in cb]):.1f}" if cb else "" for i in range(3)]
        w.writerow([*k, len(enc[k]), f"{med(durs):.1f}", f"{med(overlap):.2f}", max(peak), f"{med(busyfrac):.3f}",
                    f"{med(idle):.1f}", f"{med(first):.1f}", *tcol])


# ---------------------------------------------------------------- tables

def table256(data):
    print("### 256 worlds (columns of the CUDA README table)\n")
    print("| Vertices | Mode | 1 queue (ms) | 8 queues (ms) | Speedup | World steps/s | ms/world | MiB/world |")
    print("|---:|:---|---:|---:|---:|---:|---:|---:|")
    for n in SIZES:
        for m in MODES:
            one = data[m, n, 256, 1]["batch_ms"]
            row = data[m, n, 256, 8]
            ms = row["batch_ms"]
            print(f"| {n:,} | {m} | {one:.3f} | {ms:.3f} | {one / ms:.2f}× | "
                  f"{row['world_steps_per_s']:,.0f} | {row['ms_per_world']:.4f} | {row['mib_per_world']:.2f} |")
    print()


def scaling(data):
    print("### Throughput and memory vs worlds, min(worlds, 8) queues\n")
    print("| Vertices | Mode | " + " | ".join(f"{w}" for w in WORLDS) + " | MiB/world at " +
          " / ".join(str(w) for w in WORLDS) + " |")
    print("|---:|:---|" + "---:|" * (len(WORLDS) + 1))
    for n in SIZES:
        for m in MODES:
            cells = [f"{data[m, n, w, min(w, 8)]['world_steps_per_s'] / 1000:.1f}k" for w in WORLDS]
            mem = " / ".join(f"{data[m, n, w, min(w, 8)]['mib_per_world']:.1f}" for w in WORLDS)
            print(f"| {n:,} | {m} | " + " | ".join(cells) + f" | {mem} |")
    print("\nCells are world-steps/s (ms/world = 1 / throughput). Memory is peak sampled MiB / worlds.\n")


def stability(path):
    g = by_key(rows(path))
    sp = {k: spread([float(r["batch_ms"]) for r in rs]) for k, rs in g.items() if len(rs) > 1}
    if not sp:
        return
    worst = sorted(sp.items(), key=lambda kv: -kv[1])[:5]
    counts = sorted({len(rs) for rs in g.values()})
    print(f"### Repeatability ({'–'.join(map(str, counts))} rounds per point, fresh process each)\n")
    print(f"Median round-to-round spread (max − min) / median of batch ms: {100 * med(sp.values()):.1f}% "
          f"over {len(sp)} points; {sum(v > 0.10 for v in sp.values())} points above 10%. Widest: "
          + ", ".join(f"{k[0]} {k[1]:,}×{k[2]}/{k[3]}q {100 * v:.0f}%" for k, v in worst) + ".\n")


def cold(d, data):
    rs = rows(d / "cold.csv")
    ex = by_key(rows(d / "cold_extra.csv")) if (d / "cold_extra.csv").exists() else {}
    wx = by_key(rows(d / "extra.csv")) if (d / "extra.csv").exists() else {}
    print("### Cold (#152 protocol, no pre-heat) vs pre-heated (3 s)\n")
    print("| Vertices | Mode | Worlds | Queues | Cold ms | Pre-heated ms | Cold / pre-heated | Cold slowest rollout ms "
          "| GPU span cold / pre-heated |")
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|")
    for k, g in sorted(by_key(rs).items(), key=lambda kv: order(kv[0])):
        c = med(float(r["batch_ms"]) for r in g)
        slow = med(float(r["max_ms"]) for r in g)
        h = data[k]["batch_ms"]
        span = ""
        if k in ex and k in wx:
            span = f"{med(float(r['gpu_span_ms']) for r in ex[k]) / med(float(r['gpu_span_ms']) for r in wx[k]):.2f}×"
        print(f"| {k[1]:,} | {k[0]} | {k[2]} | {k[3]} | {c:.3f} | {h:.3f} | {c / h:.2f}× | {slow:.3f} | {span} |")
    print("\nCold and pre-heated values are medians over rounds of the median rollout. \"Slowest rollout\" is "
          "the median over rounds of the slowest of five rollouts.\n")


def host_split(path):
    print("### Where a batch goes (queues variant, medians over rounds)\n")
    print("| Vertices | Mode | Worlds | Queues | Batch ms | Host encode ms | GPU span ms | GPU busy ms "
          "| Submit gap ms | Host µs/world |")
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    g = by_key([r for r in rows(path) if r["variant"] == "queues"])
    for k in sorted(g, key=order):
        m, n, w, s = k
        if m not in ("hash", "meshlet", "bvh") or w < 16:
            continue
        v = {c: med(float(r[c]) for r in g[k]) for c in ("batch_ms", "host_ms", "gpu_span_ms", "gpu_busy_ms",
                                                         "host_us_per_world")}
        print(f"| {n:,} | {m} | {w} | {s} | {v['batch_ms']:.3f} | {v['host_ms']:.3f} | {v['gpu_span_ms']:.3f} | "
              f"{v['gpu_busy_ms']:.3f} | {v['batch_ms'] - v['gpu_span_ms']:.3f} | {v['host_us_per_world']:.1f} |")
    th = [r["thermal"] for r in rows(path)]
    print(f"\nSubmit gap = batch − GPU span: from the first encode call to the first GPU start. Thermal state "
          f"was {', '.join(sorted(set(th)))} on all {len(th)} rows.\n")


def variants(path):
    print("### Batching variants (world-steps/s, medians over rounds; GPU busy ms per batch in parentheses)\n")
    g = by_key(rows(path), ("variant",))
    keys = sorted({k[:4] for k in g}, key=order)
    names = [v for v in ("queues", "shared-encoder", "cb-per-world", "threads", "interleaved")
             if any(k[4] == v for k in g)]
    print("| Vertices | Mode | Worlds | Queues | " + " | ".join(names) + " |")
    print("|---:|:---|---:|---:|" + "---:|" * len(names))
    for k in keys:
        cells = []
        base = g.get(k + ("queues",))
        b = med(float(r["world_steps_per_s"]) for r in base) if base else None
        for v in names:
            rs = g.get(k + (v,))
            if not rs:
                cells.append("–")
                continue
            ws = med(float(r["world_steps_per_s"]) for r in rs)
            busy = med(float(r["gpu_busy_ms"]) for r in rs)
            rel = f" {ws / b:.2f}×" if b and v != "queues" else ""
            cells.append(f"{ws / 1000:.1f}k{rel} ({busy:.2f})")
        print(f"| {k[1]:,} | {k[0]} | {k[2]} | {k[3]} | " + " | ".join(cells) + " |")
    print("\nRatios are against `queues` at the same point."
          + (" `threads` (one CPU thread per queue) only runs with 8 queues." if "threads" in names else "") + "\n")


# Buffers that are read-only and identical in this rollout but are scratch by role (overflow lists,
# queues, indirect arguments, flags, unused predicted positions): excluded from "topology".
SCRATCH = re.compile(r"Overflow|overflowCnt|Queue|IndirectArgs|indirectArgs|Flag|predPos|Scratch|SweptRanges")


def audit(path, data, worlds="worlds 0 and 1 of a 2-world batch"):
    rs = rows(path)
    det = defaultdict(lambda: defaultdict(int))
    created_delta = {}
    for r in rs:
        k = (r["mode"], int(r["vertices"]))
        if r["kind"] == "detail":
            cls = r["class"]
            if cls == "shared-topology" and SCRATCH.search(r["name"]):
                cls = "read-only-scratch"
            det[k][cls] += int(r["allocated"])
    print(f"### Memory per world by buffer class (MiB, allocated size, {worlds})\n")
    names = ["shared-topology", "read-only-scratch", "per-world-state", "unbound", "caller-io"]
    print("| Vertices | Mode | Topology | RO scratch | State | Unbound | Caller I/O | Sum | Sweep slope "
          "| Topology share | Unbound share | Left per world |")
    print("|---:|:---|" + "---:|" * 10)
    for k in sorted(det, key=lambda k: (k[1], ALL_MODES.index(k[0]))):
        c = {n: det[k][n] / MIB for n in names}
        total = sum(c.values())
        m, n = k
        slope = ""
        if (m, n, 256, 8) in data and (m, n, 1, 1) in data:
            s = (data[m, n, 256, 8]["peak_sampled_mib"] - data[m, n, 1, 1]["peak_sampled_mib"]) / 255
            slope = f"{s:.2f}"
        left = total - c["shared-topology"] - c["unbound"]
        print(f"| {n:,} | {m} | " + " | ".join(f"{c[x]:.2f}" for x in names) + f" | {total:.2f} | {slope} | "
              f"{100 * c['shared-topology'] / total:.0f}% | {100 * c['unbound'] / total:.0f}% | {left:.2f} |")
    print("\nSum = every buffer the engine holds plus the caller's arrays; sweep slope = (peak at 256 worlds, "
          "8 queues − peak at 1 world) / 255 from results.csv. The shares are of Sum: what one shared topology copy "
          "would save, the share held in buffers this backend never bound (another "
          "backend's workspace and topology, original-order adjacency copies, the engine's standalone I/O "
          "buffers), which lazy allocation would save, and what would remain per world with both. RO scratch (overflow lists, queues, indirect "
          "arguments, flags) stayed unchanged in this rollout but can be written in others, so it stays per world.\n")


def profile(path):
    print("### GPU timeline (encoder timestamps, separate pass after the timed rollouts)\n")
    print("| Vertices | Mode | Worlds | Queues | World GPU µs | Overlap | Max concurrent | Busy / batch "
          "| First GPU start µs | CB encode µs | Commit → GPU start µs |")
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(rows(path), key=lambda r: order(key(r))):
        print(f"| {int(r['vertices']):,} | {r['mode']} | {r['worlds']} | {r['streams']} | {r['world_gpu_us']} | "
              f"{r['overlap']} | {r['max_concurrent']} | {r['busy_over_batch']} | {r['first_start_us']} | "
              f"{r['cb_encode_us'] or '–'} | {r['cb_commit_to_start_us'] or '–'} |")
    print("\nOverlap = Σ per-world GPU time / union of busy time. Times relative to the first encode call. "
          "This pass can run faster than the timed rollouts (README, Findings), so its times describe it alone.\n")


def check(path):
    rs = rows(path)
    pts = {(r["mode"], r["vertices"], r["worlds"], r["streams"], r["variant"]) for r in rs}
    print("### Isolation spot check\n")
    print(f"{len(rs)} sampled worlds in {len(pts)} batches (variants {', '.join(sorted({p[4] for p in pts}))}). "
          "Each sampled world's final VT and EE pair sets are compared with two single-world replays of the "
          "same inputs and with its twin (the world 8 away, which gets the same frames in the same batch). "
          "Differences are symmetric-difference sizes, summed over the sampled worlds, as a share of the "
          "pairs reported.\n")
    print("| Mode | Worlds | VT vs replay | VT replay vs replay | EE vs replay | EE replay vs replay "
          "| EE vs twin | Worlds with duplicates |")
    print("|:---|---:|---:|---:|---:|---:|---:|---:|")
    for m in ALL_MODES:
        g = [r for r in rs if r["mode"] == m]
        if not g:
            continue
        vt = sum(int(r["vt_pairs"]) for r in g)
        ee = sum(int(r["ee_pairs"]) for r in g)
        tw = [r for r in g if int(r["twin_world"]) >= 0]
        ee_tw = sum(int(r["ee_pairs"]) for r in tw)

        def pct(col, rr, total):
            return f"{100 * sum(int(r[col]) for r in rr) / total:.3f}%"
        print(f"| {m} | {len(g)} | {pct('vt_diff_vs_alone', g, vt)} | {pct('vt_diff_alone_rerun', g, vt)} | "
              f"{pct('ee_diff_vs_alone', g, ee)} | {pct('ee_diff_alone_rerun', g, ee)} | "
              f"{pct('ee_diff_vs_twin', tw, ee_tw)} | {sum(r['no_duplicates'] != '1' for r in g)} |")
    print()


def mann_whitney(a, b):
    """Exact two-sided p of the rank-sum statistic over all relabelings (small samples)."""
    def u(x, y):
        return sum((p > q) + 0.5 * (p == q) for p in x for q in y)
    both, mid = a + b, len(a) * len(b) / 2
    seen = abs(u(a, b) - mid)
    hits = total = 0
    for pick in itertools.combinations(range(len(both)), len(a)):
        x = [both[i] for i in pick]
        y = [both[i] for i in range(len(both)) if i not in pick]
        total += 1
        hits += abs(u(x, y) - mid) >= seen - 1e-9
    return hits / total


def cmd_shared(d):
    """Independent worlds vs clones: rounds.csv (any number of rounds), audit.csv and check.csv."""
    d = Path(d)
    pts = by_key(rows(d / "rounds.csv"))
    print("### Shared ST-kNN topology (medians over rounds)\n")
    print("| Vertices | Mode | Worlds | Queues | Batch (ms) | World steps/s | MiB/world | Saved | p (batch) |")
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|")
    for k in sorted(pts, key=order):
        m, n, w, q = k
        if m not in SHARED or (SHARED[m], n, w, q) not in pts:
            continue
        a, b = pts[SHARED[m], n, w, q], pts[k]
        ta, tb = [float(r["batch_ms"]) for r in a], [float(r["batch_ms"]) for r in b]
        ma, mb = (med(float(r["mib_per_world"]) for r in x) for x in (a, b))
        print(f"| {n:,} | {SHARED[m]} → {m} | {w} | {q} | {med(ta):.3f} → {med(tb):.3f} | "
              f"{1000 * w / med(ta) / 1000:.1f}k → {1000 * w / med(tb) / 1000:.1f}k | {ma:.2f} → {mb:.2f} | "
              f"{100 * (1 - mb / ma):.1f}% | {mann_whitney(ta, tb):.3f} |")
    print("\np: exact two-sided Mann–Whitney over rounds.\n")
    if (d / "audit.csv").exists():
        audit(d / "audit.csv", {}, "worlds 0 and 1 of a 4-world batch; worlds 1 and 2 in the shared modes")
        once = {(r["mode"], int(r["vertices"])): float(r["class"].split()[0])
                for r in rows(d / "audit.csv") if r["kind"] == "class" and r["name"] == "held-once"}
        print("Held once for all worlds (not in the table): " + ", ".join(
            f"{m} at {n:,} vertices {v:.2f} MiB" for (m, n), v in sorted(once.items(), key=lambda kv: order(kv[0] + (0, 0)))
            if v > 0) + ".\n")
    if (d / "check.csv").exists():
        check(d / "check.csv")


def big(path):
    print("### Larger batches (one round, 8 queues, pre-heated)\n")
    print("| Vertices | Mode | Worlds | Batch ms | World steps/s | MiB/world |")
    print("|---:|:---|---:|---:|---:|---:|")
    for r in sorted(rows(path), key=lambda r: order(key(r))):
        print(f"| {int(r['vertices']):,} | {r['mode']} | {r['worlds']} | {float(r['batch_ms']):.3f} | "
              f"{float(r['world_steps_per_s']):,.0f} | {float(r['mib_per_world']):.2f} |")
    print()


def encoder_ab(path):
    print("### Encoder path A/B (world-steps/s, medians over rounds)\n")
    g = by_key(rows(path), ("variant",))
    print("| Vertices | Mode | Worlds | Queues | queues | pass-descriptor | sampled |")
    print("|---:|:---|---:|---:|---:|---:|---:|")
    for k in sorted({k[:4] for k in g}, key=order):
        b = med(float(r["world_steps_per_s"]) for r in g[k + ("queues",)])
        cells = [f"{b / 1000:.1f}k"]
        for v in ("pass-descriptor", "sampled"):
            x = med(float(r["world_steps_per_s"]) for r in g[k + (v,)])
            cells.append(f"{x / 1000:.1f}k {x / b:.2f}×")
        print(f"| {k[1]:,} | {k[0]} | {k[2]} | {k[3]} | " + " | ".join(cells) + " |")
    print("\n`pass-descriptor` creates each encoder from an `MTLComputePassDescriptor`; `sampled` also writes "
          "stage-boundary timestamps at every encoder's start and end during the timed rollouts.\n")


def other_revision(path, data):
    rev = path.stem.split("_")[-1]
    g = by_key(rows(path))
    print(f"### Same harness on `{rev}` (medians over rounds; \"here\" is results.csv)\n")
    print(f"| Vertices | Mode | Worlds | Queues | World steps/s here | on `{rev}` | Ratio | MiB/world here | on `{rev}` |")
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|")
    for k in sorted(g, key=order):
        ws = med(float(r["world_steps_per_s"]) for r in g[k])
        mib = med(float(r["mib_per_world"]) for r in g[k])
        b = data[k]
        print(f"| {k[1]:,} | {k[0]} | {k[2]} | {k[3]} | {b['world_steps_per_s'] / 1000:.1f}k | {ws / 1000:.1f}k | "
              f"{ws / b['world_steps_per_s']:.2f}× | {b['mib_per_world']:.2f} | {mib:.2f} |")
    print()


def earlier(d, data):
    """Every sweep point against another revision's results directory (named <machine>_<revision>)."""
    rev = d.name.split("_")[-1]
    old = summarize.read(d / "results.csv")
    print(f"### Against `{rev}` (results in [`{d.name}`](../{d.name}/tables.md); ratio = here / `{rev}`)\n")
    print("| Vertices | Mode | 1 queue at 256 | " + " | ".join(f"{w}" for w in WORLDS)
          + " | World steps/s at 256 here / `" + rev + "` | MiB/world at 256 here / `" + rev + "` |")
    print("|---:|:---|" + "---:|" * (len(WORLDS) + 3))
    for n in SIZES:
        for m in MODES:
            def ws(t, w, s):
                return t[m, n, w, s]["world_steps_per_s"]
            cells = [f"{ws(data, w, min(w, 8)) / ws(old, w, min(w, 8)):.2f}×" for w in WORLDS]
            print(f"| {n:,} | {m} | {ws(data, 256, 1) / ws(old, 256, 1):.2f}× | " + " | ".join(cells) + " | "
                  f"{ws(data, 256, 8) / 1000:.1f}k / {ws(old, 256, 8) / 1000:.1f}k | "
                  f"{data[m, n, 256, 8]['mib_per_world']:.2f} / {old[m, n, 256, 8]['mib_per_world']:.2f} |")
    print("\nWorld-count columns use min(worlds, 8) queues. Each side is its results.csv (median round per "
          "point).\n")


def main():
    a = sys.argv[1:]
    if a and a[0] == "rounds":
        return cmd_rounds(a[1:])
    if a and a[0] == "median":
        return cmd_median(a[1])
    if a and a[0] == "profile":
        return cmd_profile(*a[1:3])
    if a and a[0] == "shared":
        return cmd_shared(a[1])
    d = Path(a[0]) if a else HERE / "results" / "m5"
    data = summarize.read(d / "results.csv")
    table256(data)
    scaling(data)
    if (d / "rounds.csv").exists():
        stability(d / "rounds.csv")
    if (d / "cold.csv").exists():
        cold(d, data)
    if (d / "extra.csv").exists():
        host_split(d / "extra.csv")
    if (d / "variants.csv").exists():
        variants(d / "variants.csv")
    if (d / "audit.csv").exists():
        audit(d / "audit.csv", data)
    if (d / "profile.csv").exists():
        profile(d / "profile.csv")
    if (d / "check.csv").exists():
        check(d / "check.csv")
    if (d / "big.csv").exists():
        big(d / "big.csv")
    if (d / "encoder_ab.csv").exists():
        encoder_ab(d / "encoder_ab.csv")
    for p in sorted(d.glob("rounds_*.csv")):
        other_revision(p, data)
    for other in a[1:]:
        earlier(Path(other), data)


if __name__ == "__main__":
    main()
