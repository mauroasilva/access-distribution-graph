#!/usr/bin/env python3
"""
Learning Simulation
===================
Simulates knowledge acquisition for 100,000 people over 10 years.

Rules:
- Each day, each person independently decides whether to attempt learning.
  Attempt probability = PERSON_ID / 100,000  (IDs run 1 → 100,000)
- If they attempt, one of 100,000 knowledge nuggets is chosen uniformly at
  random (from the full catalogue; already-learned nuggets are discarded).
- The nugget is successfully learned with probability:
  NUGGET_ID / 100,000  (IDs run 1 → 100,000)
- Each person can learn each nugget at most once.

Implementation note
-------------------
People are processed in batches of BATCH_SIZE so that the per-batch "learned"
boolean matrix (shape: BATCH_SIZE × 100,000) stays around ~100 MB — a
comfortable fit in RAM while keeping the number of Python loop iterations low.

Every SNAPSHOT_INTERVAL days a count of nuggets learned per person is recorded.
These snapshots are used to build the 3-D evolution plot:
  X – days elapsed  |  Y – nuggets learned  |  Z – number of people
"""

import csv
import time

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 – registers 3-D projection

# ── Configuration ─────────────────────────────────────────────────────────────

NUM_PEOPLE    = 100_000
NUM_NUGGETS   = 100_000
YEARS         = 10
DAYS_PER_YEAR = 365
TOTAL_DAYS    = YEARS * DAYS_PER_YEAR

# Memory/speed trade-off:
#   larger → fewer Python iterations but more RAM per batch
#   1 000 people × 100 000 nuggets × 1 byte ≈ 100 MB per batch
BATCH_SIZE    = 1_000

RANDOM_SEED       = 42
OUTPUT_CSV        = "learning_results.csv"
OUTPUT_PLOT       = "learning_evolution.png"

# Record a distribution snapshot every N days (122 snapshots over 10 years)
SNAPSHOT_INTERVAL = 30

# ── Pre-compute probability tables ────────────────────────────────────────────

rng = np.random.default_rng(RANDOM_SEED)

# person_probs[i] = probability that person (i+1) attempts to learn on any day
person_probs = np.arange(1, NUM_PEOPLE + 1, dtype=np.float32) / NUM_PEOPLE

# nugget_probs[j] = probability that nugget (j+1) is successfully learned
nugget_probs = np.arange(1, NUM_NUGGETS + 1, dtype=np.float32) / NUM_NUGGETS

# ── Simulation ────────────────────────────────────────────────────────────────

num_snaps   = TOTAL_DAYS // SNAPSHOT_INTERVAL          # 121 for 30-day interval
snap_days   = np.arange(1, num_snaps + 1) * SNAPSHOT_INTERVAL  # [30, 60, …, 3630]

# all_snapshots[s, p] = nuggets learned by person p by the end of snapshot day s
# int32: safe up to 2^31; expected max per person << 10,000
all_snapshots  = np.zeros((num_snaps, NUM_PEOPLE), dtype=np.int32)
learned_counts = np.zeros(NUM_PEOPLE, dtype=np.int32)
num_batches    = (NUM_PEOPLE + BATCH_SIZE - 1) // BATCH_SIZE
sim_start      = time.perf_counter()

print("Learning Simulation")
print(f"  People:    {NUM_PEOPLE:>10,}")
print(f"  Nuggets:   {NUM_NUGGETS:>10,}")
print(f"  Duration:  {YEARS} years ({TOTAL_DAYS:,} days)")
print(f"  Batches:   {num_batches} × {BATCH_SIZE:,} people each")
print(f"  Snapshots: every {SNAPSHOT_INTERVAL} days ({num_snaps} total)\n")

for batch_idx in range(num_batches):
    t0      = time.perf_counter()
    p_start = batch_idx * BATCH_SIZE
    p_end   = min(p_start + BATCH_SIZE, NUM_PEOPLE)
    bsz     = p_end - p_start

    b_probs = person_probs[p_start:p_end]                       # (bsz,)
    learned = np.zeros((bsz, NUM_NUGGETS), dtype=np.bool_)      # (bsz, NUM_NUGGETS)

    for day in range(TOTAL_DAYS):

        # Step 1 – who attempts to learn today?
        attempts = rng.random(bsz, dtype=np.float32) < b_probs  # (bsz,) bool
        idx = np.flatnonzero(attempts)                           # learner positions
        if idx.size == 0:
            pass  # still need to check snapshot below
        else:
            # Step 2 – each learner picks a random nugget from the full catalogue
            nuggets = rng.integers(0, NUM_NUGGETS, size=idx.size, dtype=np.int32)

            # Step 3 – discard nuggets the person already knows
            new_mask = ~learned[idx, nuggets]
            idx     = idx[new_mask]
            nuggets = nuggets[new_mask]

            if idx.size > 0:
                # Step 4 – nugget is learned with probability = NUGGET_ID / NUM_NUGGETS
                ok = rng.random(idx.size, dtype=np.float32) < nugget_probs[nuggets]
                learned[idx[ok], nuggets[ok]] = True

        # Record snapshot at the end of every SNAPSHOT_INTERVAL-th day
        if (day + 1) % SNAPSHOT_INTERVAL == 0:
            si = (day + 1) // SNAPSHOT_INTERVAL - 1
            all_snapshots[si, p_start:p_end] = learned.sum(axis=1)

    # Final tally for this batch (reuse last snapshot if it falls on the boundary,
    # otherwise do a fresh sum)
    if TOTAL_DAYS % SNAPSHOT_INTERVAL == 0:
        learned_counts[p_start:p_end] = all_snapshots[-1, p_start:p_end]
    else:
        learned_counts[p_start:p_end] = learned.sum(axis=1)

    elapsed   = time.perf_counter() - sim_start
    batch_t   = time.perf_counter() - t0
    remaining = (num_batches - batch_idx - 1) * batch_t

    print(f"  Batch {batch_idx + 1:3d}/{num_batches}"
          f"  [people {p_start + 1:6,}–{p_end:6,}]"
          f"  {batch_t:5.1f}s/batch"
          f"  elapsed {elapsed:6.0f}s"
          f"  ETA {remaining:5.0f}s")

total_time = time.perf_counter() - sim_start

# ── Summary ───────────────────────────────────────────────────────────────────

print()
print("=" * 62)
print("SIMULATION RESULTS")
print("=" * 62)
print(f"  Simulation time:           {total_time:>10.1f} s")
print(f"  Total nuggets learned:     {learned_counts.sum():>10,}")
print(f"  Mean nuggets per person:   {learned_counts.mean():>10.2f}")
print(f"  Median nuggets per person: {np.median(learned_counts):>10.1f}")
print(f"  Std deviation:             {learned_counts.std():>10.2f}")
print(f"  Person ID       1 learned: {learned_counts[0]:>10,}")
print(f"  Person ID {NUM_PEOPLE:,} learned: {learned_counts[-1]:>10,}")
print()

# Decile breakdown – higher IDs have higher motivation so we expect a gradient
print(f"  {'Decile':<22} {'Mean':>8} {'Median':>8} {'Max':>8}")
print(f"  {'-' * 48}")
step = NUM_PEOPLE // 10
for d in range(1, 11):
    s   = (d - 1) * step
    e   = d * step
    sub = learned_counts[s:e]
    label = f"D{d:02d} (IDs {s + 1:,}–{e:,})"
    print(f"  {label:<22} {sub.mean():8.1f} {np.median(sub):8.1f} {sub.max():8,}")

# ── Export ────────────────────────────────────────────────────────────────────

print()
print(f"Saving results to '{OUTPUT_CSV}' …")
with open(OUTPUT_CSV, "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["person_id", "nuggets_learned"])
    writer.writerows(enumerate(learned_counts.tolist(), start=1))

print(f"Done — {NUM_PEOPLE:,} rows written.")

# ── 3-D evolution plot ────────────────────────────────────────────────────────
# Axes:
#   X – days elapsed
#   Y – nuggets learned (binned)
#   Z – number of people with that nugget count at that day

print("\nBuilding 3-D evolution plot …")

NUM_BINS  = 80
max_count = int(all_snapshots.max())
bin_edges = np.linspace(0, max_count, NUM_BINS + 1)
bin_ctrs  = (bin_edges[:-1] + bin_edges[1:]) / 2

# hist[s, b] = number of people in nugget-bin b at snapshot s
hist = np.zeros((num_snaps, NUM_BINS), dtype=np.float64)
for s in range(num_snaps):
    hist[s], _ = np.histogram(all_snapshots[s], bins=bin_edges)

# Meshgrid: X = days, Y = nugget-bin centres
X, Y = np.meshgrid(snap_days, bin_ctrs, indexing="ij")  # both (num_snaps, NUM_BINS)
Z    = hist

fig = plt.figure(figsize=(14, 8))
ax  = fig.add_subplot(111, projection="3d")

surf = ax.plot_surface(
    X, Y, Z,
    cmap="viridis",
    linewidth=0,
    antialiased=False,
    alpha=0.9,
)

fig.colorbar(surf, ax=ax, shrink=0.5, aspect=12, label="Number of people")
ax.set_xlabel("Days elapsed",     labelpad=10)
ax.set_ylabel("Nuggets learned",  labelpad=10)
ax.set_zlabel("Number of people", labelpad=10)
ax.set_title("Evolution of knowledge distribution over 10 years", pad=20)
ax.view_init(elev=30, azim=-60)

plt.tight_layout()
plt.savefig(OUTPUT_PLOT, dpi=150)
print(f"Plot saved to '{OUTPUT_PLOT}'.")
