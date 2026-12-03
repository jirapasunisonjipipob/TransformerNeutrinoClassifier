"""Toy SND@LHC-like events for testing the pipeline without CERN data.

Writes a file in the same raw format as the CERN extraction step, so the whole
chain (prepare -> train -> compare) can be exercised end to end::

    python -m sndclf.data.synthetic --out data/toy_hits.pt --events 4000
    python -m sndclf.data.prepare --raw data/toy_hits.pt --out data/toy

The geometry and physics are made up; accuracies on this data mean nothing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

LABELS = (0, 12, 14, 23)  # bkg, nu_e CC, nu_mu CC, NC
X_RANGE, Y_RANGE = (-47.0, -8.0), (15.5, 54.5)

# (det type, orientation, z [cm], pitch [cm]); orientation 1 = vertical (measures x)
PLANES = sorted(
    [(4, 1, 300.0 + 13 * s, 0.025) for s in range(5)]
    + [(4, 0, 301.2 + 13 * s, 0.025) for s in range(5)]
    + [(2, 0, 380.0 + 26 * i, 6.0) for i in range(5)]
    + [(3, 0, 510.0 + 22 * i, 1.0) for i in range(3)]
    + [(3, 1, 512.5 + 22 * i, 1.0) for i in range(3)]
    + [(3, 1, 576.0, 1.0)],
    key=lambda p: p[2],
)
SCIFI = [i for i, p in enumerate(PLANES) if p[0] == 4]


def _hit_rows(rng, plane_ids, vx, vy, width, energy_scale, t0):
    rows = []
    for pid in plane_ids:
        det, ori, z, pitch = PLANES[pid]
        centre = vx if ori == 1 else vy
        xy = centre + rng.normal(0, width)
        xy = np.round(xy / pitch) * pitch
        energy = rng.exponential(energy_scale) * (5.0 if det != 4 else 1.0)
        t = t0 + (z - 300.0) / 30.0 + rng.normal(0, 0.3)
        rows.append((xy, z, energy, det, ori, t))
    return rows


def _shower(rng, start, n_hits, length, width, vx, vy, energy_scale, t0):
    depth = start + rng.exponential(length, n_hits)
    plane_ids = np.clip(np.round(depth).astype(int), start, len(PLANES) - 1)
    rows = []
    for pid in plane_ids:
        grow = 1.0 + 0.15 * (pid - start)
        rows += _hit_rows(rng, [pid], vx, vy, width * grow, energy_scale, t0)
    return rows


def make_event(rng: np.random.Generator, label: int) -> np.ndarray:
    vx, vy = rng.uniform(X_RANGE[0] + 5, X_RANGE[1] - 5), rng.uniform(Y_RANGE[0] + 5, Y_RANGE[1] - 5)
    start = SCIFI[rng.integers(0, 6)]
    t0 = rng.uniform(0, 50)
    rows = []
    if label == 0:    # neutral hadron: hadronic shower, often starting late
        start = SCIFI[rng.integers(2, 10)]
        rows += _shower(rng, start, rng.integers(40, 400), 5.0, 2.5, vx, vy, 0.5, t0)
    elif label == 12:  # nu_e CC: narrow, dense EM core + hadronic part
        if rng.random() < 0.85:
            rows += _shower(rng, start, rng.integers(80, 300), 1.5, 0.4, vx, vy, 1.5, t0)
        rows += _shower(rng, start, rng.integers(40, 250), 6.0, 2.5, vx, vy, 0.5, t0)
    elif label == 14:  # nu_mu CC: hadronic shower + muon through the whole detector
        rows += _shower(rng, start, rng.integers(60, 400), 6.0, 2.5, vx, vy, 0.5, t0)
        if rng.random() < 0.9:
            sx, sy = rng.normal(0, 0.05, 2)
            for pid in range(start, len(PLANES)):
                dz = PLANES[pid][2] - PLANES[start][2]
                rows += _hit_rows(rng, [pid], vx + sx * dz, vy + sy * dz, 0.05, 0.2, t0)
    else:              # NC: hadronic shower only
        rows += _shower(rng, start, rng.integers(150, 600), 7.0, 3.0, vx, vy, 0.6, t0)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6)


def generate(n_events: int, seed: int = 0, class_fractions=(0.4, 0.2, 0.25, 0.15)):
    rng = np.random.default_rng(seed)
    labels = rng.choice(LABELS, size=n_events, p=class_fractions)
    events = [torch.from_numpy(make_event(rng, int(y))) for y in labels]
    return {"features": events, "flavours": torch.as_tensor(labels, dtype=torch.int8),
            "feature_name": ["XY", "Z", "Energy", "dettype", "vertical", "time"]}


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output .pt file")
    parser.add_argument("--events", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(generate(args.events, args.seed), out)
    print(f"Wrote {args.events} toy events to {out}")
    return out


if __name__ == "__main__":
    main()
