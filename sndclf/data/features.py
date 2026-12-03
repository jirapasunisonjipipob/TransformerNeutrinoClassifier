"""Turn raw hits into model inputs.

Three views of the same event are available:

* **points**  per-hit continuous features + categorical ids (plane, station,
  detector, orientation) for the point / graph / transformer models;
* **event**   a fixed-length summary vector (counts, energies and widths per
  plane, longitudinal profile, ...) for the BDT and the classifier heads;
* **image**   per-view station x transverse-position grids for the CNN.

All constants (plane table, normalisation) come from the dataset ``meta``; it is
stored in every checkpoint, so a trained model always sees identically scaled
inputs, whatever dataset it is evaluated on.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from sndclf.data.store import COL_DET, COL_E, COL_ORI, COL_T, COL_XY, COL_Z, SCIFI_DET, valid_time

CONT_FEATURES = (
    "xy",                 # transverse coordinate, normalised per orientation
    "z",                  # longitudinal coordinate, normalised
    "log_e",              # log(1+E), normalised per detector type
    "rel_time",           # time relative to the event median, robust-scaled
    "dxy_view",           # xy minus the event centroid of the same view
    "dist_plane_centroid",  # |xy - plane centroid| (old "station spread" block)
    "plane_std",          # transverse spread of the hit's plane
    "plane_hit_frac",     # fraction of the event's hits in this plane
    "plane_e_frac",       # fraction of the plane's energy carried by this hit
)
CAT_FEATURES = ("plane", "station", "det", "ori")

# Keys of the event-level metadata the features depend on (saved in checkpoints).
FEATURE_META_KEYS = ("classes", "class_names", "det_types", "ori_types", "planes", "n_stations", "norm")


def local_density(xy: np.ndarray, plane: np.ndarray, window: float) -> np.ndarray:
    """Number of hits within +-window (cm) of each hit in the same plane (itself included)."""
    key = plane.astype(np.float64) * 1e4 + xy.astype(np.float64)  # planes far apart on one axis
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    count = (np.searchsorted(sorted_key, sorted_key + window, side="right")
             - np.searchsorted(sorted_key, sorted_key - window, side="left"))
    density = np.empty(len(xy), dtype=np.int64)
    density[order] = count
    return density


def select_core_hits(hits: np.ndarray, plane: np.ndarray, n_keep: int, rng: np.random.Generator,
                     window: float = 1.0, halo_frac: float = 0.25,
                     candidates: Optional[np.ndarray] = None) -> np.ndarray:
    """Pick ``n_keep`` hits that preserve the shower cores.

    Muon-system (US/DS) hits are always kept; 1 - ``halo_frac`` of the remaining
    budget goes to the SciFi hits in the densest regions (most neighbours within
    +-``window`` cm in the same plane, so every shower core -- including both
    photon cores of a pi0 -- survives); the rest is a random sample of the other
    hits so the shower halo is still represented. Returns sorted indices.
    """
    candidates = np.arange(len(hits)) if candidates is None else candidates
    if len(candidates) <= n_keep:
        return np.sort(candidates)
    scifi = hits[candidates, COL_DET] == SCIFI_DET
    must, rest = candidates[~scifi], candidates[scifi]
    if len(must) >= n_keep:
        return np.sort(rng.choice(must, n_keep, replace=False))
    budget = n_keep - len(must)
    n_core = budget - int(budget * halo_frac)
    density = local_density(hits[rest, COL_XY], plane[rest], window)
    order = np.lexsort((rng.random(len(rest)), -density))  # densest first, random tie-break
    core, others = rest[order[:n_core]], rest[order[n_core:]]
    halo = rng.choice(others, budget - n_core, replace=False)
    return np.sort(np.concatenate([must, core, halo]))


def _lookup_table(values) -> np.ndarray:
    """Map small non-negative integer codes to 0..len(values)-1; unknown -> len(values)."""
    values = [int(v) for v in values]
    lut = np.full(max(values, default=0) + 2, len(values), dtype=np.int64)
    for i, v in enumerate(values):
        lut[v] = i
    return lut


def _apply_lut(lut: np.ndarray, raw: np.ndarray, unknown: int) -> np.ndarray:
    codes = np.nan_to_num(raw, nan=-1).astype(np.int64)
    out = np.full(codes.shape, unknown, dtype=np.int64)
    ok = (codes >= 0) & (codes < len(lut))
    out[ok] = lut[codes[ok]]
    return out


class FeatureBuilder:
    def __init__(self, meta: dict, data_cfg: dict):
        self.meta = {k: meta[k] for k in FEATURE_META_KEYS}
        self.det_types = list(meta["det_types"])
        self.ori_types = list(meta["ori_types"])
        self.n_det, self.n_ori = len(self.det_types), len(self.ori_types)
        self.det_lut = _lookup_table(self.det_types)
        self.ori_lut = _lookup_table(self.ori_types)

        planes = meta["planes"]
        self.n_planes = len(planes)
        self.n_stations = int(meta["n_stations"])
        # index n_planes = "unknown plane", which lives in "unknown station" n_stations
        self.plane_station = np.array([p["station"] for p in planes] + [self.n_stations], dtype=np.int64)
        self.plane_groups = {}
        for d, o in sorted({(p["det"], p["ori"]) for p in planes}):
            group = sorted((p for p in planes if p["det"] == d and p["ori"] == o), key=lambda p: p["z"])
            centres = np.array([p["z"] for p in group])
            self.plane_groups[(d, o)] = ((centres[1:] + centres[:-1]) / 2,
                                         np.array([p["id"] for p in group], dtype=np.int64))

        norm = meta["norm"]
        self.xy_mean = np.asarray(norm["xy_mean"], dtype=np.float32)   # per orientation + global
        self.xy_std = np.asarray(norm["xy_std"], dtype=np.float32)
        self.z_mean, self.z_std = float(norm["z_mean"]), float(norm["z_std"])
        self.loge_mean = np.asarray(norm["loge_mean"], dtype=np.float32)  # per det type + global
        self.loge_std = np.asarray(norm["loge_std"], dtype=np.float32)
        self.e_unit = np.maximum(np.expm1(self.loge_mean), 1e-6)  # typical hit energy per det type
        self.time_scale = float(norm["time_scale"])

        self.use_time = bool(data_cfg.get("use_time", True))
        image_cfg = data_cfg.get("image", {}) or {}
        self.image_window = float(image_cfg.get("window_cm", 40.0))
        self.image_bins = int(image_cfg.get("bins", 128))

    # ------------------------------------------------------------------ shapes
    @property
    def cont_dim(self) -> int:
        return len(CONT_FEATURES)

    @property
    def cat_sizes(self) -> Tuple[int, ...]:
        return (self.n_planes + 1, self.n_stations + 1, self.n_det + 1, self.n_ori + 1)

    @property
    def event_dim(self) -> int:
        return 1 + 2 * self.n_det + 4 * self.n_planes + 6 + 2 * self.n_ori + 1

    @property
    def image_shape(self) -> Tuple[int, int, int]:
        return (2 * self.n_ori, max(self.n_stations, 1), self.image_bins)

    # ------------------------------------------------------------------ decoding
    def assign_planes(self, det_raw: np.ndarray, ori_raw: np.ndarray, z: np.ndarray) -> np.ndarray:
        plane = np.full(len(z), self.n_planes, dtype=np.int64)
        det_code = np.nan_to_num(det_raw, nan=-1).astype(np.int64)
        ori_code = np.nan_to_num(ori_raw, nan=-1).astype(np.int64)
        for (d, o), (bounds, ids) in self.plane_groups.items():
            m = (det_code == d) & (ori_code == o)
            if m.any():
                plane[m] = ids[np.searchsorted(bounds, z[m])]
        return plane

    def _decode(self, hits: np.ndarray) -> Dict[str, np.ndarray]:
        xy = hits[:, COL_XY].astype(np.float32)
        z = hits[:, COL_Z].astype(np.float32)
        e = np.clip(np.nan_to_num(hits[:, COL_E], nan=0.0, posinf=0.0, neginf=0.0), 0, None).astype(np.float32)
        det = _apply_lut(self.det_lut, hits[:, COL_DET], self.n_det)
        ori = _apply_lut(self.ori_lut, hits[:, COL_ORI], self.n_ori)
        plane = self.assign_planes(hits[:, COL_DET], hits[:, COL_ORI], z)
        station = self.plane_station[plane]

        t = hits[:, COL_T]
        t_valid = valid_time(t)
        rel_t = np.zeros(len(hits), dtype=np.float32)
        if self.use_time and t_valid.any():
            rel_t[t_valid] = np.clip((t[t_valid] - np.median(t[t_valid])) / self.time_scale, -10, 10)
        else:
            t_valid = np.zeros(len(hits), dtype=bool)

        loge = np.log1p(e)
        return {
            "xy": xy,
            "xy_n": (xy - self.xy_mean[ori]) / self.xy_std[ori],
            "z_n": (z - self.z_mean) / self.z_std,
            "e_n": (loge - self.loge_mean[det]) / self.loge_std[det],
            "e_scaled": e / self.e_unit[det],
            "det": det, "ori": ori, "plane": plane, "station": station,
            "rel_t": rel_t, "t_valid": t_valid,
        }

    # ------------------------------------------------------------------ public
    def encode(self, hits: np.ndarray, points: bool = True, event: bool = False,
               image: bool = False) -> Dict[str, np.ndarray]:
        d = self._decode(hits)
        out = {}
        if points:
            out["cont"], out["cat"] = self._hit_features(d)
        if event:
            out["event"] = self._event_features(d)
        if image:
            out["image"] = self._image(d)
        return out

    def _hit_features(self, d) -> Tuple[np.ndarray, np.ndarray]:
        n = len(d["xy_n"])
        xy_n, plane, ori = d["xy_n"], d["plane"], d["ori"]

        n_view = np.bincount(ori, minlength=self.n_ori + 1)
        view_mean = np.bincount(ori, weights=xy_n, minlength=self.n_ori + 1) / np.maximum(n_view, 1)

        size = self.n_planes + 1
        n_plane = np.bincount(plane, minlength=size)
        s1 = np.bincount(plane, weights=xy_n, minlength=size)
        s2 = np.bincount(plane, weights=xy_n * xy_n, minlength=size)
        mean_p = s1 / np.maximum(n_plane, 1)
        std_p = np.sqrt(np.maximum(s2 / np.maximum(n_plane, 1) - mean_p ** 2, 0))
        e_plane = np.bincount(plane, weights=d["e_scaled"], minlength=size)

        cont = np.stack([
            xy_n,
            d["z_n"],
            d["e_n"],
            d["rel_t"],
            xy_n - view_mean[ori],
            np.abs(xy_n - mean_p[plane]),
            std_p[plane],
            n_plane[plane] / max(n, 1),
            d["e_scaled"] / np.maximum(e_plane[plane], 1e-6),
        ], axis=1).astype(np.float32)
        cat = np.stack([plane, d["station"], d["det"], ori], axis=1).astype(np.int64)
        return cont, cat

    def _event_features(self, d) -> np.ndarray:
        P, S = self.n_planes, max(self.n_stations, 1)
        n = len(d["xy_n"])
        xy_n, e = d["xy_n"], d["e_scaled"]
        known = d["plane"] < P
        plane = d["plane"][known]

        n_p = np.bincount(plane, minlength=P)[:P].astype(np.float64)
        e_p = np.bincount(plane, weights=e[known], minlength=P)[:P]
        s1 = np.bincount(plane, weights=xy_n[known], minlength=P)[:P]
        s2 = np.bincount(plane, weights=xy_n[known] ** 2, minlength=P)[:P]
        mean_p = np.where(n_p > 0, s1 / np.maximum(n_p, 1), 0.0)
        std_p = np.where(n_p > 1, np.sqrt(np.maximum(s2 / np.maximum(n_p, 1) - mean_p ** 2, 0)), 0.0)

        n_d = np.bincount(d["det"], minlength=self.n_det + 1)[:self.n_det]
        e_d = np.bincount(d["det"], weights=e, minlength=self.n_det + 1)[:self.n_det]

        st = d["station"][d["station"] < self.n_stations].astype(np.float64)
        if st.size:
            w = e[d["station"] < self.n_stations]
            mean_e = float((st * w).sum() / w.sum()) if w.sum() > 0 else float(st.mean())
            longitudinal = [st.min() / S, st.max() / S, (n_p > 0).sum() / max(P, 1),
                            st.mean() / S, st.std() / S, mean_e / S]
        else:
            longitudinal = [0.0] * 6

        views = []
        for o in range(self.n_ori):
            m = d["ori"] == o
            views += [float(xy_n[m].mean()), float(xy_n[m].std())] if m.any() else [0.0, 0.0]

        tv = d["t_valid"]
        timing = [float(d["rel_t"][tv].std()) if tv.sum() > 1 else 0.0]

        feats = np.concatenate([
            [np.log1p(n)], np.log1p(n_d), np.log1p(e_d),
            np.log1p(n_p), np.log1p(e_p), std_p, mean_p,
            longitudinal, views, timing,
        ]).astype(np.float32)
        return feats

    def _image(self, d) -> np.ndarray:
        C, S, W = self.image_shape
        ori, station, xy = d["ori"], d["station"], d["xy"]
        known = (ori < self.n_ori) & (station < self.n_stations)
        centre = np.zeros(self.n_ori + 1, dtype=np.float32)
        for o in range(self.n_ori):
            m = ori == o
            if m.any():
                centre[o] = np.median(xy[m])
        col = np.floor((xy - centre[ori]) / self.image_window * W + W / 2).astype(np.int64).clip(0, W - 1)
        ori_k, st_k, col_k = ori[known], station[known], col[known]
        energy_idx = ((2 * ori_k) * S + st_k) * W + col_k
        count_idx = ((2 * ori_k + 1) * S + st_k) * W + col_k
        size = C * S * W
        img = np.bincount(energy_idx, weights=d["e_scaled"][known], minlength=size)
        img += np.bincount(count_idx, minlength=size)
        return np.log1p(img).astype(np.float32).reshape(C, S, W)
