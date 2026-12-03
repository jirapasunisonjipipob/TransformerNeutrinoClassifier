#!/usr/bin/env python3
"""Extract hit-level SND@LHC Monte Carlo events (ROOT) into the raw training format.

Replaces the old FCGNN/GNN_s_b.py + NC_CC.py + signal_identification.py.
It needs ROOT and sndsw (SndlhcGeo), so run it at CERN, e.g. on lxplus:

    source /cvmfs/sndlhc.cern.ch/SNDLHC-2025/Jan30/setUp.sh
    eval `alienv load --no-refresh sndsw/latest`        # or your local sndsw build
    python3 scripts/extract_hits_sndsw.py --out /eos/user/<u>/<you>/snd_hits_300cut.pt

Output (same layout as the old GNN_data_train_small_correct_all_flavour.pt):
    {"features": list of float64 tensors [n_hits, 6], "flavours": int8 tensor, "feature_name": [...]}
    hit columns: xy, z, energy, det type (2 = US, 3 = DS, 4 = SciFi), vertical (1 = measures x), time
    labels:      0 = neutral-hadron background, 12 = nu_e CC, 14 = nu_mu CC, 23 = NC

Differences from the old script (both switchable for exact reproduction):
* NC interactions of nu_tau are labelled NC (23); the old code labelled them background (0).
  Use --legacy-labels to get the old behaviour.
* Label and hits of an event are stored together, so an exception can never shift labels.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import torch

DEFAULT_SIGNAL_DIR = ("/eos/experiment/sndlhc/MonteCarlo/Neutrinos/Genie/"
                      "sndlhc_13TeV_down_volTarget_100fb-1_SNDG18_02a_01_000")
DEFAULT_BACKGROUND_DIR = "/eos/experiment/sndlhc/MonteCarlo/NeutralHadrons/FTFP_BERT"
DEFAULT_GEOFILE = "/eos/experiment/sndlhc/convertedData/physics/2022/geofile_sndlhc_TI18_V0_2022.root"
SIGNAL_FILE = "sndLHC.Genie-TGeant4_20240126_digCPP.root"
ENERGY_BINS = ("5_10", "5_10_highstat", "10_20", "20_30", "30_40", "40_50",
               "50_60", "60_70", "70_80", "80_90", "90_100")
# (sub-directory, sample prefix, file name) of the neutral-hadron particle-gun samples
BACKGROUND_SAMPLES = (("kaons", "K", "sndLHC.PG_130-TGeant4_digCPP.root"),
                      ("neutrons", "neu", "sndLHC.PG_2112-TGeant4_digCPP.root"))

BACKGROUND, NC = 0, 23
CC_LEPTON = {12: 11, 14: 13, 16: 15}  # |neutrino pdg| -> |charged lepton pdg|
MUFI_VETO = 1
SCIFI = 4


# --------------------------------------------------------------------------- truth label
def truth_label(tracks, legacy: bool = False) -> int:
    """0 = no neutrino primary, 12/14/16 = CC of that flavour, 23 = NC.

    CC requires the matching charged lepton among the direct daughters of the
    primary vertex (MotherId == 0), so leptons from secondary decays in NC
    events are not mistaken for CC.
    """
    if len(tracks) == 0:
        return BACKGROUND
    pdg = tracks[0].GetPdgCode()
    if abs(pdg) not in CC_LEPTON:
        return BACKGROUND
    lepton = int(math.copysign(CC_LEPTON[abs(pdg)], pdg))
    for i in range(1, len(tracks)):
        if tracks[i].GetPdgCode() == lepton and tracks[i].GetMotherId() == 0:
            return abs(pdg)
    if legacy and abs(pdg) == 16:
        return BACKGROUND  # old signal_identification.py only treated nu_e / nu_mu as signal
    return NC


# --------------------------------------------------------------------------- hits
def mufi_time(hit) -> float:
    """Mean of the left/right average SiPM times (cancels light propagation); -1 if none."""
    n_sipms, sides = hit.GetnSiPMs(), []
    for side in range(hit.GetnSides()):
        times = []
        for sipm in range(n_sipms):
            ch = side * n_sipms + sipm
            if hit.GetSignal(ch) > 0 and hit.GetTime(ch) > 0:
                times.append(hit.GetTime(ch))
        if times:
            sides.append(sum(times) / len(times))
    return sum(sides) / len(sides) if sides else -1.0


def event_hits(event, scifi, mufi, ROOT) -> np.ndarray:
    a, b = ROOT.TVector3(), ROOT.TVector3()
    rows = []
    for hit in event.Digi_ScifiHits:
        if not hit.isValid():
            continue
        scifi.GetSiPMPosition(hit.GetDetectorID(), a, b)
        vertical = bool(hit.isVertical())
        xy = (a.X() + b.X()) / 2 if vertical else (a.Y() + b.Y()) / 2
        rows.append((xy, (a.Z() + b.Z()) / 2, hit.GetEnergy(), SCIFI, int(vertical), hit.GetTime(0)))
    for hit in event.Digi_MuFilterHits:
        if not hit.isValid() or hit.GetSystem() == MUFI_VETO:
            continue
        mufi.GetPosition(hit.GetDetectorID(), a, b)
        vertical = bool(hit.isVertical())
        xy = (a.X() + b.X()) / 2 if vertical else (a.Y() + b.Y()) / 2
        rows.append((xy, (a.Z() + b.Z()) / 2, hit.GetEnergy(), hit.GetSystem(), int(vertical), mufi_time(hit)))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6)


# --------------------------------------------------------------------------- inputs
def parse_range(text: str) -> range:
    start, _, stop = text.partition(":")
    return range(int(start), int(stop))


def input_files(args) -> Tuple[List[str], List[str]]:
    files = []
    if not args.no_signal:
        files += [os.path.join(args.signal_dir, str(i), SIGNAL_FILE)
                  for i in parse_range(args.signal_runs) if i not in set(args.skip_signal_runs)]
    if not args.no_background:
        for sub, prefix, name in BACKGROUND_SAMPLES:
            for energy in ENERGY_BINS:
                for i in parse_range(args.background_runs):
                    files.append(os.path.join(args.background_dir, sub, f"{prefix}_{energy}", "Ntuples", str(i), name))
    present = [f for f in files if f.startswith("root://") or os.path.exists(f)]
    missing = [f for f in files if f not in present]
    return present, missing


# --------------------------------------------------------------------------- main
def extract(args) -> None:
    import ROOT  # noqa: N811  (only available inside sndsw)
    import SndlhcGeo

    files, missing = input_files(args)
    print(f"{len(files)} input files ({len(missing)} missing and skipped)")
    for f in missing[:10]:
        print(f"  missing: {f}")
    chain = ROOT.TChain("cbmsim")
    for f in files:
        chain.Add(f)

    geo = SndlhcGeo.GeoInterface(args.geofile)
    scifi, mufi = geo.modules["Scifi"], geo.modules["MuFilter"]

    features: List[torch.Tensor] = []
    labels: List[int] = []
    stats = {"nutau_cc_dropped": 0, "nc_below_cut": 0, "nc_total": 0, "errors": 0}
    n_entries = chain.GetEntries() if args.max_events is None else min(args.max_events, chain.GetEntries())
    t0 = time.time()
    for i in range(n_entries):
        chain.GetEntry(i)
        try:
            label = truth_label(chain.MCTrack, legacy=args.legacy_labels)
            if label == 16:
                stats["nutau_cc_dropped"] += 1
                continue
            hits = event_hits(chain, scifi, mufi, ROOT)
        except Exception as exc:  # keep going on a corrupt event, but never desynchronise labels
            stats["errors"] += 1
            print(f"event {i} skipped: {exc}", file=sys.stderr)
            continue
        if label == NC:
            stats["nc_total"] += 1
            if len(hits) < args.nc_min_hits:
                stats["nc_below_cut"] += 1
                continue
        features.append(torch.from_numpy(hits))
        labels.append(label)
        if (i + 1) % 10000 == 0:
            print(f"{i + 1}/{n_entries} events, {len(labels)} kept, {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"features": features, "flavours": torch.as_tensor(labels, dtype=torch.int8),
                "feature_name": ["XY", "Z", "Energy", "dettype", "vertical", "time"]}, args.out)
    counts = {c: labels.count(c) for c in sorted(set(labels))}
    print(f"Saved {len(labels)} events to {args.out}: {counts} | {stats}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="Output .pt file")
    p.add_argument("--signal-dir", default=DEFAULT_SIGNAL_DIR)
    p.add_argument("--signal-runs", default="0:400", help="start:stop run folders (default as old 'train' mode)")
    p.add_argument("--skip-signal-runs", type=int, nargs="*", default=[40], help="Run folders to skip")
    p.add_argument("--background-dir", default=DEFAULT_BACKGROUND_DIR)
    p.add_argument("--background-runs", default="1:25", help="start:stop Ntuple folders per energy bin")
    p.add_argument("--geofile", default=DEFAULT_GEOFILE)
    p.add_argument("--nc-min-hits", type=int, default=300, help="Drop NC events with fewer hits (old '300 cut')")
    p.add_argument("--legacy-labels", action="store_true", help="Label nu_tau NC as background, like the old code")
    p.add_argument("--no-signal", action="store_true")
    p.add_argument("--no-background", action="store_true")
    p.add_argument("--max-events", type=int, help="Stop after N chain entries (testing)")
    return p


if __name__ == "__main__":
    extract(build_parser().parse_args())
