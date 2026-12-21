"""Read the paper's fully turbulent HAM2D polar labels by bounded HTTP range."""

import argparse
import json
from pathlib import Path

import numpy as np

from ps.core import ROOT, digest
from .airfoil_data_subsonic import (ALPHA, COEFFICIENTS, PinnedRangeFile, SOURCE_DOI,
                                   SOURCE_ETAG, SOURCE_URL, write_npz)


WORK = ROOT.parents[1] / "work/airfoil_tandem"
GEOMETRY = WORK / "subsonic/ham2d_transition_source_subset.npz"
GEOMETRY_SHA256 = "428d0aeebf59a438a51d92886a232778ccbdd02d4645b7ec36ff2f70945803bf"
DESTINATION = WORK / "windai_paper/turbulent_re3m_scalars.npz"
GROUP = "turb_model/Re03000000"


def fetch(destination, geometry):
    import h5py

    if digest(geometry) != GEOMETRY_SHA256:
        raise ValueError("The original Wind AI coordinate subset differs from its recorded identity")
    with np.load(geometry, allow_pickle=False) as cached:
        if str(cached["etag"]) != SOURCE_ETAG or str(cached["url"]) != SOURCE_URL:
            raise ValueError("Coordinates belong to a different remote source")
        landmarks = cached["landmarks"]
    with PinnedRangeFile() as remote, h5py.File(remote, "r") as source:
        group = source[GROUP]
        alpha = group["alpha"][...]
        if not np.array_equal(alpha, ALPHA) or landmarks.shape != (1830, 1001, 2):
            raise ValueError("The source geometry or operating grid has changed")
        polar = np.stack([group[name][...] for name in COEFFICIENTS], axis=-1)
        if polar.shape != (len(landmarks), len(alpha), len(COEFFICIENTS)):
            raise ValueError("The source polar dimensions have changed")
        receipt = {"source": SOURCE_DOI, "source_url": SOURCE_URL, "etag": SOURCE_ETAG,
                   "source_group": GROUP, "coordinates_sha256": GEOMETRY_SHA256,
                   "http_range_bytes": remote.downloaded_bytes, "http_requests": remote.request_count,
                   "mach": .10, "reynolds": 3_000_000, "columns": ["cl", "cd", "cm"],
                   "field_targets_downloaded": False}
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_npz(destination, landmarks=landmarks, polar=polar, alpha=alpha,
              receipt=np.asarray(json.dumps(receipt, sort_keys=True)))
    print(json.dumps({**receipt, "output": str(destination), "sha256": digest(destination)}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--geometry", type=Path, default=GEOMETRY)
    args = parser.parse_args(argv)
    fetch(args.output, args.geometry)


if __name__ == "__main__":
    main()
