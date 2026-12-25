"""Extract a balanced subset of DFDC videos from a sample zip.

The full dataset is ~60 GB / ~15k clips; we only need a few hundred for a
cross-dataset eval. This lists the ``.mp4`` members of the (already downloaded)
zip, joins them with the official DFDC labels (``metadata.csv``), picks
``--per-class`` real + fake, extracts **only those**, and writes a DFDC-style
``metadata.json`` next to them (so :func:`discover_dfdc` labels them).

Usage (with the zip saved as ``data/raw/dfdc/dfdc-sample.zip``, not unzipped):

    python scripts/build_dfdc_subset.py
    rm data/raw/dfdc/dfdc-sample.zip          # reclaim the 60 GB
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import zipfile
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", default="data/raw/dfdc/dfdc-sample.zip")
    p.add_argument("--labels", default="data/raw/dfdc/labels/metadata.csv")
    p.add_argument("--out", default="data/raw/dfdc", help="extraction root")
    p.add_argument("--per-class", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    # filename -> REAL/FAKE
    labels: dict[str, str] = {}
    with open(args.labels, newline="") as fh:
        for row in csv.DictReader(fh):
            labels[row["filename"]] = row["label"].upper()

    zf = zipfile.ZipFile(args.zip)
    members = [m for m in zf.namelist() if m.lower().endswith(".mp4")]

    def base(member: str) -> str:
        return member.rsplit("/", 1)[-1]

    reals = [m for m in members if labels.get(base(m)) == "REAL"]
    fakes = [m for m in members if labels.get(base(m)) == "FAKE"]
    rng = random.Random(args.seed)
    rng.shuffle(reals)
    rng.shuffle(fakes)
    pick = reals[: args.per_class] + fakes[: args.per_class]
    print(f"Zip: {len(reals)} real / {len(fakes)} fake disponibles -> extraction de {len(pick)}")
    if not pick:
        raise SystemExit("Aucun clip sélectionné (labels/zip ne matchent pas ?).")

    out = Path(args.out)
    for member in pick:
        zf.extract(member, out)

    # metadata.json next to the extracted videos (members look like "dfdc-sample/xxx.mp4")
    subdir = out / members[0].split("/", 1)[0] if "/" in members[0] else out
    meta = {base(m): {"label": labels[base(m)]} for m in pick}
    (subdir / "metadata.json").write_text(json.dumps(meta))
    print(f"metadata.json -> {subdir / 'metadata.json'} ({len(meta)} clips étiquetés)")


if __name__ == "__main__":
    main()
