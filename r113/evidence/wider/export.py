"""Export grouped correctness and agreement from authorized frozen input files."""

from pathlib import Path
from collections import Counter
import csv
import hashlib
import sys
import numpy as np


def write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def canonical(gold, labels):
    c = {gold: 0}
    return tuple(c.setdefault(x, len(c)) for x in labels)


def export(base, acid, tmp, out):
    rows = []
    stats = []
    for s in ("full", "cap10"):
        for name in (
            "BANKING77",
            "HWU64",
            "SNIPS",
            "QIC",
            "Curekart",
            "SOFMattress",
            "MICCS",
            "ACID",
        ):
            if name == "ACID":
                with (acid / "private/gold.npy").open("rb") as f:
                    assert (
                        hashlib.file_digest(f, "sha256").hexdigest()
                        == "bbbe24117ac478daa9ccbf408df5a1c6706c7844db1fb0bd0bbb61223c97fad5"
                    )
                g = np.load(acid / "private/gold.npy")
                with np.load(tmp / (s + "-labels.npz")) as z:
                    pred = z["pred"]
                    stats.append([s, *z["summary"], float(z["err"])])
                codes = [canonical(y, p) for y, p in zip(g, pred, strict=True)]
            else:
                f = name + "-" + s + ".npz"
                with np.load(base / "binding17/rows" / f) as z:
                    g = z["gold"]
                with np.load(base / "search20/rows" / f) as z:
                    assert np.array_equal(z["codes"][:, :4], z["codes"][:, 4:8])
                    codes = [canonical(0, p) for p in z["codes"][:, 4:8]]
                with np.load(base / "four/rows" / f) as z:
                    assert np.array_equal(g == z["pred"][:, 0], np.array(codes)[:, 0] == 0)
            counts = Counter((y, *p) for y, p in zip(g, codes, strict=True))
            rows.extend((name, s, *key, n) for key, n in sorted(counts.items()))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "counts.csv", "dataset setting label CES C A Exact n", rows)
    write(
        out / "screen.csv",
        "setting cells survivors contested_decisions contested_cells contested_triangles possible_triangles verified_cells verified_triangles verified_exclusions max_A_error",
        stats,
    )


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
