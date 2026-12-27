"""Offline integrity, aggregate and article-table checks for MTR-CES v2.0.0."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
S1_SHA256 = "3d4319f30bab37509c2af4d3003bbe415405f16c52eabc037b3a4bdbccdcee6f"


def check_data(archive):
    manifest = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"File mismatch: {name}")
        manifest[name] = digest
    evidence = {p for p in manifest if p.startswith("evidence/")}
    if len(evidence) != 410 or len(manifest) != 429:
        raise SystemExit("Incomplete manifest")
    if archive:
        if hashlib.sha256(archive.read_bytes()).hexdigest() != S1_SHA256:
            raise SystemExit("Incorrect archive hash")
        with zipfile.ZipFile(archive) as z:
            if len(z.namelist()) != len(evidence) or set(z.namelist()) != evidence:
                raise SystemExit("Incorrect S1 file list")
            for p in evidence:
                if hashlib.sha256(z.read(p)).hexdigest() != manifest[p]:
                    raise SystemExit(f"Archive mismatch: {p}")
        print("PASS S1 archive and 410 files match the tagged source.", flush=True)
    print("PASS 410 evidence files and 19 article table fragments.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1", type=Path, help="Also verify the separately downloaded ZIP")
    parser.add_argument("--tables-only", action="store_true", help="Omit the full aggregate replay")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Enable Python assertions and unset PYTHONOPTIMIZE.")
    check_data(args.s1)
    if not args.tables_only:
        subprocess.run([sys.executable, "-B", "verify.py"], cwd=ROOT / "evidence", check=True)
    subprocess.run([sys.executable, "-B", "article.py", str(ROOT / "tables"), "--check"],
                   cwd=ROOT / "evidence", check=True)
    if not args.tables_only:
        print("PASS MTR-CES v2.0.0: S1 evidence and Tables 5-12.")


if __name__ == "__main__":
    main()
