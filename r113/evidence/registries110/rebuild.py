"""Derive study registries from local public training files and check archived fingerprints."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import unicodedata
import zipfile


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == expected, f"Unexpected source bytes in {path.name}")
    return data


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf8")


def rank(value):
    return sha256(value.encode("utf8")).digest()


def snips(folder, spec):
    for label, info in sorted(spec["files"].items()):
        choices = [folder / f"train_{label}_full.json", folder / f"{label}.json",
                   folder / f"SNIPS-{label}.json", folder / label / f"train_{label}_full.json"]
        path = next((p for p in choices if p.is_file()), choices[0])
        data = checked(path, info["sha256"])
        try:
            decoded = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            # Retain valid UTF-8 sequences and map each undecodable byte to Latin-1.
            decoded = "".join(chr(ord(c) - 0xdc00) if 0xdc80 <= ord(c) <= 0xdcff else c
                              for c in data.decode("utf8", "surrogateescape"))
        for i, row in enumerate(json.loads(decoded)[label]):
            yield f"{label}:{i}", "".join(x["text"] for x in row["data"]), label


def qic(path, spec):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(io.BytesIO(checked(path, spec["file"]["sha256"]))) as archive:
            data = archive.read("KUAKE-QIC/KUAKE-QIC_train.json")
    else:
        data = path.read_bytes()
    check(sha256(data).hexdigest() == spec["train_sha256"], "Unexpected QIC training bytes")
    for row in json.loads(data):
        yield str(row["id"]), row["query"], row["label"]


def unique(rows, alnum=False):
    first, conflict = {}, set()
    for record in rows:
        _, text, label = record
        key = unicodedata.normalize("NFKC", text).casefold()
        key = "".join(c for c in key if c.isalnum()) if alnum else " ".join(key.split())
        if key and first.setdefault(key, record)[2] != label:
            conflict.add(key)
    return {k: r for k, r in first.items() if k not in conflict}


def language_split(task, rows, spec):
    is_snips = task == "SNIPS"
    prefix = "2117|SNIPS|" if is_snips else "2117|KUAKE-QIC|"
    by_label = defaultdict(list)
    for key, row in unique(rows).items():
        by_label[row[2]].append((rank(prefix + key), row))
    full, cap, query = [], [], []
    for label, group in sorted(by_label.items()):
        # SNIPS preserves input order on ties. QIC compares the entire record.
        ordered = sorted(group, key=(lambda pair: pair[0]) if is_snips else None)
        n = 32 if is_snips else min(32, len(group) // 5)
        query.extend(r for _, r in ordered[:n])
        block = [r for _, r in ordered[n:n + (96 if is_snips else 192)]]
        full.extend(block)

        def key(i):
            return rank(f"rtic-ten|13|{task}|{label}|{block[i][0]}"), i

        cap.extend(block[i] for i in sorted(sorted(range(len(block)), key=key)[:10]))
    streams = {"full": full, "cap10": cap, "query": query}
    for role, items in streams.items():
        check(sha256(packed(items)).hexdigest() == spec["row_sha256"][role],
              f"{task} {role} row fingerprint mismatch")
    return streams


def miccs(path, spec):
    data = checked(path, spec["file"]["sha256"])
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    rows = [(i, r["sen"], int(r["label"])) for i, r in enumerate(reader, 1)]
    distinct = unique(rows, alnum=True)
    exclude = set(spec["exclude"])
    check((len(rows), len(distinct), len(exclude)) == (10000, 9989, 8), "MICCS cleaning mismatch")
    groups = {c: [] for c in range(17)}
    for key, row in distinct.items():
        if row[0] not in exclude:
            groups[row[2]].append((rank("rtic-miccs-v1|" + key), row))
    sizes = [len(g) for g in groups.values()]
    check(sum(sizes) == 9981 and min(sizes) > 20, "MICCS exclusion mismatch")
    total = sum(sizes) - 20 * len(groups)
    shares = [divmod((n - 20) * (total - 8800), total) for n in sizes]
    quotas = [20 + whole for whole, _ in shares]
    missing = sum(sizes) - 8800 - sum(quotas)
    for c in sorted(groups, key=lambda i: (-shares[i][1], i))[:missing]:
        quotas[c] += 1
    role = {}
    for c, group in groups.items():
        for j, (_, row) in enumerate(sorted(group, key=lambda x: (x[0], x[1][0]))):
            role[row[0]] = "cap10" if j < 10 else "full_only" if j < quotas[c] else "query"

    split = "source_row,role\n" + "".join(f"{i},{role[i]}\n" for i in sorted(role))
    check(sha256(split.encode()).hexdigest() == spec["split_sha256"], "MICCS split mismatch")
    counts = Counter((c, role[i]) for i, _, c in rows if i in role)
    table = "label,full,cap10,test\n"
    for c in groups:
        cap = counts[c, "cap10"]
        table += f"{c},{cap + counts[c, 'full_only']},{cap},{counts[c, 'query']}\n"
    check(sha256(table.encode()).hexdigest() == spec["sizes_sha256"], "MICCS class sizes mismatch")
    full = sorted((r for r in rows if role.get(r[0]) in ("cap10", "full_only")),
                  key=lambda r: (r[2], r[0]))
    return {"full": full, "cap10": [r for r in full if role[r[0]] == "cap10"],
            "query": [r for r in rows if role.get(r[0]) == "query"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snips", type=Path, help="directory with the seven training JSON files")
    parser.add_argument("--qic", type=Path, help="CBLUE archive or extracted training JSON")
    parser.add_argument("--miccs", type=Path, help="partial MICCS training CSV")
    parser.add_argument("--out", type=Path, help="optional new JSON file for ordered source IDs only")
    args = parser.parse_args()
    specs = json.loads(Path(__file__).with_name("fingerprints.json").read_bytes())
    output = {}
    for task, path, load in (("SNIPS", args.snips, snips), ("QIC", args.qic, qic),
                             ("MICCS", args.miccs, miccs)):
        if path is None:
            continue
        spec = specs[task]
        streams = load(path, spec)
        if task != "MICCS":
            streams = language_split(task, streams, spec)
        ids = {part: [r[0] for r in records] for part, records in streams.items()}
        check([len(x) for x in ids.values()] == spec["counts"], f"{task} sample sizes mismatch")
        check(len(set(ids["full"] + ids["query"])) == len(ids["full"]) + len(ids["query"]),
              f"{task} repeated ID")
        check(set(ids["cap10"]) <= set(ids["full"]), f"{task} Cap-10 outside Full")
        if "id_sha256" in spec:
            for part, values in ids.items():
                check(sha256(packed(values)).hexdigest() == spec["id_sha256"][part],
                      f"{task} {part} order mismatch")
        output[task] = ids
        print(task, "verified", *[f"{part}={len(values)}" for part, values in ids.items()])
    if not output:
        parser.error("supply at least one training source")
    if args.out:
        with args.out.open("xb") as target:
            target.write(packed(output) + b"\n")


if __name__ == "__main__":
    main()
