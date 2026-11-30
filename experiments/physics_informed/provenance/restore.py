"""Restore exact, small archived JSON records into an independently mounted corpus tree."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def restore(bundle, destination):
    records = json.loads(bundle.read_text())
    destination = destination.resolve()
    for name, record in records.items():
        relative = Path(name)
        target = (destination / relative).resolve()
        if (relative.parts[:2] != ("corpus", "experiments")
                or target.suffix != ".json"
                or not target.is_relative_to(destination)):
            raise ValueError(f"Invalid archive path {name}")
        content = record["content"].encode("utf-8")
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise ValueError(f"Digest mismatch for {name}")
        if target.exists():
            if target.read_bytes() != content:
                raise FileExistsError(f"Existing metadata differs at {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(content)
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=sorted(p.stem for p in HERE.glob("*.json")))
    parser.add_argument("--destination", type=Path, default=ROOT)
    args = parser.parse_args()
    total = restore(HERE / f"{args.campaign}.json", args.destination)
    print(f"Verified or restored {total} metadata records")
