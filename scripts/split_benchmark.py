"""Assign a new, unsplit benchmark to dev/regression/holdout once, by product family."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from public_agent.harness.dataset import _key, _UniqueKeysLoader, load_dataset


def split_dataset(source: Path, output: Path, seed: int = 42) -> None:
    source = source.expanduser().resolve()
    output = output.expanduser()
    if output.parent.resolve() != source.parent:
        raise ValueError("Write beside the input so relative paths remain valid")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    data = yaml.load(source.read_text(encoding="utf-8"), Loader=_UniqueKeysLoader)
    if not isinstance(data, dict) or not isinstance(data.get("products"), list):
        raise ValueError("Expected a products list")
    products = data["products"]
    families = {}
    for row in products:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip()
                                               for k in ("family_id", "sku_id", "category")):
            raise ValueError("Each product needs family_id, sku_id and category")
        if "split" in row:
            raise ValueError("Refusing to reassign products with an existing split")
        families.setdefault(_key(row["family_id"]), set()).add(_key(row["category"]))
    if len(families) < 3:
        raise ValueError("At least three product families are required")

    def rank(value: str) -> bytes:
        return hashlib.sha256(f"{seed}:{value}".encode()).digest()

    # Group categories to balance large ones. A multi-category family travels with
    # its first category. Carry the cycle across groups so even 3 families suffice.
    ordered = sorted(families, key=lambda f: (rank(min(families[f])), rank(f)))
    cycle = ("dev", "regression", "holdout", "dev", "dev")
    assignment = {f: cycle[i % len(cycle)] for i, f in enumerate(ordered)}
    for row in products:
        row["split"] = assignment[_key(row["family_id"])]
    products.sort(key=lambda p: _key(p["sku_id"]))

    # Validate before publishing. link() also refuses a destination created concurrently.
    with NamedTemporaryFile("w", encoding="utf-8", dir=source.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        text = (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
                if output.suffix.lower() == ".json" else yaml.safe_dump(data, allow_unicode=True))
        staged.write_text(text, encoding="utf-8")
        load_dataset(staged)
        os.link(staged, output)
    finally:
        staged.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Unsplit YAML or JSON manifest")
    parser.add_argument("--output", required=True, type=Path, help="New manifest in the same directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        split_dataset(args.input, args.output, args.seed)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(args.output)


if __name__ == "__main__":
    main()
