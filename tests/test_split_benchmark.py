import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from public_agent.harness.dataset import load_dataset

script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/split_benchmark.py"))
main, split_dataset = script["main"], script["split_dataset"]


@pytest.fixture
def unsplit(tmp_path):
    products = []
    for i in range(10):
        Image.new("RGB", (8, 8), (i, i, 1)).save(tmp_path / f"{i}.png")
        (tmp_path / f"{i}.json").write_text(json.dumps({"product_id": 100 + i}))
        products.append({
            "sku_id": f"sku{i}", "family_id": f"group{i}", "category": "home" if i < 5 else "pet",
            "product_json": f"{i}.json", "image": f"{i}.png",
            "probes": [{"probe_id": "hero", "archetype": "studio_hero", "goal": "Show one item",
                        "prompt_template": "Match the photo", "acceptance_criteria": ["No text"]}],
        })
    products.append(dict(products[0], sku_id="variant", family_id=" GROUP0 "))
    return {"version": "v1", "products": products}


def test_initial_split_is_pinned_and_independent_of_input_order(tmp_path, unsplit, monkeypatch):
    source = tmp_path / "source.yaml"
    first, second = tmp_path / "one.yaml", tmp_path / "two.yaml"
    source.write_text(yaml.safe_dump(unsplit))
    monkeypatch.setattr(sys, "argv", ["split_benchmark.py", "--input", str(source), "--output", str(first),
                                     "--seed", "42"])
    main()
    rows = load_dataset(first).products
    assigned = {row.sku_id: row.split for row in rows}
    assert assigned["sku0"] == assigned["variant"]
    for category in ("home", "pet"):
        counts = Counter(row.split for row in rows if row.category == category and row.sku_id != "variant")
        assert counts == {"dev": 3, "regression": 1, "holdout": 1}

    unsplit["products"].reverse()
    source.write_text(yaml.safe_dump(unsplit))
    split_dataset(source, second, 42)
    assert first.read_bytes() == second.read_bytes()
    source.write_text(json.dumps(unsplit))
    other = tmp_path / "other.json"
    split_dataset(source, other, 17)
    assert assigned != {row.sku_id: row.split for row in load_dataset(other).products}
    assert json.loads(other.read_text())["version"] == "v1"


@pytest.mark.parametrize("case", ["existing", "nested", "assigned", "few", "image", "identity", "duplicate"])
def test_bad_split_never_publishes_or_replaces(tmp_path, unsplit, case):
    source, output = tmp_path / "source.yaml", tmp_path / "out.yaml"
    rows = unsplit["products"] = unsplit["products"][:3]
    if case == "existing":
        output.write_text("preserve")
    elif case == "nested":
        output = tmp_path / "nested" / "out.yaml"
    elif case == "assigned":
        rows[1]["split"] = "holdout"
    elif case == "few":
        rows.pop()
    elif case == "image":
        rows[1]["image"] = rows[2]["image"]
    elif case == "identity":
        rows[0]["product_json"] = rows[1]["product_json"]
    source.write_text(yaml.safe_dump(unsplit) + ("version: v2\n" if case == "duplicate" else ""))
    original = source.read_bytes()
    before = set(tmp_path.iterdir())
    with pytest.raises((ValueError, FileExistsError)):
        split_dataset(source, output)
    assert set(tmp_path.iterdir()) == before and source.read_bytes() == original
    if case == "existing":
        assert output.read_text() == "preserve"
