import json
import shutil
from copy import deepcopy

import pytest
import yaml
from PIL import Image

from public_agent.harness.dataset import load_dataset


@pytest.fixture
def manifest(tmp_path):
    products = []
    for i, split in enumerate(("dev", "regression", "holdout")):
        (tmp_path / f"{i}.json").write_text(json.dumps({"product_id": i + 10, "item_id": i}))
        Image.new("RGB", (12, 16), (i, 80, 60)).save(tmp_path / f"{i}.png")
        products.append({
            "sku_id": f"item-{i}", "family_id": f"group-{i}", "category": ["home", "pet", "home"][i],
            "split": split, "product_json": f"{i}.json", "image": f"{i}.png",
            "probes": [{"probe_id": "hero", "archetype": "studio_hero", "goal": "One item",
                        "prompt_template": "Match the reference", "acceptance_criteria": ["No text"]}],
        })
    products[1]["visual_inventory"] = {"item_count": 1, "dominant_colors": ["green"]}
    return {"version": "v1", "products": products}


def write(tmp_path, manifest):
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest))
    return path


def test_manifest_paths_splits_and_portable_content_digest(tmp_path, manifest):
    path = write(tmp_path, manifest)
    dataset = load_dataset(path)
    assert dataset.version == "v1" and len(dataset.digest) == 64
    assert all(probe.split == row.split for row in dataset.products for probe in row.probes)
    assert dataset.select("dev")[0].visual_inventory is None
    product, = dataset.select("regression")
    assert product.image == tmp_path / "1.png" and product.product_json == tmp_path / "1.json"
    assert product.visual_inventory.anchor_image_path == str(product.image)
    assert product.visual_inventory.item_count == 1
    with pytest.raises(ValueError, match="holdout"):
        dataset.select("holdout")
    assert [p.sku_id for p in dataset.select("holdout", allow_holdout=True)] == ["item-2"]
    for split in ("", "all", "train"):
        with pytest.raises(ValueError):
            dataset.select(split, allow_holdout=True)

    # Neither location nor YAML vs JSON serialization alters the dataset identity.
    moved = tmp_path / "copy"
    shutil.copytree(tmp_path, moved)
    other = moved / "manifest.json"
    other.write_text(json.dumps(manifest, sort_keys=True))
    assert load_dataset(other).digest == dataset.digest
    (moved / "0.json").write_text('{"product_id": 10, "title": "revised"}')
    assert load_dataset(other).digest != dataset.digest
    Image.new("RGB", (15, 15)).save(tmp_path / "2.png")
    assert load_dataset(path).digest != dataset.digest


@pytest.mark.parametrize("cause", ["family_id", "product_id", "image", "extra_person_anchor"])
def test_variant_leakage_refused_before_any_split_runs(tmp_path, manifest, cause):
    dev, _, holdout = manifest["products"]
    if cause == "family_id":
        holdout["family_id"] = dev["family_id"].upper()
    elif cause == "product_id":
        (tmp_path / holdout["product_json"]).write_text('{"product_id": "10", "item_id": "another"}')
    else:
        with Image.open(tmp_path / dev["image"]) as image:
            image.save(tmp_path / "renamed.bmp")
        holdout[cause] = "renamed.bmp"
    with pytest.raises(ValueError, match="cross-split"):
        load_dataset(write(tmp_path, manifest))


def test_repeated_family_within_split_and_per_product_probes(tmp_path, manifest):
    variant = deepcopy(manifest["products"][0])
    variant.update(sku_id="item-0-b", product_json="variant.json", extra_person_anchor="person.png")
    Image.new("RGB", (12, 16), "red").save(tmp_path / "person.png")
    (tmp_path / "variant.json").write_text('{"product_id": "10", "item_id": 3}')
    variant["probes"][0]["requires_multi_ref"] = True
    manifest["products"].append(variant)
    assert len(load_dataset(write(tmp_path, manifest)).select("dev")) == 2


def test_multi_reference_requires_distinct_pixels(tmp_path, manifest):
    product = manifest["products"][0]
    product["probes"][0]["requires_multi_ref"] = True
    with Image.open(tmp_path / product["image"]) as source:
        source.save(tmp_path / "copy.bmp")
    product["extra_person_anchor"] = "copy.bmp"
    with pytest.raises(ValueError, match="distinct"):
        load_dataset(write(tmp_path, manifest))


@pytest.mark.parametrize("scope, field, value", [
    ("manifest", "version", " "), ("manifest", "unexpected", 5),
    ("sku", "sku_id", "ITEM-0"), ("sku", "sku_id", "../escape"),
    ("sku", "split", "all"), ("sku", "split", "regression"),
    ("sku", "category", ""), ("sku", "image", "missing.png"), ("sku", "image", "0.json"),
    ("sku", "visual_inventory", {"anchor_image_path": "unbound.png"}),
    ("sku", "probes", []), ("probe", "split", "train"), ("probe", "probe_id", "../bad"),
    ("probe", "goal", " "), ("probe", "expected_aspect_ratio", "1:0"),
    ("probe", "expected_aspect_ratio", "1.0"), ("probe", "requires_multi_ref", True),
    ("probe", "acceptance_criteria", []), ("probe", "expected_lines", [" "]), ("probe", "unknown", 2),
])
def test_manifest_errors_fail_preflight(tmp_path, manifest, scope, field, value):
    sku = manifest["products"][-1]
    target = {"manifest": manifest, "sku": sku, "probe": sku["probes"][0]}[scope]
    target[field] = value
    with pytest.raises(ValueError):
        load_dataset(write(tmp_path, manifest))


def test_reject_duplicate_probe_and_malformed_pack(tmp_path, manifest):
    probes = manifest["products"][0]["probes"]
    probes.append(dict(probes[0], probe_id="HERO"))
    with pytest.raises(ValueError, match="probe_id"):
        load_dataset(write(tmp_path, manifest))
    probes.pop()
    for raw in ("[]", "{}", "not-json", '{"product_id":false}', '{"product_id":1,"attributes":"bad"}'):
        (tmp_path / "0.json").write_text(raw)
        with pytest.raises(ValueError, match="product_json"):
            load_dataset(write(tmp_path, manifest))


def test_duplicate_split_cannot_override_holdout(tmp_path, manifest):
    path = write(tmp_path, manifest)
    path.write_text(path.read_text().replace("split: dev", "split: holdout\n  split: dev"))
    with pytest.raises(ValueError, match="Duplicate dataset key"):
        load_dataset(path)
