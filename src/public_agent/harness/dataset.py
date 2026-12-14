"""Versioned product-level evaluation splits with content-based leakage checks."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from ..coupang_pack import load_coupang_product_pack
from ..schemas import VisualInventory
from .eval_suite import VisualProbeSpec

Split = Literal["dev", "regression", "holdout"]
_SPLITS = {"dev", "regression", "holdout"}
_STRICT = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1)
_ID = r"^[\w-][\w.-]{0,95}$"


def _key(value: str) -> str:
    return unicodedata.normalize("NFC", value.strip()).casefold()


class _UniqueKeysLoader(yaml.SafeLoader):
    """Forbid silently reassigning a product to a different split via duplicate keys."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate dataset key in mapping at line {node.start_mark.line + 1}")
        return mapping


class _Probe(VisualProbeSpec):
    model_config = _STRICT
    probe_id: str = Field(pattern=_ID)
    expected_aspect_ratio: str = Field(default="1:1", pattern=r"^[1-9][0-9]{0,4}:[1-9][0-9]{0,4}$")
    acceptance_criteria: list[str] = Field(min_length=1)

    @field_validator("split", mode="before")
    @classmethod
    def _no_probe_split(cls, value):
        raise ValueError("split must be assigned to the product, not a probe")


class _Inventory(VisualInventory):
    model_config = _STRICT
    item_count: Optional[int] = Field(default=None, gt=0)


class BenchmarkProduct(BaseModel):
    model_config = _STRICT
    sku_id: str = Field(pattern=_ID)
    family_id: str
    category: str
    split: Split
    product_json: Path
    image: Path
    extra_person_anchor: Optional[Path] = None
    visual_inventory: Optional[_Inventory] = None
    probes: list[_Probe] = Field(min_length=1)

    @field_validator("product_json", "image", "extra_person_anchor", mode="before")
    @classmethod
    def _resolve(cls, value, info: ValidationInfo):
        if value is None and info.field_name == "extra_person_anchor":
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("expected a nonempty path")
        root = (info.context or {}).get("root", Path.cwd())
        path = (root / value).resolve()
        if not path.is_file():
            raise ValueError("file not found")
        return path

    @field_validator("visual_inventory", mode="before")
    @classmethod
    def _bind_image(cls, value, info: ValidationInfo):
        if value is None:
            return None
        if not isinstance(value, dict) or "anchor_image_path" in value:
            raise ValueError("supply visual inventory without anchor_image_path")
        return dict(value, anchor_image_path=str(info.data.get("image")))


class _Manifest(BaseModel):
    model_config = _STRICT
    version: str
    products: list[BenchmarkProduct] = Field(min_length=1)


@dataclass(frozen=True)
class BenchmarkDataset:
    version: str
    digest: str
    products: list[BenchmarkProduct]

    def select(self, split: Split, *, allow_holdout: bool = False) -> list[BenchmarkProduct]:
        if split not in _SPLITS:
            raise ValueError("select exactly one split: dev, regression or holdout")
        if split == "holdout" and allow_holdout is not True:
            raise ValueError("holdout requires explicit allow_holdout=True")
        return [product for product in self.products if product.split == split]


def _check_ids(ids, field: str) -> None:
    seen = set()
    for value in ids:
        if value.endswith(".") or _key(value) in seen:
            raise ValueError(f"Duplicate or unsafe {field}: {value}")
        seen.add(_key(value))


def _product_identity(product: BenchmarkProduct) -> tuple[str, str]:
    try:
        raw = json.loads(product.product_json.read_bytes())
        pid = raw.get("product_id")
        if type(pid) not in (str, int) or not pid or _key(str(pid)) in ("", "unknown"):
            raise ValueError("expected product_id")
        pack, _ = load_coupang_product_pack(product.product_json, product.image)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{product.sku_id}: invalid product_json or missing product_id") from exc
    # The same platform product can have multiple item IDs. Keep its variants together.
    return _key(pack.platform), _key(pack.product_id)


def _image_identity(path: Path) -> str:
    # Hash decoded pixels too, so a copy with different metadata still stays in one split.
    try:
        with Image.open(path) as image:
            digest = hashlib.sha256(str(image.size).encode())
            digest.update(image.convert("RGBA").tobytes())
            return digest.hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid image: {path.name}") from exc


def load_dataset(path: str | Path) -> BenchmarkDataset:
    """Preflight every split before dispatch. File locations do not affect the digest."""
    path = Path(path).expanduser().resolve()
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeysLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid dataset YAML/JSON") from exc
    manifest = _Manifest.model_validate(data, context={"root": path.parent})
    products = manifest.products
    _check_ids((p.sku_id for p in products), "sku_id")
    if {p.split for p in products} != _SPLITS:
        raise ValueError("Each dataset must contain dev, regression and holdout products")

    owners = {}
    normalized = []
    for product in products:
        _check_ids((probe.probe_id for probe in product.probes), "probe_id")
        for probe in product.probes:
            probe.split = product.split
        identities = [("family_id", _key(product.family_id)), ("product_id", _product_identity(product))]
        row = product.model_dump(exclude={"visual_inventory": {"anchor_image_path"}})
        images = set()
        for field in ("product_json", "image", "extra_person_anchor"):
            asset = getattr(product, field)
            if asset:
                row[field] = hashlib.sha256(asset.read_bytes()).hexdigest()
                if field != "product_json":
                    images.add(_image_identity(asset))
        if any(probe.requires_multi_ref for probe in product.probes) and len(images) != 2:
            raise ValueError(f"{product.sku_id}: multi-reference probe needs a distinct extra_person_anchor")
        identities.extend(("image", digest) for digest in images)
        for identity in identities:
            if owners.setdefault(identity, product.split) != product.split:
                raise ValueError(f"{product.sku_id}: cross-split {identity[0]} leakage")
        normalized.append(row)
    canonical = json.dumps({"version": manifest.version, "products": normalized}, sort_keys=True, ensure_ascii=False)
    return BenchmarkDataset(manifest.version, hashlib.sha256(canonical.encode()).hexdigest(), products)
