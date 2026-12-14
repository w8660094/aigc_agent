"""Generate synthetic product packs and paired image fixtures for an offline smoke test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

# Each family appears in exactly one split. These are deliberately simple test shapes.
PRODUCTS = [
    ("dev", "home", "coaster", "teal"),
    ("dev", "pet", "ball", "tomato"),
    ("dev", "auto", "tire", "dimgray"),
    ("regression", "home", "placemat", "navy"),
    ("regression", "pet", "bowl", "royalblue"),
    ("regression", "auto", "reflector", "orange"),
    ("holdout", "home", "clock", "purple"),
    ("holdout", "pet", "frisbee", "green"),
    ("holdout", "auto", "mirror", "slategray"),
]


def render(family: str, color: str) -> Image.Image:
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    if family == "placemat":
        draw.rounded_rectangle((58, 128, 454, 384), 16, fill=color)
        draw.rectangle((74, 144, 438, 368), outline="white", width=4)
    elif family == "bowl":
        draw.pieslice((76, 88, 436, 400), 0, 180, fill=color)
        draw.ellipse((76, 196, 436, 292), fill="aliceblue", outline=color, width=12)
    elif family == "reflector":
        draw.polygon([(256, 64), (458, 412), (54, 412)], fill=color)
        draw.polygon([(256, 152), (382, 368), (130, 368)], fill="white")
    elif family == "mirror":
        draw.rectangle((240, 320, 272, 412), fill=color)
        draw.rounded_rectangle((48, 136, 464, 352), 72, fill="lightblue", outline=color, width=22)
    else:
        draw.ellipse((86, 86, 426, 426), fill=color)
        if family == "clock":
            draw.line([(256, 134), (256, 256), (352, 294)], fill="white", width=14)
        elif family == "ball":
            draw.arc((102, 96, 410, 416), 35, 145, fill="white", width=14)
            draw.ellipse((156, 144, 206, 182), fill="white")
        elif family == "tire":
            draw.ellipse((168, 168, 344, 344), fill="white")
        elif family == "frisbee":
            draw.ellipse((123, 123, 389, 389), outline="white", width=9)
    return image


def make_demo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    products = []
    for split, category, family, color in PRODUCTS:
        sku = f"demo-{family}"
        title = f"Synthetic {color} {family}"
        pack = root / "products" / sku
        pack.mkdir(parents=True)
        image = render(family, color)
        image.save(pack / "reference.png")
        product = {
            "platform": "coupang", "product_id": sku, "title": title,
            "category_path": [category, family], "images": [{"local_path": "reference.png"}],
        }
        (pack / "product.json").write_text(json.dumps(product, indent=2) + "\n", encoding="utf-8")
        products.append({
            "sku_id": sku, "family_id": family, "category": category, "split": split,
            "product_json": f"products/{sku}/product.json", "image": f"products/{sku}/reference.png",
            "visual_inventory": {"item_count": 1, "dominant_colors": [color], "objective_summary": title},
            "probes": [{
                "probe_id": "hero", "archetype": "studio_hero",
                "goal": f"Square studio image of one {family}",
                "prompt_template": f"Center the reference {color} {family} on white. No text.",
                "acceptance_criteria": [f"Exactly one {color} {family}", "No lettering"],
                "expected_aspect_ratio": "1:1", "expected_lines": [],
            }],
        })
        # Deliberately inject two improvements and one regression per split.
        passing_side = "baseline" if category == "auto" else "candidate"
        for side in ("baseline", "candidate"):
            target = root / side / sku
            target.mkdir(parents=True)
            width = 512 if side == passing_side else 768
            canvas = Image.new("RGB", (width, 512), "white")
            canvas.paste(image, ((width - 512) // 2, 0))
            canvas.save(target / "hero.png")

    manifest = yaml.safe_dump({"version": "v1", "products": products}, sort_keys=False)
    (root / "dataset.yaml").write_text("# Synthetic fixtures for offline testing only\n" + manifest, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for synthetic data")
    args = parser.parse_args()
    try:
        make_demo(args.output_dir)
    except FileExistsError:
        parser.error("Output directory already exists. Select a new directory.")
    print(args.output_dir / "dataset.yaml")
