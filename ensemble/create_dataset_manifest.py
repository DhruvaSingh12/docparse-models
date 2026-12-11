"""Create a content-addressed manifest for the active detection dataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "data"
OUTPUT = ROOT / "Research Paper" / "dataset-split-manifest.json"
SPLITS = ("train", "valid", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    entries: list[dict[str, object]] = []
    split_summaries: dict[str, dict[str, object]] = {}
    for split in SPLITS:
        split_dir = DATA_ROOT / split
        coco_path = split_dir / "_annotations.coco.json"
        coco = json.loads(coco_path.read_text(encoding="utf-8"))
        gt_dir = split_dir / "ground_truth"
        gt_by_image: dict[str, dict[str, object]] = {}
        if gt_dir.exists():
            for gt_path in sorted(gt_dir.glob("*.json")):
                gt = json.loads(gt_path.read_text(encoding="utf-8"))
                gt_by_image[str(gt.get("image_filename", ""))] = gt

        images = sorted((split_dir / "images").glob("*"))
        for image_path in images:
            if not image_path.is_file():
                continue
            gt = gt_by_image.get(image_path.name, {})
            generated = image_path.name.startswith("syn_")
            entries.append(
                {
                    "split": split,
                    "filename": image_path.name,
                    "source_cohort": "generated" if generated else "archived_unlinked",
                    "pharmacy_id": gt.get("pharmacy_id"),
                    "sha256": sha256_file(image_path),
                }
            )

        split_summaries[split] = {
            "image_count": len(images),
            "coco_annotation_count": len(coco.get("annotations", [])),
            "coco_file": coco_path.relative_to(ROOT).as_posix(),
            "coco_sha256": sha256_file(coco_path),
            "ground_truth_count": len(gt_by_image),
        }

    entries.sort(key=lambda row: (str(row["split"]), str(row["filename"])))
    canonical = json.dumps(
        {"images": entries, "splits": split_summaries},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    manifest = {
        "dataset": "DocParse medical bill object detection",
        "data_root": DATA_ROOT.relative_to(ROOT).as_posix(),
        "split_manifest_sha256": hashlib.sha256(canonical).hexdigest(),
        "splits": split_summaries,
        "images": entries,
        "provenance_note": (
            "Generated images are linked to pharmacy IDs when a KIE ground-truth JSON exists. "
            "Archived image-level source invoice IDs are unavailable; archived_unlinked does "
            "not establish source independence."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    print(f"Split manifest SHA-256: {manifest['split_manifest_sha256']}")
    for split, summary in split_summaries.items():
        print(f"{split}: {summary['image_count']} images, {summary['coco_annotation_count']} boxes")


if __name__ == "__main__":
    main()
