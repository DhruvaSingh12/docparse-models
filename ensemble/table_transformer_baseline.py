"""Evaluate cached Microsoft Table Transformer on product-table localization only."""

from __future__ import annotations

import hashlib
import json
import argparse
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoImageProcessor, TableTransformerForObjectDetection

import config
from benchmark import load_split, metrics_for, save_metrics_csv, save_prediction_archive


MODEL_DIR = Path(
    r"F:\huggingface\hub\models--microsoft--table-transformer-detection"
    r"\snapshots\2357cbe2b5a5d1c03e54f32764f06058933b65ab"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "current" / "table_transformer_baseline"
SPLIT = "test"
PRODUCT_TABLE_ID = config.CLASS_NAMES.index("product_table") + 1
WARMUP_IMAGES = 5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def product_table_records(records: list[dict]) -> list[dict]:
    return [
        {**record, "boxes_by_class": ({PRODUCT_TABLE_ID: record["boxes_by_class"][PRODUCT_TABLE_ID]}
                                       if PRODUCT_TABLE_ID in record["boxes_by_class"] else {})}
        for record in records
    ]


def predict(model, processor, frame: np.ndarray) -> dict[str, np.ndarray]:
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    inputs = processor(images=image, return_tensors="pt").to(config.DEVICE)
    with torch.inference_mode():
        output = model(**inputs)
    result = processor.post_process_object_detection(
        output, threshold=0.0, target_sizes=[(height, width)]
    )[0]
    boxes = result["boxes"].detach().cpu().numpy().astype(np.float32)
    scores = result["scores"].detach().cpu().numpy().astype(np.float32)
    # The public checkpoint labels table and table-rotated. Both denote the
    # product-table region for this deliberately narrow localization baseline.
    labels = np.full(len(scores), PRODUCT_TABLE_ID, dtype=np.int64)
    return {"boxes": boxes, "labels": labels, "scores": scores}


def compare_product_table_models() -> None:
    records = load_split(SPLIT)
    scoped_records = product_table_records(records)
    detector_archive_path = config.OUTPUT_DIR / "source_audit" / "test_predictions.json"
    if not detector_archive_path.is_file():
        raise FileNotFoundError(
            "The trained-detector comparison requires the saved archive at "
            f"{detector_archive_path}; run the ensemble test evaluation first."
        )
    transformer_archive = json.loads(
        (OUTPUT_DIR / "test_product_table_predictions.json").read_text(encoding="utf-8")
    )
    detector_archive = json.loads(detector_archive_path.read_text(encoding="utf-8"))
    expected_ids = [record["image_filename"] for record in records]
    transformer_rows = transformer_archive["images"]
    detector_rows = detector_archive["images"]
    if ([row["image_id"] for row in transformer_rows] != expected_ids
            or [row["image_id"] for row in detector_rows] != expected_ids):
        raise ValueError("Saved prediction archives do not match the current test image ordering")

    model_predictions: dict[str, list[dict[str, np.ndarray]]] = {}
    transformer_name = "microsoft_table_transformer"
    model_predictions[transformer_name] = [
        {key: np.asarray(row["predictions"]["table_transformer_detection"][key])
         for key in ("boxes", "labels", "scores")}
        for row in transformer_rows
    ]
    for model_name in ("faster_rcnn", "yolo", "wbf_selected"):
        model_predictions[model_name] = [
            {key: np.asarray(row["predictions"][model_name][key])
             for key in ("boxes", "labels", "scores")}
            for row in detector_rows
        ]

    aggregate = {
        name: metrics_for(predictions, scoped_records)
        for name, predictions in model_predictions.items()
    }
    source_metrics = {}
    for source in ("archived", "synthetic"):
        indexes = [i for i, row in enumerate(records) if row["source"] == source]
        selected_records = product_table_records([records[i] for i in indexes])
        source_metrics[source] = {
            name: metrics_for([predictions[i] for i in indexes], selected_records)
            for name, predictions in model_predictions.items()
        }

    payload = {
        "scope": "product_table localization only; not an eight-class comparison",
        "split": SPLIT,
        "metric_method": "shared ensemble benchmark evaluator; confidence threshold 0.5; IoU operating point 0.5; AP over IoU 0.50:0.05:0.95",
        "aggregate": aggregate,
        "source_metrics": source_metrics,
    }
    (OUTPUT_DIR / "test_product_table_comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    save_metrics_csv(OUTPUT_DIR / "test_product_table_comparison.csv", SPLIT, aggregate)
    for source, results in source_metrics.items():
        save_metrics_csv(
            OUTPUT_DIR / f"test_product_table_comparison_{source}.csv",
            f"{SPLIT}_{source}", results,
        )
    print(f"Comparison results: {OUTPUT_DIR / 'test_product_table_comparison.json'}")


def main(compare_only: bool = False) -> None:
    if compare_only:
        compare_product_table_models()
        return
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Cached Table Transformer weights not found: {MODEL_DIR}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected GPU environment")
    torch.backends.cudnn.benchmark = True
    model = TableTransformerForObjectDetection.from_pretrained(
        str(MODEL_DIR), local_files_only=True
    ).eval().to(config.DEVICE)
    processor = AutoImageProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)

    records = load_split(SPLIT)
    predictions: list[dict[str, np.ndarray]] = []
    durations: list[float] = []
    for index, record in enumerate(records):
        started = time.perf_counter()
        prediction = predict(model, processor, record["image"])
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - started)
        predictions.append(prediction)
        if (index + 1) % 50 == 0 or index + 1 == len(records):
            print(f"Inferred {index + 1}/{len(records)} test images")

    scoped_records = product_table_records(records)
    all_metrics = metrics_for(predictions, scoped_records)
    named_results = {"table_transformer_detection": all_metrics}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_metrics_csv(OUTPUT_DIR / "test_product_table_metrics.csv", SPLIT, named_results)
    save_prediction_archive(
        OUTPUT_DIR / "test_product_table_predictions.json",
        SPLIT,
        records,
        {"table_transformer_detection": predictions},
        {"table_transformer_detection": durations},
    )

    source_results = {}
    for source in ("archived", "synthetic"):
        selected = [index for index, row in enumerate(records) if row["source"] == source]
        source_results[source] = metrics_for(
            [predictions[index] for index in selected],
            product_table_records([records[index] for index in selected]),
        )

    checkpoint_file = MODEL_DIR / "model.safetensors"
    payload = {
        "baseline": "Microsoft Table Transformer detection",
        "scope": "product_table localization only; not comparable to eight-class invoice detection",
        "pretraining_domain": "PubTables-1M table detection",
        "split": SPLIT,
        "images": len(records),
        "ground_truth_class": "product_table",
        "prediction_label_mapping": {"table": "product_table", "table rotated": "product_table"},
        "prediction_threshold_for_ap": 0.0,
        "operating_point_confidence_threshold": 0.5,
        "iou_threshold_for_operating_point": 0.5,
        "iou_thresholds_for_map": [round(0.50 + 0.05 * i, 2) for i in range(10)],
        "warmup_images": WARMUP_IMAGES,
        "latency_seconds_including_image_conversion_and_processor": {
            "mean": float(np.mean(durations[WARMUP_IMAGES:])),
            "median": float(np.median(durations[WARMUP_IMAGES:])),
            "p90": float(np.percentile(durations[WARMUP_IMAGES:], 90)),
            "p95": float(np.percentile(durations[WARMUP_IMAGES:], 95)),
            "images_per_second": float(1 / np.mean(durations[WARMUP_IMAGES:])),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "timm": __import__("timm").__version__,
        },
        "checkpoint_sha256": sha256_file(checkpoint_file),
        "model_metrics": all_metrics,
        "source_metrics": source_results,
    }
    (OUTPUT_DIR / "test_product_table_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"metrics": all_metrics, "source_metrics": source_results}, indent=2))
    print(f"Results: {OUTPUT_DIR}")
    if (config.OUTPUT_DIR / "source_audit" / "test_predictions.json").is_file():
        compare_product_table_models()
    else:
        print("Skipped same-class detector comparison; no source_audit predictions archive is available.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-only", action="store_true", help="compare saved predictions without rerunning inference")
    args = parser.parse_args()
    main(compare_only=args.compare_only)
