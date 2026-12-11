"""Compare the two detectors and WBF on the archived + generated invoice splits."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

try:
    from . import config
    from .wbf_ensemble import WBFEnsemble
except ImportError:
    import config
    from wbf_ensemble import WBFEnsemble


IOU_THRESHOLDS = [0.50 + 0.05 * i for i in range(10)]


def load_split(split, source="all"):
    annotation_path = config.DATA_ROOT / split / "_annotations.coco.json"
    with annotation_path.open(encoding="utf-8") as file:
        data = json.load(file)
    category_names = {int(row["id"]): row["name"] for row in data["categories"]}
    if set(category_names.values()) != set(config.CLASS_NAMES):
        raise ValueError(f"Dataset categories do not match model classes: {category_names}")

    annotations_by_id = defaultdict(list)
    for annotation in data["annotations"]:
        annotations_by_id[int(annotation["image_id"])].append(annotation)
    records = []
    for image in data["images"]:
        image_name = image["file_name"]
        if source == "archived" and not image_name.startswith("real_"):
            continue
        if source == "synthetic" and not image_name.startswith("syn_"):
            continue
        path = config.DATA_ROOT / split / "images" / image["file_name"]
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(f"Could not read dataset image: {path}")
        ground_truth_path = config.DATA_ROOT / split / "ground_truth" / Path(image_name).with_suffix(".json").name
        ground_truth_metadata = (
            json.loads(ground_truth_path.read_text(encoding="utf-8"))
            if ground_truth_path.is_file() else {}
        )
        boxes_by_class = defaultdict(list)
        seen_by_class = defaultdict(set)
        for annotation in annotations_by_id[int(image["id"])]:
            x, y, width, height = map(float, annotation["bbox"])
            class_id = int(annotation["category_id"]) + 1
            box = [x, y, x + width, y + height]
            key = tuple(round(value, 3) for value in box)
            if key not in seen_by_class[class_id]:
                seen_by_class[class_id].add(key)
                boxes_by_class[class_id].append(box)
        if image_name.startswith("real_"):
            image_source = "archived"
        elif image_name.startswith("syn_"):
            image_source = "synthetic"
        else:
            image_source = "unknown"
        records.append({
            "image": frame,
            "image_filename": image_name,
            "source": image_source,
            "cluster_id": ground_truth_metadata.get("pharmacy_id"),
            "boxes_by_class": dict(boxes_by_class),
        })
    return records


def iou_one_to_many(box, boxes):
    if not len(boxes):
        return np.empty((0,), dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    left_top = np.maximum(box[:2], boxes[:, :2])
    right_bottom = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.maximum(right_bottom - left_top, 0.0), axis=1)
    area_one = np.prod(np.maximum(box[2:] - box[:2], 0.0))
    area_boxes = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0.0), axis=1)
    return intersection / np.maximum(area_one + area_boxes - intersection, 1e-9)


def metrics_for(predictions, records):
    per_class = {}
    for class_id, class_name in enumerate(config.CLASS_NAMES, start=1):
        gt_by_image = {
            image_id: np.asarray(record["boxes_by_class"].get(class_id, []), dtype=np.float64).reshape(-1, 4)
            for image_id, record in enumerate(records)
        }
        gt_count = sum(len(boxes) for boxes in gt_by_image.values())
        if not gt_count:
            continue
        class_predictions = []
        for image_id, prediction in enumerate(predictions):
            for box, label, score in zip(prediction["boxes"], prediction["labels"], prediction["scores"]):
                if int(label) == class_id:
                    class_predictions.append((float(score), image_id, np.asarray(box, dtype=np.float64)))
        class_predictions.sort(key=lambda item: item[0], reverse=True)

        ap_by_iou = []
        for iou_threshold in IOU_THRESHOLDS:
            matched = {image_id: set() for image_id in gt_by_image}
            tp = np.zeros(len(class_predictions), dtype=np.float64)
            fp = np.zeros(len(class_predictions), dtype=np.float64)
            for index, (_, image_id, box) in enumerate(class_predictions):
                gt_boxes = gt_by_image[image_id]
                if not len(gt_boxes):
                    fp[index] = 1
                    continue
                overlaps = iou_one_to_many(box, gt_boxes)
                best_index = int(np.argmax(overlaps))
                if overlaps[best_index] >= iou_threshold and best_index not in matched[image_id]:
                    tp[index] = 1
                    matched[image_id].add(best_index)
                else:
                    fp[index] = 1
            if not len(tp):
                ap_by_iou.append(0.0)
                continue
            cumulative_tp = np.cumsum(tp)
            cumulative_fp = np.cumsum(fp)
            recall_curve = cumulative_tp / gt_count
            precision_curve = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
            precision_curve = np.maximum.accumulate(precision_curve[::-1])[::-1]
            samples = np.linspace(0.0, 1.0, 101)
            ap_by_iou.append(float(np.mean([
                precision_curve[recall_curve >= recall].max()
                if np.any(recall_curve >= recall) else 0.0
                for recall in samples
            ])))

        tp_at_operating_point = 0
        fp_at_operating_point = 0
        matched_at_operating_point = {image_id: set() for image_id in gt_by_image}
        for score, image_id, box in class_predictions:
            if score < 0.5:
                continue
            gt_boxes = gt_by_image[image_id]
            if not len(gt_boxes):
                fp_at_operating_point += 1
                continue
            overlaps = iou_one_to_many(box, gt_boxes)
            best_index = int(np.argmax(overlaps))
            if overlaps[best_index] >= 0.5 and best_index not in matched_at_operating_point[image_id]:
                tp_at_operating_point += 1
                matched_at_operating_point[image_id].add(best_index)
            else:
                fp_at_operating_point += 1
        per_class[class_name] = {
            "instances": gt_count,
            "precision_at_50": tp_at_operating_point / max(1, tp_at_operating_point + fp_at_operating_point),
            "recall_at_50": tp_at_operating_point / gt_count,
            "ap50": ap_by_iou[0],
            "ap50_95": float(np.mean(ap_by_iou)),
        }
    return {
        "images": len(records),
        "instances": sum(row["instances"] for row in per_class.values()),
        "precision_at_50": float(np.mean([row["precision_at_50"] for row in per_class.values()])),
        "recall_at_50": float(np.mean([row["recall_at_50"] for row in per_class.values()])),
        "map50": float(np.mean([row["ap50"] for row in per_class.values()])),
        "map50_95": float(np.mean([row["ap50_95"] for row in per_class.values()])),
        "per_class": per_class,
    }


def normalize_prediction(prediction, width, height):
    boxes = np.asarray(prediction["boxes"], dtype=np.float32).reshape(-1, 4).copy()
    if len(boxes):
        boxes[:, [0, 2]] /= width
        boxes[:, [1, 3]] /= height
    return {"boxes": boxes,
            "labels": np.asarray(prediction["labels"], dtype=np.int64),
            "scores": np.asarray(prediction["scores"], dtype=np.float32)}


def fuse_predictions(ensemble, frcnn, yolo, model_weights, iou_threshold, timings=None):
    ensemble.model_weights = model_weights
    fused = []
    for frcnn_pred, yolo_pred in zip(frcnn, yolo):
        started = time.perf_counter() if timings is not None else None
        height, width = frcnn_pred["image_shape"]
        sources = [
            normalize_prediction(frcnn_pred, width, height),
            normalize_prediction(yolo_pred, width, height),
        ]
        boxes_out, scores_out, labels_out = [], [], []
        for class_id, class_name in enumerate(config.CLASS_NAMES, start=1):
            class_sources = []
            for source in sources:
                indices = np.flatnonzero(source["labels"] == class_id)
                class_sources.append({"boxes": source["boxes"][indices],
                                      "scores": source["scores"][indices]})
            boxes, scores, labels = ensemble._fuse_class(
                class_sources, class_name, iou_threshold, config.SKIP_BOX_THRESHOLD
            )
            boxes_out.extend(boxes)
            scores_out.extend(scores)
            labels_out.extend(labels)
        output_boxes = np.asarray(boxes_out, dtype=np.float32).reshape(-1, 4)
        if len(output_boxes):
            output_boxes[:, [0, 2]] *= width
            output_boxes[:, [1, 3]] *= height
        fused.append({"boxes": output_boxes,
                      "scores": np.asarray(scores_out, dtype=np.float32),
                      "labels": np.asarray(labels_out, dtype=np.int64)})
        if timings is not None:
            timings.append(time.perf_counter() - started)
    return fused


def save_metrics_csv(path: Path, split: str, named_results: dict):
    def f1(precision: float, recall: float) -> float:
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    rows = []
    for model_name, result in named_results.items():
        rows.append({
            "dataset": split, "model": model_name, "class_name": "all",
            "images": result["images"], "instances": result["instances"],
            "precision@0.5": result["precision_at_50"],
            "recall@0.5": result["recall_at_50"],
            "F1@0.5": f1(result["precision_at_50"], result["recall_at_50"]),
            "mAP50": result["map50"], "mAP50-95": result["map50_95"],
        })
        for class_name, values in result["per_class"].items():
            rows.append({
                "dataset": split, "model": model_name, "class_name": class_name,
                "images": "", "instances": values["instances"],
                "precision@0.5": values["precision_at_50"],
                "recall@0.5": values["recall_at_50"],
                "F1@0.5": f1(values["precision_at_50"], values["recall_at_50"]),
                "mAP50": values["ap50"], "mAP50-95": values["ap50_95"],
            })
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_prediction_archive(path: Path, split: str, records: list[dict], named_predictions: dict, timing_rows=None):
    """Store image-level boxes so paired, document-level analyses are reproducible."""
    images = []
    for image_index, record in enumerate(records):
        ground_truth = {
            str(class_id): np.asarray(boxes, dtype=np.float64).reshape(-1, 4).tolist()
            for class_id, boxes in record["boxes_by_class"].items()
        }
        per_model = {}
        for model_name, predictions in named_predictions.items():
            prediction = predictions[image_index]
            per_model[model_name] = {
                "boxes": np.asarray(prediction["boxes"], dtype=np.float64).reshape(-1, 4).tolist(),
                "labels": np.asarray(prediction["labels"], dtype=np.int64).tolist(),
                "scores": np.asarray(prediction["scores"], dtype=np.float64).tolist(),
            }
        image_row = {
            "image_id": record["image_filename"],
            "source": record["source"],
            "cluster_id": record.get("cluster_id"),
            "ground_truth": ground_truth,
            "predictions": per_model,
        }
        if timing_rows is not None:
            image_row["inference_seconds"] = {
                model: float(times[image_index]) for model, times in timing_rows.items()
            }
        images.append(image_row)
    payload = {
        "split": split,
        "dataset_root": str(config.DATA_ROOT),
        "class_names": config.CLASS_NAMES,
        "iou_thresholds": IOU_THRESHOLDS,
        "candidate_score_floor": config.SKIP_BOX_THRESHOLD,
        "confidence_operating_threshold": 0.5,
        "iou_operating_threshold": 0.5,
        "timing_scope": "model predict and CPU WBF only; excludes model load, image decode, OCR, persistence, and worker/queue overhead",
        "images": images,
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=config.DEVICE)
    parser.add_argument("--confidence", type=float, default=0.001,
                        help="Candidate score floor for AP evaluation.")
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--save-predictions", action="store_true",
                        help="Save per-image ground truth and model predictions as JSON.")
    args = parser.parse_args()

    records = load_split(args.split)
    ensemble = WBFEnsemble(
        device=args.device,
        confidence_threshold=args.confidence,
        iou_threshold=config.IOU_THRESHOLD,
    )
    warmup_count = min(5, len(records))
    for record in records[:warmup_count]:
        image = record["image"]
        ensemble.faster_rcnn.predict(image, confidence_threshold=args.confidence)
        ensemble.yolo.predict(image, confidence_threshold=args.confidence, imgsz=config.IMAGE_SIZE)
    if args.device == "cuda":
        torch.cuda.synchronize()

    timings = {"faster_rcnn": [], "yolo": []}
    raw_frcnn, raw_yolo = [], []
    for index, record in enumerate(records, start=1):
        image = record["image"]
        height, width = image.shape[:2]
        started = time.perf_counter()
        frcnn_prediction = ensemble.faster_rcnn.predict(
            image, confidence_threshold=args.confidence
        )
        if args.device == "cuda":
            torch.cuda.synchronize()
        timings["faster_rcnn"].append(time.perf_counter() - started)
        started = time.perf_counter()
        yolo_prediction = ensemble.yolo.predict(
            image, confidence_threshold=args.confidence, imgsz=config.IMAGE_SIZE
        )
        if args.device == "cuda":
            torch.cuda.synchronize()
        timings["yolo"].append(time.perf_counter() - started)
        frcnn_prediction["image_shape"] = (height, width)
        yolo_prediction["image_shape"] = (height, width)
        raw_frcnn.append(frcnn_prediction)
        raw_yolo.append(yolo_prediction)
        if index % 25 == 0 or index == len(records):
            print(f"{args.split}: inferred {index}/{len(records)} images", flush=True)

    named_results = {
        "faster_rcnn": metrics_for(raw_frcnn, records),
        "yolo": metrics_for(raw_yolo, records),
    }

    if args.split == "valid":
        sweep_rows = []
        candidates = [
            ("equal", {"faster_rcnn": 0.5, "yolo": 0.5}),
            ("yolo_65", {"faster_rcnn": 0.35, "yolo": 0.65}),
            ("frcnn_65", {"faster_rcnn": 0.65, "yolo": 0.35}),
        ]
        best = None
        for label, weights in candidates:
            for iou_threshold in (0.45, 0.55, 0.65):
                fused = fuse_predictions(ensemble, raw_frcnn, raw_yolo, weights, iou_threshold)
                metrics = metrics_for(fused, records)
                sweep_rows.append({
                    "model": "wbf", "variant": label,
                    "faster_rcnn_weight": weights["faster_rcnn"],
                    "yolo_weight": weights["yolo"], "iou_threshold": iou_threshold,
                    "precision@0.5": metrics["precision_at_50"],
                    "recall@0.5": metrics["recall_at_50"],
                    "mAP50": metrics["map50"], "mAP50-95": metrics["map50_95"],
                })
                candidate = (metrics["map50_95"], metrics["map50"], label, weights, iou_threshold, metrics)
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
        out_dir = args.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "validation_sweep.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=sweep_rows[0].keys())
            writer.writeheader()
            writer.writerows(sweep_rows)
        _, _, variant, weights, iou_threshold, best_metrics = best
        named_results["wbf_selected"] = best_metrics
        selection = {
            "method": "weighted_boxes_fusion",
            "validation_selection_metric": "mAP50-95",
            "variant": variant,
            "model_weights": weights,
            "iou_threshold": iou_threshold,
            "confidence_candidate_floor": args.confidence,
            "validation_metrics": best_metrics,
        }
        with (out_dir / "selected_config.json").open("w", encoding="utf-8") as file:
            json.dump(selection, file, indent=2)
    else:
        out_dir = args.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        selection_path = out_dir / "selected_config.json"
        if not selection_path.is_file():
            selection_path = config.OUTPUT_DIR / "selected_config.json"
        if not selection_path.is_file():
            raise FileNotFoundError("Run the validation sweep before evaluating the test split.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        fusion_timings = []
        fused = fuse_predictions(
            ensemble,
            raw_frcnn,
            raw_yolo,
            selection["model_weights"],
            selection["iou_threshold"],
            timings=fusion_timings,
        )
        named_results["wbf_selected"] = metrics_for(fused, records)
        if args.save_predictions:
            save_prediction_archive(
                out_dir / f"{args.split}_predictions.json",
                args.split,
                records,
                {"faster_rcnn": raw_frcnn, "yolo": raw_yolo, "wbf_selected": fused},
                {**timings, "wbf_fusion": fusion_timings},
            )

        def summarize_latency(values):
            return {
                "count": len(values),
                "mean_seconds": statistics.mean(values) if values else 0.0,
                "median_seconds": statistics.median(values) if values else 0.0,
                "std_seconds": statistics.stdev(values) if len(values) > 1 else 0.0,
                "p90_seconds": float(np.percentile(values, 90)) if values else 0.0,
                "p95_seconds": float(np.percentile(values, 95)) if values else 0.0,
            }

        if args.split == "test":
            latency_report = {
                "split": args.split,
                "device": args.device,
                "warmup_images_per_model": warmup_count,
                "scope": "detector forward/inference and WBF only; excludes model loading, image decode, OCR, DB, Celery/Redis, and preprocessing",
                "cohorts": {},
            }
            cohort_masks = {
                source: [
                    i for i, row in enumerate(records)
                    if source == "all" or row["source"] == source
                ]
                for source in ("all", "archived", "synthetic")
            }
            for source, indices in cohort_masks.items():
                stage_values = {
                    stage: [values[i] for i in indices]
                    for stage, values in {**timings, "wbf_fusion": fusion_timings}.items()
                }
                stage_values["detectors_plus_fusion"] = [
                    sum(stage_values[stage][j] for stage in ("faster_rcnn", "yolo", "wbf_fusion"))
                    for j in range(len(indices))
                ]
                latency_report["cohorts"][source] = {
                    stage: summarize_latency(values) for stage, values in stage_values.items()
                }
            (out_dir / f"{args.split}_latency.json").write_text(
                json.dumps(latency_report, indent=2), encoding="utf-8"
            )

        # The aggregate test split mixes archived invoices and generated documents.
        # Save separate cohort scores so synthetic performance cannot mask the
        # result on the smaller archived subset.
        if args.split == "test":
            for source in ("archived", "synthetic"):
                indices = [i for i, record in enumerate(records) if record["source"] == source]
                cohort_records = [records[i] for i in indices]
                cohort_predictions = {
                    model_name: [model_predictions[i] for i in indices]
                    for model_name, model_predictions in {
                        "faster_rcnn": raw_frcnn,
                        "yolo": raw_yolo,
                        "wbf_selected": fused,
                    }.items()
                }
                cohort_results = {
                    model_name: metrics_for(model_predictions, cohort_records)
                    for model_name, model_predictions in cohort_predictions.items()
                }
                save_metrics_csv(out_dir / f"test_{source}_metrics.csv", f"test_{source}", cohort_results)
                (out_dir / f"test_{source}_metrics.json").write_text(
                    json.dumps(cohort_results, indent=2), encoding="utf-8"
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    save_metrics_csv(out_dir / f"{args.split}_metrics.csv", args.split, named_results)
    (out_dir / f"{args.split}_metrics.json").write_text(
        json.dumps(named_results, indent=2), encoding="utf-8"
    )
    for model_name, result in named_results.items():
        print(
            f"{args.split} {model_name}: P@0.5={result['precision_at_50']:.4f} "
            f"R@0.5={result['recall_at_50']:.4f} mAP50={result['map50']:.4f} "
            f"mAP50-95={result['map50_95']:.4f}",
            flush=True,
        )
    if args.split == "valid":
        print(f"Selected WBF configuration saved to {out_dir / 'selected_config.json'}", flush=True)


if __name__ == "__main__":
    main()
