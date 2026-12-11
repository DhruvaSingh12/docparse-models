"""Paired image-level bootstrap for detector metrics from saved predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from . import config
    from .benchmark import IOU_THRESHOLDS, iou_one_to_many
except ImportError:
    import config
    from benchmark import IOU_THRESHOLDS, iou_one_to_many


MODELS = ("faster_rcnn", "yolo", "wbf_selected")
BASELINES = ("yolo", "faster_rcnn")
OPERATING_IOU = 0.5
OPERATING_CONFIDENCE = 0.5


def _prepare_model(images: list[dict], model_name: str) -> dict[str, list[dict]]:
    """Precompute each image's confidence-ranked true positives at every IoU."""
    prepared = {name: [] for name in config.CLASS_NAMES}
    for image in images:
        prediction = image["predictions"][model_name]
        boxes = np.asarray(prediction["boxes"], dtype=np.float64).reshape(-1, 4)
        labels = np.asarray(prediction["labels"], dtype=np.int64)
        scores = np.asarray(prediction["scores"], dtype=np.float64)
        gt_by_class = {
            int(class_id): np.asarray(values, dtype=np.float64).reshape(-1, 4)
            for class_id, values in image["ground_truth"].items()
        }
        for class_id, class_name in enumerate(config.CLASS_NAMES, start=1):
            gt_boxes = gt_by_class.get(class_id, np.empty((0, 4), dtype=np.float64))
            selected = np.flatnonzero(labels == class_id)
            order = selected[np.argsort(-scores[selected], kind="stable")]
            pred_boxes = boxes[order]
            pred_scores = scores[order]
            tp_by_iou = []
            for threshold in IOU_THRESHOLDS:
                matched = set()
                tp = np.zeros(len(order), dtype=bool)
                for index, box in enumerate(pred_boxes):
                    if not len(gt_boxes):
                        continue
                    overlap = iou_one_to_many(box, gt_boxes)
                    best = int(np.argmax(overlap))
                    if overlap[best] >= threshold and best not in matched:
                        tp[index] = True
                        matched.add(best)
                tp_by_iou.append(tp)

            op_tp = 0
            op_fp = 0
            matched_op = set()
            for index, (score, box) in enumerate(zip(pred_scores, pred_boxes)):
                if score < OPERATING_CONFIDENCE:
                    continue
                if not len(gt_boxes):
                    op_fp += 1
                    continue
                overlap = iou_one_to_many(box, gt_boxes)
                best = int(np.argmax(overlap))
                if overlap[best] >= OPERATING_IOU and best not in matched_op:
                    op_tp += 1
                    matched_op.add(best)
                else:
                    op_fp += 1
            prepared[class_name].append({
                "scores": pred_scores,
                "gt_count": len(gt_boxes),
                "tp_by_iou": tp_by_iou,
                "op_tp": op_tp,
                "op_fp": op_fp,
            })
    return prepared


def _average_precision(scores: np.ndarray, tp: np.ndarray, gt_count: int) -> float:
    if gt_count == 0 or not len(scores):
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(np.float64)
    fp = 1.0 - tp
    recall = np.cumsum(tp) / gt_count
    precision = np.cumsum(tp) / np.maximum(np.cumsum(tp) + np.cumsum(fp), 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    sample_recall = np.linspace(0.0, 1.0, 101)
    positions = np.searchsorted(recall, sample_recall, side="left")
    valid = positions < len(recall)
    values = np.zeros(101, dtype=np.float64)
    values[valid] = precision[positions[valid]]
    return float(values.mean())


def _measure(sample: np.ndarray, prepared: dict[str, list[dict]]) -> dict:
    per_class = {}
    for class_name, image_rows in prepared.items():
        rows = [image_rows[int(i)] for i in sample]
        gt_count = sum(row["gt_count"] for row in rows)
        scores = np.concatenate([row["scores"] for row in rows]) if rows else np.empty(0)
        aps = []
        for threshold_index in range(len(IOU_THRESHOLDS)):
            tp = np.concatenate([row["tp_by_iou"][threshold_index] for row in rows])
            aps.append(_average_precision(scores, tp, gt_count))
        tp_op = sum(row["op_tp"] for row in rows)
        fp_op = sum(row["op_fp"] for row in rows)
        per_class[class_name] = {
            "instances": gt_count,
            "precision_at_50": tp_op / max(1, tp_op + fp_op),
            "recall_at_50": tp_op / gt_count if gt_count else 0.0,
            "f1_at_50": 0.0,
            "ap50": aps[0],
            "ap50_95": float(np.mean(aps)),
        }
        row = per_class[class_name]
        row["f1_at_50"] = (
            2 * row["precision_at_50"] * row["recall_at_50"]
            / (row["precision_at_50"] + row["recall_at_50"])
            if row["precision_at_50"] + row["recall_at_50"] else 0.0
        )

    precision = float(np.mean([row["precision_at_50"] for row in per_class.values()]))
    recall = float(np.mean([row["recall_at_50"] for row in per_class.values()]))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision_at_50": precision,
        "recall_at_50": recall,
        "f1_at_50": f1,
        "ap50": float(np.mean([row["ap50"] for row in per_class.values()])),
        "ap50_95": float(np.mean([row["ap50_95"] for row in per_class.values()])),
        "per_class": per_class,
    }


def _ci(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "ci95_lower": float(np.percentile(array, 2.5)),
        "ci95_upper": float(np.percentile(array, 97.5)),
    }


def run(input_path: Path, output_path: Path, resamples: int = 1000, seed: int = 42) -> dict:
    archive = json.loads(input_path.read_text(encoding="utf-8"))
    if archive.get("class_names") != config.CLASS_NAMES:
        raise ValueError("Prediction archive class order does not match current model config")
    images = archive["images"]
    prepared = {model: _prepare_model(images, model) for model in MODELS}
    rng = np.random.default_rng(seed)

    output = {
        "archive": str(input_path),
        "bootstrap_unit": "pharmacy cluster for generated invoices; image for archived invoices",
        "resamples": resamples,
        "seed": seed,
        "metrics": ["macro F1 at confidence 0.5 / IoU 0.5", "mAP50", "mAP50-95"],
        "cohorts": {},
    }
    sources = [image["source"] for image in images]
    metric_names = ("f1_at_50", "ap50", "ap50_95")
    for cohort in ("all", "archived", "synthetic"):
        indices = np.asarray([
            i for i, source in enumerate(sources)
            if cohort == "all" or source == cohort
        ], dtype=np.int64)
        if not len(indices):
            continue
        cohort_prepared = {
            model: {
                class_name: [prepared[model][class_name][int(i)] for i in indices]
                for class_name in config.CLASS_NAMES
            }
            for model in MODELS
        }
        cohort_cluster_ids = []
        for i in indices:
            image = images[int(i)]
            cluster_id = image.get("cluster_id") if image["source"] == "synthetic" else None
            if image["source"] == "synthetic" and not cluster_id:
                raise ValueError(f"Missing pharmacy cluster ID for {image['image_id']}")
            cohort_cluster_ids.append(str(cluster_id or image["image_id"]))
        cluster_members = {}
        for local_index, cluster_id in enumerate(cohort_cluster_ids):
            cluster_members.setdefault(cluster_id, []).append(local_index)
        cluster_keys = list(cluster_members)
        observed = {
            model: _measure(np.arange(len(indices)), cohort_prepared[model])
            for model in MODELS
        }
        samples = {model: {metric: [] for metric in metric_names} for model in MODELS}
        deltas = {
            baseline: {metric: [] for metric in metric_names} for baseline in BASELINES
        }
        class_deltas = {
            baseline: {metric: {name: [] for name in config.CLASS_NAMES} for metric in metric_names}
            for baseline in BASELINES
        }
        for iteration in range(resamples):
            chosen_clusters = rng.integers(0, len(cluster_keys), size=len(cluster_keys))
            draw = np.asarray([
                image_index
                for cluster_index in chosen_clusters
                for image_index in cluster_members[cluster_keys[int(cluster_index)]]
            ], dtype=np.int64)
            sample_metrics = {
                model: _measure(draw, cohort_prepared[model]) for model in MODELS
            }
            for model in MODELS:
                for metric in metric_names:
                    samples[model][metric].append(sample_metrics[model][metric])
            for baseline in BASELINES:
                for metric in metric_names:
                    deltas[baseline][metric].append(
                        sample_metrics["wbf_selected"][metric] - sample_metrics[baseline][metric]
                    )
                    for class_name in config.CLASS_NAMES:
                        key = "f1_at_50" if metric == "f1_at_50" else metric
                        class_deltas[baseline][metric][class_name].append(
                            sample_metrics["wbf_selected"]["per_class"][class_name][key]
                            - sample_metrics[baseline]["per_class"][class_name][key]
                        )
            if (iteration + 1) % 100 == 0:
                print(f"{cohort}: bootstrap {iteration + 1}/{resamples}", flush=True)

        cohort_result = {
            "images": int(len(indices)),
            "bootstrap_clusters": len(cluster_keys),
            "bootstrap_unit_counts": {
                "pharmacies": len({
                    str(images[int(i)].get("cluster_id"))
                    for i in indices if images[int(i)]["source"] == "synthetic"
                }),
                "archived_images": sum(images[int(i)]["source"] == "archived" for i in indices),
            },
            "observed": {
                model: {key: value for key, value in values.items() if key != "per_class"}
                | {"per_class": {
                    class_name: {metric: row[metric] for metric in metric_names}
                    for class_name, row in values["per_class"].items()
                }}
                for model, values in observed.items()
            },
            "model_ci95": {
                model: {metric: _ci(values) for metric, values in metric_values.items()}
                for model, metric_values in samples.items()
            },
            "paired_delta_wbf_minus_baseline": {
                baseline: {
                    metric: {
                        "overall": {
                            **_ci(values),
                            "observed_delta": observed["wbf_selected"][metric] - observed[baseline][metric],
                            "bootstrap_fraction_delta_gt_zero": float(np.mean(np.asarray(values) > 0)),
                        },
                        "per_class": {
                            class_name: {
                                **_ci(class_values),
                                "observed_delta": (
                                    observed["wbf_selected"]["per_class"][class_name][
                                        "f1_at_50" if metric == "f1_at_50" else metric
                                    ] - observed[baseline]["per_class"][class_name][
                                        "f1_at_50" if metric == "f1_at_50" else metric
                                    ]
                                ),
                            }
                            for class_name, class_values in class_deltas[baseline][metric].items()
                        },
                    }
                    for metric, values in metric_values.items()
                }
                for baseline, metric_values in deltas.items()
            },
        }
        output["cohorts"][cohort] = cohort_result
        print(f"{cohort}: complete ({len(indices)} images)", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.input, args.output, args.resamples, args.seed)


if __name__ == "__main__":
    main()
