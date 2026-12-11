"""Weighted fusion for the Faster R-CNN and YOLO medical bill detectors."""

from __future__ import annotations

import cv2
import json
from pathlib import Path
import numpy as np

try:
    from . import config
    from .faster_rcnn_wrapper import FasterRCNNWrapper
    from .yolo_wrapper import YOLOWrapper
except ImportError:  # Support running this file as a script from models/ensemble.
    import config
    from faster_rcnn_wrapper import FasterRCNNWrapper
    from yolo_wrapper import YOLOWrapper


class WBFEnsemble:
    def __init__(
        self,
        faster_rcnn_weights=None,
        yolo_weights=None,
        device=None,
        confidence_threshold=None,
        iou_threshold=None,
        model_weights=None,
    ):
        self.device = device or config.DEVICE
        self.confidence_threshold = (
            config.CONFIDENCE_THRESHOLD if confidence_threshold is None else confidence_threshold
        )
        selected_path = config.OUTPUT_DIR / "selected_config.json"
        selected = None
        if model_weights is None and selected_path.is_file():
            selected = json.loads(selected_path.read_text(encoding="utf-8"))
        self.iou_threshold = (
            iou_threshold if iou_threshold is not None else
            selected["iou_threshold"] if selected else config.IOU_THRESHOLD
        )
        self.model_weights = (
            model_weights if model_weights is not None else
            selected["model_weights"] if selected else config.MODEL_WEIGHTS
        )

        faster_rcnn_weights = Path(faster_rcnn_weights or config.FASTER_RCNN_WEIGHTS)
        yolo_weights = Path(yolo_weights or config.YOLO_WEIGHTS)
        if not faster_rcnn_weights.is_file():
            raise FileNotFoundError(f"Faster R-CNN checkpoint not found: {faster_rcnn_weights}")
        if not yolo_weights.is_file():
            raise FileNotFoundError(f"YOLO checkpoint not found: {yolo_weights}")

        print(f"Loading Faster R-CNN from {faster_rcnn_weights}...")
        self.faster_rcnn = FasterRCNNWrapper(
            weights_path=str(faster_rcnn_weights),
            num_classes=config.NUM_CLASSES + 1,
            device=self.device,
        )
        print(f"Loading YOLO from {yolo_weights}...")
        self.yolo = YOLOWrapper(weights_path=str(yolo_weights), device=self.device)
        print("Ensemble ready")

    @staticmethod
    def _dimensions(image):
        if isinstance(image, np.ndarray):
            height, width = image.shape[:2]
        else:
            width, height = image.size
        return width, height

    @staticmethod
    def _normalize_boxes(boxes, width, height):
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        if len(boxes):
            boxes[:, [0, 2]] /= float(width)
            boxes[:, [1, 3]] /= float(height)
            np.clip(boxes, 0.0, 1.0, out=boxes)
        return boxes

    @staticmethod
    def _iou(one, many):
        if not many:
            return np.empty((0,), dtype=np.float32)
        boxes = np.asarray([item["box"] for item in many], dtype=np.float32)
        left_top = np.maximum(one[:2], boxes[:, :2])
        right_bottom = np.minimum(one[2:], boxes[:, 2:])
        intersection = np.prod(np.maximum(right_bottom - left_top, 0.0), axis=1)
        area_one = np.prod(np.maximum(one[2:] - one[:2], 0.0))
        area_many = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0.0), axis=1)
        return intersection / np.maximum(area_one + area_many - intersection, 1e-9)

    def _class_weights(self, class_name):
        weights = config.CLASS_MODEL_WEIGHTS.get(class_name, self.model_weights)
        values = [float(weights["faster_rcnn"]), float(weights["yolo"])]
        if any(weight <= 0 for weight in values):
            raise ValueError(f"Model weights must be positive: {weights}")
        return values

    def _fuse_class(self, class_predictions, class_name, iou_threshold, skip_box_threshold):
        model_weights = self._class_weights(class_name)
        candidates = []
        for source, prediction in enumerate(class_predictions):
            for box, score in zip(prediction["boxes"], prediction["scores"]):
                score = float(score)
                if score >= skip_box_threshold:
                    candidates.append({
                        "box": np.asarray(box, dtype=np.float32),
                        "score": score,
                        "source": source,
                        "sort_score": score * model_weights[source],
                    })
        candidates.sort(key=lambda item: item["sort_score"], reverse=True)

        fused_boxes, fused_scores, fused_labels = [], [], []
        while candidates:
            seed = candidates.pop(0)
            cluster = [seed]
            remaining = []
            best_by_source = {}
            for candidate in candidates:
                if candidate["source"] == seed["source"]:
                    remaining.append(candidate)
                    continue
                overlap = float(self._iou(seed["box"], [candidate])[0])
                if overlap >= iou_threshold:
                    previous = best_by_source.get(candidate["source"])
                    if previous is None or candidate["sort_score"] > previous["sort_score"]:
                        if previous is not None:
                            remaining.append(previous)
                        best_by_source[candidate["source"]] = candidate
                    else:
                        remaining.append(candidate)
                else:
                    remaining.append(candidate)
            cluster.extend(best_by_source.values())
            chosen_ids = {id(item) for item in cluster[1:]}
            candidates = [item for item in remaining if id(item) not in chosen_ids]

            weighted_scores = np.asarray(
                [item["score"] * model_weights[item["source"]] for item in cluster],
                dtype=np.float64,
            )
            fused_box = np.average(
                np.stack([item["box"] for item in cluster]),
                axis=0,
                weights=weighted_scores,
            )
            fused_score = float(weighted_scores.sum() / sum(
                model_weights[item["source"]] for item in cluster
            ))
            fused_boxes.append(fused_box.tolist())
            fused_scores.append(fused_score)
            fused_labels.append(config.CLASS_NAMES.index(class_name) + 1)

        return fused_boxes, fused_scores, fused_labels

    def predict(
        self,
        image,
        iou_threshold=None,
        skip_box_threshold=None,
        confidence_threshold=None,
        verbose=False,
    ):
        iou_threshold = self.iou_threshold if iou_threshold is None else iou_threshold
        skip_box_threshold = (
            config.SKIP_BOX_THRESHOLD if skip_box_threshold is None else skip_box_threshold
        )
        confidence_threshold = (
            self.confidence_threshold if confidence_threshold is None else confidence_threshold
        )
        width, height = self._dimensions(image)

        frcnn = self.faster_rcnn.predict(image, confidence_threshold=confidence_threshold)
        yolo = self.yolo.predict(
            image,
            confidence_threshold=confidence_threshold,
            imgsz=config.IMAGE_SIZE,
        )
        sources = [frcnn, yolo]
        normalized = []
        for prediction in sources:
            normalized.append({
                "boxes": self._normalize_boxes(prediction["boxes"], width, height),
                "scores": np.asarray(prediction["scores"], dtype=np.float32).reshape(-1),
                "labels": np.asarray(prediction["labels"], dtype=np.int64).reshape(-1),
            })

        fused_boxes, fused_scores, fused_labels = [], [], []
        for class_id, class_name in enumerate(config.CLASS_NAMES, start=1):
            class_sources = []
            for prediction in normalized:
                indices = np.flatnonzero(prediction["labels"] == class_id)
                class_sources.append({
                    "boxes": prediction["boxes"][indices],
                    "scores": prediction["scores"][indices],
                })
            boxes, scores, labels = self._fuse_class(
                class_sources, class_name, iou_threshold, skip_box_threshold
            )
            fused_boxes.extend(boxes)
            fused_scores.extend(scores)
            fused_labels.extend(labels)

        boxes = np.asarray(fused_boxes, dtype=np.float32).reshape(-1, 4)
        if len(boxes):
            boxes[:, [0, 2]] *= width
            boxes[:, [1, 3]] *= height
        labels = np.asarray(fused_labels, dtype=np.int64)
        scores = np.asarray(fused_scores, dtype=np.float32)
        if verbose or config.DEBUG:
            print(f"Faster R-CNN: {len(frcnn['boxes'])}; YOLO: {len(yolo['boxes'])}; fused: {len(boxes)}")
        return {
            "boxes": boxes,
            "labels": labels,
            "scores": scores,
            "class_names": [config.CLASS_NAMES[label - 1] for label in labels],
        }

    def predict_batch(self, images, **kwargs):
        return [self.predict(image, **kwargs) for image in images]

    def visualize_predictions(self, image, predictions, save_path=None, show=False):
        if not isinstance(image, np.ndarray):
            image = np.asarray(image)[:, :, ::-1].copy()
        output = image.copy()
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 0, 128), (0, 165, 255),
        ]
        for box, label, score, class_name in zip(
            predictions["boxes"], predictions["labels"],
            predictions["scores"], predictions["class_names"],
        ):
            x1, y1, x2, y2 = np.round(box).astype(int)
            color = colors[(int(label) - 1) % len(colors)]
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            cv2.putText(output, f"{class_name}: {score:.2f}", (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if save_path:
            cv2.imwrite(str(save_path), output)
        if show:
            cv2.imshow("Ensemble Predictions", output)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return output


if __name__ == "__main__":
    ensemble = WBFEnsemble()
    print(f"Classes: {', '.join(config.CLASS_NAMES)}")
