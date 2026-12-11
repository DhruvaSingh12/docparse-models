"""Train Faster R-CNN on the current generated medical bill dataset."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "data"
OUTPUT = Path(__file__).resolve().parent / "output"
CLASS_NAMES = [
    "date_of_reciept",
    "gstin",
    "invoice_no",
    "mobile_no",
    "product_table",
    "store_address",
    "store_name",
    "total_amount",
]
NUM_CLASSES = len(CLASS_NAMES) + 1  # TorchVision reserves label 0 for background.


class CocoDetectionDataset(Dataset):
    def __init__(self, split: str):
        self.image_root = DATA_ROOT / split / "images"
        annotation_path = DATA_ROOT / split / "_annotations.coco.json"
        with annotation_path.open(encoding="utf-8") as f:
            data = json.load(f)

        names_by_id = {int(category["id"]): category["name"] for category in data["categories"]}
        self.category_to_label = {
            category_id: CLASS_NAMES.index(name) + 1
            for category_id, name in names_by_id.items()
        }
        if set(names_by_id.values()) != set(CLASS_NAMES):
            raise ValueError(f"Unexpected categories in {annotation_path}: {names_by_id}")

        self.images = data["images"]
        self.annotations_by_image: dict[int, list[dict]] = defaultdict(list)
        for annotation in data["annotations"]:
            self.annotations_by_image[int(annotation["image_id"])].append(annotation)

        missing = [image["file_name"] for image in self.images
                   if not (self.image_root / image["file_name"]).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} images; first: {missing[0]}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_info = self.images[index]
        image_path = self.image_root / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")
        image_tensor = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255.0

        boxes, labels, seen = [], [], set()
        for annotation in self.annotations_by_image.get(int(image_info["id"]), []):
            x, y, width, height = map(float, annotation["bbox"])
            label = self.category_to_label[int(annotation["category_id"])]
            key = (label, round(x, 3), round(y, 3), round(width, 3), round(height, 3))
            if key in seen:
                continue
            seen.add(key)
            x1, y1 = max(0.0, x), max(0.0, y)
            x2 = min(float(image.width), x + width)
            y2 = min(float(image.height), y + height)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(label)

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([int(image_info["id"])], dtype=torch.int64),
        }
        return image_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(pretrained: bool = True):
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None,
        min_size=640,
        max_size=1024,
        box_detections_per_img=100,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model


def box_iou(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.new_zeros((0,))
    left_top = torch.maximum(box[:2], boxes[:, :2])
    right_bottom = torch.minimum(box[2:], boxes[:, 2:])
    intersection = (right_bottom - left_top).clamp(min=0).prod(dim=1)
    area_a = (box[2:] - box[:2]).clamp(min=0).prod()
    area_b = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(dim=1)
    return intersection / (area_a + area_b - intersection).clamp(min=1e-9)


@torch.inference_mode()
def evaluate(model, loader, device, score_floor=0.001):
    model.eval()
    ground_truth: dict[int, dict[int, torch.Tensor]] = defaultdict(dict)
    predictions: dict[int, list[tuple[float, int, torch.Tensor]]] = defaultdict(list)
    image_count = 0

    for images, targets in loader:
        outputs = model([image.to(device, non_blocking=True) for image in images])
        for target, output in zip(targets, outputs):
            image_id = int(target["image_id"].item())
            image_count += 1
            gt_boxes = target["boxes"]
            gt_labels = target["labels"]
            for class_id in range(1, NUM_CLASSES):
                ground_truth[class_id][image_id] = gt_boxes[gt_labels == class_id]

            keep = output["scores"].detach().cpu() >= score_floor
            boxes = output["boxes"].detach().cpu()[keep]
            labels = output["labels"].detach().cpu()[keep]
            scores = output["scores"].detach().cpu()[keep]
            for box, label, score in zip(boxes, labels, scores):
                predictions[int(label)].append((float(score), image_id, box))

    iou_thresholds = [0.50 + 0.05 * i for i in range(10)]
    class_ap = {}
    for class_id in range(1, NUM_CLASSES):
        gt_by_image = ground_truth[class_id]
        gt_total = sum(len(boxes) for boxes in gt_by_image.values())
        if gt_total == 0:
            continue
        class_predictions = sorted(predictions[class_id], key=lambda row: row[0], reverse=True)
        aps = []
        operating_point_tp = 0
        operating_point_fp = 0
        matched_at_50 = {image_id: set() for image_id in gt_by_image}
        for confidence, image_id, box in class_predictions:
            if confidence < 0.5:
                continue
            gt_boxes = gt_by_image.get(image_id)
            if gt_boxes is None or len(gt_boxes) == 0:
                operating_point_fp += 1
                continue
            overlaps = box_iou(box, gt_boxes)
            best_iou, best_index = overlaps.max(dim=0)
            best_index = int(best_index)
            if float(best_iou) >= 0.5 and best_index not in matched_at_50[image_id]:
                operating_point_tp += 1
                matched_at_50[image_id].add(best_index)
            else:
                operating_point_fp += 1
        for threshold in iou_thresholds:
            matched = {image_id: set() for image_id in gt_by_image}
            tp = np.zeros(len(class_predictions), dtype=np.float64)
            fp = np.zeros(len(class_predictions), dtype=np.float64)
            for pred_index, (_, image_id, box) in enumerate(class_predictions):
                gt_boxes = gt_by_image.get(image_id)
                if gt_boxes is None or len(gt_boxes) == 0:
                    fp[pred_index] = 1
                    continue
                overlaps = box_iou(box, gt_boxes)
                best_iou, best_index = overlaps.max(dim=0)
                best_index = int(best_index)
                if float(best_iou) >= threshold and best_index not in matched[image_id]:
                    tp[pred_index] = 1
                    matched[image_id].add(best_index)
                else:
                    fp[pred_index] = 1

            if len(tp) == 0:
                aps.append(0.0)
                continue
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recall = cum_tp / gt_total
            precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
            precision = np.maximum.accumulate(precision[::-1])[::-1]
            samples = np.linspace(0.0, 1.0, 101)
            aps.append(float(np.mean([
                precision[recall >= sample].max() if np.any(recall >= sample) else 0.0
                for sample in samples
            ])))
        class_ap[class_id] = {
            "ap50": aps[0],
            "ap50_95": float(np.mean(aps)),
            "instances": gt_total,
            "precision_at_50": operating_point_tp / max(1, operating_point_tp + operating_point_fp),
            "recall_at_50": operating_point_tp / gt_total,
        }

    ap50 = float(np.mean([item["ap50"] for item in class_ap.values()])) if class_ap else 0.0
    ap50_95 = float(np.mean([item["ap50_95"] for item in class_ap.values()])) if class_ap else 0.0
    precision = float(np.mean([item["precision_at_50"] for item in class_ap.values()])) if class_ap else 0.0
    recall = float(np.mean([item["recall_at_50"] for item in class_ap.values()])) if class_ap else 0.0
    return {"images": image_count, "precision": precision, "recall": recall,
            "map50": ap50, "map50_95": ap50_95, "per_class": class_ap}


def save_history(path: Path, history: list[dict]):
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "weights").mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(OUTPUT / "torch_hub"))

    model = build_model(pretrained=not args.resume and not args.eval_only)
    model.to(device)
    if args.resume or args.eval_only:
        checkpoint_path = OUTPUT / "weights" / ("best_model.pth" if args.eval_only else "last_checkpoint.pth")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

    if args.eval_only:
        dataset = CocoDetectionDataset(args.split)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                            pin_memory=device.type == "cuda", collate_fn=collate_fn)
        result = evaluate(model, loader, device)
        rows = [{"dataset": args.split, "class_name": "all", "images": result["images"],
                 "instances": sum(v["instances"] for v in result["per_class"].values()),
                 "precision@0.5": result["precision"], "recall@0.5": result["recall"],
                 "mAP50": result["map50"], "mAP50-95": result["map50_95"]}]
        for class_id, values in result["per_class"].items():
            rows.append({"dataset": args.split, "class_name": CLASS_NAMES[class_id - 1],
                         "images": "", "instances": values["instances"],
                         "precision@0.5": values["precision_at_50"],
                         "recall@0.5": values["recall_at_50"],
                         "mAP50": values["ap50"], "mAP50-95": values["ap50_95"]})
        with (OUTPUT / f"{args.split}_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(result, indent=2))
        return

    train_dataset = CocoDetectionDataset("train")
    valid_dataset = CocoDetectionDataset("valid")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
        pin_memory=device.type == "cuda", collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=1, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda", collate_fn=collate_fn,
    )
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.0025, momentum=0.9, weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[15, 21], gamma=0.1)
    start_epoch = 1
    best_map = -1.0
    history = []
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_map = float(checkpoint.get("best_map50_95", -1.0))
        history = checkpoint.get("history", [])

    print(f"Device: {device}; train={len(train_dataset)}; valid={len(valid_dataset)}; batch={args.batch_size}; epochs={args.epochs}", flush=True)
    print("Labels: background=0; medical bill classes=1..8", flush=True)
    patience = 6
    stale_epochs = 0
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0
        started = time.time()
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [{key: value.to(device, non_blocking=True) for key, value in target.items()}
                       for target in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}: {loss_dict}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            total_loss += float(loss.detach())
            if step % 100 == 0 or step == len(train_loader):
                print(f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} loss={float(loss):.4f}", flush=True)

        scheduler.step()
        train_loss = total_loss / max(1, len(train_loader))
        validation = evaluate(model, valid_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mAP50": validation["map50"],
            "val_mAP50-95": validation["map50_95"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.time() - started,
        }
        history.append(row)
        save_history(OUTPUT / "training_history.csv", history)
        print(json.dumps({**row, "val_per_class": validation["per_class"]}), flush=True)

        improved = validation["map50_95"] > best_map
        if improved:
            best_map = validation["map50_95"]
            stale_epochs = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "best_map50_95": best_map}, OUTPUT / "weights" / "best_model.pth")
        else:
            stale_epochs += 1

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_map50_95": best_map,
            "history": history,
        }
        torch.save(checkpoint, OUTPUT / "weights" / "last_checkpoint.pth")
        if stale_epochs >= patience:
            print(f"Early stopping after {patience} epochs without validation mAP50-95 improvement.", flush=True)
            break

    best_checkpoint = torch.load(OUTPUT / "weights" / "best_model.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    torch.save({"model_state_dict": model.state_dict(), "epoch": best_checkpoint["epoch"]},
               OUTPUT / "weights" / "final_model.pth")
    print(f"Best validation checkpoint: epoch {best_checkpoint['epoch']} mAP50-95={best_checkpoint['best_map50_95']:.4f}", flush=True)


if __name__ == "__main__":
    main()
