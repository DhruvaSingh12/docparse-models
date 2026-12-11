# DocParse Models

This repository contains the object-detection models and evaluation tools used by DocParse to localize eight regions on medical bills. It includes YOLO11n, Faster R-CNN with a ResNet-50 FPN backbone, and a Weighted Boxes Fusion (WBF) ensemble.

The project-level data, application pipeline, and evaluation reports are maintained in the [DocParse repository](https://github.com/DhruvaSingh12/docparse). This repository focuses on training and detector evaluation.

## Models

| Model | Implementation | Training record |
|---|---|---|
| YOLO11n | Ultralytics | 100 epochs at 640-pixel image size; batch size 16 |
| Faster R-CNN | TorchVision Faster R-CNN with ResNet-50 FPN | 25 epochs; 640-pixel short side, 1,024-pixel maximum side; batch size 2 |
| WBF ensemble | YOLO11n and Faster R-CNN | Equal model weights (0.50 each), IoU threshold 0.55 |

The WBF configuration was selected on the validation split by mAP50–95. The shared evaluator uses confidence 0.50 and IoU 0.50 for operating-point precision and recall, and averages AP over IoU thresholds 0.50 through 0.95.

## Test Results

The common detector test split contains 335 images and 2,680 scored object instances. It combines 60 archived images and 275 generated medical bills. Detector metrics measure region localization, not end-to-end field extraction.

| Model | Precision | Recall | F1 | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| Faster R-CNN | 0.978 | 0.987 | 0.983 | 0.990 | 0.855 |
| YOLO11n | 0.994 | 0.970 | 0.982 | 0.988 | 0.859 |
| WBF ensemble | 0.978 | 0.986 | 0.982 | 0.990 | 0.890 |

The ensemble has similar fixed-threshold F1 to the individual detectors. Its clearest aggregate improvement is mAP50–95. Source-separated results and per-class metrics are available in `ensemble/outputs/current/` and in the evaluation documentation in the DocParse repository.

## Classes

The models use the following eight classes, in label order:

1. `date_of_reciept`
2. `gstin`
3. `invoice_no`
4. `mobile_no`
5. `product_table`
6. `store_address`
7. `store_name`
8. `total_amount`

The spelling `date_of_reciept` is retained to match the dataset annotations and trained checkpoints.

## Repository Structure

```text
ensemble/       Inference wrappers, WBF, benchmarks, and comparison outputs
faster-rcnn/    TorchVision training code and evaluation artifacts
yolo-v11n/      YOLO configuration, training notebook, and run artifacts
```

Model weights and datasets are not stored in this repository. The `.gitignore` excludes local checkpoints and data directories. Obtain the dataset and checkpoints through the project’s approved storage or dataset sources before running training or inference. Do not commit private datasets, credentials, or model weights.

## Requirements

The tools require Python and the relevant model libraries. The exact runtime used for the detector comparison was Python 3.12.8, PyTorch 2.6.0 with CUDA 12.4, TorchVision 0.21.0 with CUDA 12.4, Ultralytics 8.4.231, OpenCV 5.1.0, and `ensemble/requirements-table-transformer.txt` for the optional Table Transformer baseline.

GPU execution requires a compatible NVIDIA driver and CUDA-enabled PyTorch installation. CPU inference is available for supported evaluation paths, though slower.

## Data Layout

The training and evaluation scripts expect the shared dataset at `../data/data/` relative to this repository:

```text
data/data/
├── data.yaml
├── train/
│   ├── images/
│   └── _annotations.coco.json
├── valid/
│   ├── images/
│   └── _annotations.coco.json
└── test/
    ├── images/
    └── _annotations.coco.json
```

The archived and generated cohorts are partitioned separately and then combined in each detector split. Archived originals remain in their assigned split through augmentation. Generated pharmacy identities are disjoint across train, validation, and test. End-to-end KIE and LIR ground truth is available for generated medical bills only; archived images support detector evaluation only.

## Training and Evaluation

From this repository root, after placing the shared dataset at the expected path:

```bash
python faster-rcnn/train_generated.py --epochs 25 --batch-size 2
python faster-rcnn/train_generated.py --eval-only --split test
python ensemble/benchmark.py --split valid --device cuda
python ensemble/benchmark.py --split test --device cuda
```

YOLO11n training and evaluation settings are recorded in `yolo-v11n/yolov11n.ipynb`. The ensemble benchmark compares the individual models and WBF using the shared evaluator. Validation is used to select fusion settings; held-out test results should be used for final reporting, not tuning.

For image inference, `ensemble/inference.py` accepts an image or directory. Run `python ensemble/inference.py --help` for the available arguments. Outputs are written under `ensemble/outputs/current/` by default.
