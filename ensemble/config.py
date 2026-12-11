"""Shared configuration for the trained medical bill detectors."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FASTER_RCNN_WEIGHTS = ROOT / "models" / "faster-rcnn" / "output" / "weights" / "best_model.pth"
YOLO_WEIGHTS = ROOT / "models" / "yolo-v11n" / "runs" / "medical_bill_detection" / "weights" / "best.pt"
DATA_ROOT = ROOT / "data" / "data"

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
NUM_CLASSES = len(CLASS_NAMES)

# Start with equal model weights. Tune on validation data before changing them.
MODEL_WEIGHTS = {"faster_rcnn": 0.5, "yolo": 0.5}
CLASS_MODEL_WEIGHTS = {}
IOU_THRESHOLD = 0.55
SKIP_BOX_THRESHOLD = 0.001
CONFIDENCE_THRESHOLD = 0.5
IMAGE_SIZE = 640
DEVICE = "cuda"
ENSEMBLE_MODE = "wbf"
DEBUG = False
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "current"
