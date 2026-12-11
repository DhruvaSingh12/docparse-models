import json
import os
import glob
import numpy as np
from collections import defaultdict

def load_coco_annotations(annotation_file):
    with open(annotation_file, 'r') as f:
        coco_data = json.load(f)
    
    image_annotations = defaultdict(list)
    for ann in coco_data['annotations']:
        image_annotations[ann['image_id']].append(ann)
    
    filename_to_id = {}
    for img in coco_data['images']:
        filename_to_id[img['file_name']] = img['id']
    
    category_names = {cat['id']: cat['name'] for cat in coco_data['categories']}
    return image_annotations, filename_to_id, category_names

def calculate_iou(box1, box2):
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min: return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def coco_to_xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]

def calculate_map(pred_dir, annotation_file, iou_threshold=0.5):
    image_annotations, filename_to_id, category_names = load_coco_annotations(annotation_file)
    
    # Extract all GT boxes per image per class
    gt_boxes_by_image_class = defaultdict(lambda: defaultdict(list))
    total_gt_per_class = defaultdict(int)
    
    # Store predictions: list of tuples (confidence, image_filename, pred_bbox) per class
    predictions_per_class = defaultdict(list)
    
    pred_files = glob.glob(os.path.join(pred_dir, "*_predictions.json"))
    
    for pred_file in pred_files:
        with open(pred_file, 'r') as f:
            pred_data = json.load(f)
            
        image_filename = os.path.basename(pred_data['image_path'])
        if image_filename not in filename_to_id: continue
        
        image_id = filename_to_id[image_filename]
        gt_annotations = image_annotations[image_id]
        
        # Populate GT boxes for this image
        for ann in gt_annotations:
            cat_name = category_names[ann['category_id']]
            gt_boxes_by_image_class[image_filename][cat_name].append({
                'bbox': coco_to_xyxy(ann['bbox']),
                'matched': False
            })
            total_gt_per_class[cat_name] += 1
            
        # Collect predictions
        for pred in pred_data['detections']:
            predictions_per_class[pred['class_name']].append({
                'image': image_filename,
                'bbox': pred['bbox'],
                'confidence': pred['confidence']
            })
            
    # Calculate AP per class
    aps = []
    print("mAP@0.5 Results:")
    for class_name in category_names.values():
        preds = predictions_per_class[class_name]
        preds.sort(key=lambda x: x['confidence'], reverse=True)
        
        tps = np.zeros(len(preds))
        fps = np.zeros(len(preds))
        
        for i, pred in enumerate(preds):
            image_filename = pred['image']
            pred_bbox = pred['bbox']
            
            gt_boxes = gt_boxes_by_image_class[image_filename][class_name]
            
            best_iou = 0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(gt_boxes):
                if not gt['matched']:
                    iou = calculate_iou(pred_bbox, gt['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                        
            if best_iou >= iou_threshold and best_gt_idx >= 0:
                tps[i] = 1
                gt_boxes[best_gt_idx]['matched'] = True
            else:
                fps[i] = 1
                
        # Compute precision and recall
        tps_cum = np.cumsum(tps)
        fps_cum = np.cumsum(fps)
        
        total_gt = total_gt_per_class[class_name]
        if total_gt == 0:
            continue
            
        recalls = tps_cum / total_gt
        precisions = tps_cum / (tps_cum + fps_cum)
        
        # Calculate AP (all points interpolation)
        recalls = np.concatenate(([0.0], recalls, [1.0]))
        precisions = np.concatenate(([0.0], precisions, [0.0]))
        
        for i in range(len(precisions) - 1, 0, -1):
            precisions[i - 1] = max(precisions[i - 1], precisions[i])
            
        indices = np.where(recalls[1:] != recalls[:-1])[0] + 1
        ap = np.sum((recalls[indices] - recalls[indices - 1]) * precisions[indices])
        
        aps.append(ap)
        print(f"  {class_name}: {ap:.4f}")
        
    print(f"Overall mAP@0.5: {np.mean(aps):.4f}")

if __name__ == "__main__":
    pred_dir = "F:/Projects/docparse/models/ensemble/outputs/img_predictions"
    annotation_file = "F:/Projects/docparse/models/faster-rcnn/test/_annotations.coco.json"
    calculate_map(pred_dir, annotation_file)
