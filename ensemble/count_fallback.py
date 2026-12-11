import json
import glob

files = glob.glob('outputs/img_predictions/*_predictions.json')
empty = 0
no_table = 0
for f in files:
    data = json.load(open(f))
    if len(data['detections']) == 0:
        empty += 1
    else:
        has_table = any(d['class_name'] == 'product_table' for d in data['detections'])
        if not has_table:
            no_table += 1

print(f'Total: {len(files)}, Full Heuristic Fallback (0 detections): {empty}, Table Heuristic Fallback: {no_table}')
