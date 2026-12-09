import json

target_path = r"c:\Users\srikr\OneDrive\Desktop\project\X-VitalGNN.ipynb"
with open(target_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'markdown':
        print(f"Cell {i} [MD]: {c['source'][0].strip() if c['source'] else ''}")
    else:
        print(f"Cell {i} [Code]: {c['source'][0].strip() if c['source'] else ''}")
