import json

target_path = r"c:\Users\srikr\OneDrive\Desktop\project\X-VitalGNN.ipynb"
with open(target_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

print(f"Total cells in notebook: {len(nb['cells'])}")
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'markdown':
        first_lines = [l.strip() for l in cell['source'][:3] if l.strip()]
        print(f"Cell {idx} [Markdown]: {' | '.join(first_lines)}")
    elif cell['cell_type'] == 'code':
        # print first comment or function name
        first_lines = [l.strip() for l in cell['source'][:2] if l.strip()]
        print(f"Cell {idx} [Code]: {' | '.join(first_lines)}")
