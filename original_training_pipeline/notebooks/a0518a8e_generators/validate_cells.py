import json

with open(r"c:\Users\srikr\OneDrive\Desktop\project\X-VitalGNN.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

print(f"Total cells in notebook: {len(nb['cells'])}")
for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        code = "".join(cell["source"])
        code_executable = "\n".join([
            line for line in code.split("\n") 
            if not line.strip().startswith("%") 
            and "files.upload" not in line 
            and "display(" not in line
            and "plt.show()" not in line
        ])
        try:
            compiled = compile(code_executable, f"cell_{idx}", "exec")
            print(f"Cell {idx} (Code): Syntax OK")
        except Exception as e:
            print(f"Cell {idx} (Code) ERROR: {e}")
