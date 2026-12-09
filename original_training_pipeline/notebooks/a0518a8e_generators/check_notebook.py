import json

with open(r"c:\Users\srikr\OneDrive\Desktop\project\X-VitalGNN.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        code = "".join(cell["source"])
        # Remove Colab magic lines for standalone python execution check
        code_executable = "\n".join([line for line in code.split("\n") if not line.strip().startswith("%") and "files.upload" not in line and "display(" not in line])
        try:
            compiled = compile(code_executable, f"cell_{idx}", "exec")
            print(f"Cell {idx} (Code) syntax check: OK")
        except Exception as e:
            print(f"Cell {idx} (Code) syntax error: {e}")
