import os

for d in ["models", "results", "app"]:
    p = os.path.join(r"c:\Users\srikr\OneDrive\Desktop\project", d)
    os.makedirs(p, exist_ok=True)
print("Directories ensured: models, results, app")
