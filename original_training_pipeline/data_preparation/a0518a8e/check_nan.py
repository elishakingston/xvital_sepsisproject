import pandas as pd

df = pd.read_csv(r"c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv")

nan_rows = df[df['Patient_ID'].isna()]
print("Rows with NaN Patient_ID:")
print(nan_rows)

print("\nLast 5 rows:")
print(df.tail())

print("\nFirst row of each column types / unique summary:")
print(f"Total rows: {len(df)}")
