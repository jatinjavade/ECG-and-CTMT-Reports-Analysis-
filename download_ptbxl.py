import os
import pandas as pd
import wfdb

os.makedirs("data/ptbxl", exist_ok=True)

# 1. Download metadata CSVs directly via wfdb's built-in PhysioNet client
print("Downloading PTB-XL metadata CSVs...")
wfdb.dl_files("ptb-xl", "data/ptbxl", ["ptbxl_database.csv", "scp_statements.csv"])

# 2. Download the first 5,000 lightweight 100Hz ECG records
df = pd.read_csv("data/ptbxl/ptbxl_database.csv")
records = df["filename_lr"].head(5000).tolist()

files_to_get = []
for rec in records:
    files_to_get.append(f"{rec}.hea")
    files_to_get.append(f"{rec}.dat")

print(f"Downloading {len(records)} 100Hz ECG records (~250 MB total)...")
wfdb.dl_files("ptb-xl", "data/ptbxl", files_to_get)
print("Done! PTB-XL is ready inside 'data/ptbxl/'. Next: run 'python src/ptbxl_generator.py'")
