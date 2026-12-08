"""Download the 60 raw .mat recordings of the UORED-VAFCLS dataset (about 300 MB).

Run from the root of the course repository:
    python Codes/download_uored.py
Files are saved in Codes/data/UORED-VAFCLS.
"""
import os
import requests

API = "https://data.mendeley.com/public-api/datasets/y2px5tg92h"
MAT_FOLDERS = [                                  # 3_MatLab_Raw_Data_Files (.mat), version 5
    "efa2641a-b57b-435a-95aa-d1864683c261",      # 1_Healthy
    "408aeca8-7683-4e17-964b-265c69c50484",      # 2_Inner_Race_Faults
    "b6553543-188f-4e46-9b98-186be4e670e0",      # 3_Outer_Race_Faults
    "3345eb37-7aad-496c-8b4d-90928d406714",      # 4_Ball_Faults
    "8dbda6ab-1551-45a5-8ec3-30459cd7af98",      # 5_Cage_Faults
]
DATA_DIR = os.path.join("Codes", "data", "UORED-VAFCLS")
os.makedirs(DATA_DIR, exist_ok=True)

for folder in MAT_FOLDERS:
    for f in requests.get(f"{API}/files", params={"folder_id": folder, "version": 5}).json():
        path = os.path.join(DATA_DIR, f["filename"])
        if os.path.exists(path) and os.path.getsize(path) == f["size"]:
            continue
        print("downloading", f["filename"])
        with open(path, "wb") as out:
            out.write(requests.get(f["content_details"]["download_url"]).content)
print(len(os.listdir(DATA_DIR)), "files in", DATA_DIR)
