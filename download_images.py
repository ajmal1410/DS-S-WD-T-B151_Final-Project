import os
import pandas as pd
import requests
from tqdm import tqdm
dataset_path = "data/dataset.csv"

df = pd.read_csv(dataset_path)

print(df.head())

print()

print("Total Images :", len(df))

image_folder = "data/images"

os.makedirs(image_folder, exist_ok=True)

failed_downloads = []

for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading Images"):

    image_id = str(row["image_id"])
    image_url = row["image_url"]

    image_path = os.path.join(image_folder, image_id + ".jpg")

    # Skip if image already exists
    if os.path.exists(image_path):
        continue

    try:
        response = requests.get(image_url, timeout=15)

        if response.status_code == 200:

            with open(image_path, "wb") as f:
                f.write(response.content)

        else:
            failed_downloads.append(image_id)

    except Exception:
        failed_downloads.append(image_id)


failed_file = "data/failed_downloads.txt"

with open(failed_file, "w") as f:

    for image_id in failed_downloads:
        f.write(f"{image_id}\n")

print("\nDownload Completed")

print("Downloaded Images :", len(df) - len(failed_downloads))

print("Failed Downloads :", len(failed_downloads))