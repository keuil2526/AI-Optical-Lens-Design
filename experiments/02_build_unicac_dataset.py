import csv
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.deep_learning.regression_mlp import printer
from src.optics.unicac import (
    dataset_url,
    distortion_curve,
    feature_names,
    illumination_curve,
    label_names,
    lens_features,
    load_glass_dictionary,
    parse_lens_name,
    parse_zmx,
    split_folders,
    tree_url
)


#Project_Path_Setting
project_directory = Path(__file__).resolve().parents[1]
raw_directory = project_directory / "datasets" / "raw" / "unicac"
catalog_path = project_directory / "datasets" / "raw" / "glass_catalog.csv"
dataset_path = project_directory / "datasets" / "processed" / "unicac_lens_dataset.csv"
library_path = project_directory / "web" / "lens_library.js"

#Points kept from each 64-point label curve for the web page
curve_points = 16


#File_Listing (Hugging Face tree API, 1000 files per page)
def list_folder(folder):
    names = []
    url = tree_url + folder

    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            names += [item["path"] for item in json.load(response) if item["type"] == "file"]
            link = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
            url = link.group(1) if link else None

    return names


#Download_One_File
def download(path):
    target = raw_directory / path

    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(dataset_url + path, target)


#Download_Lens_And_Label_Files
if not catalog_path.exists():
    raise FileNotFoundError(
        f"Glass catalog was not found: {catalog_path}\n"
        "Build it first with 'python -m experiments.01_build_glass_catalog'."
    )

glass_catalog = load_glass_dictionary(catalog_path)
download_list = []

for split, (lens_folder, label_folders) in split_folders.items():
    lens_folders = [lens_folder] if split != "test" else [f"{lens_folder}/Level{level}" for level in range(1, 6)]

    for folder in lens_folders:
        download_list += [path for path in list_folder(folder) if path.endswith(".zmx")]

    for folder in label_folders:
        download_list += list_folder(folder + "/distortion") + list_folder(folder + "/ill")

print(f"Files to read = {len(download_list)}")

with ThreadPoolExecutor(max_workers=16) as executor:
    list(executor.map(download, download_list))

print(f"Raw folder = {raw_directory}")


#Build_Rows (prescription features + external labels)
rows = []
library = []
skipped = 0
keep = np.linspace(0, 63, curve_points).round().astype(int)

for split, (lens_folder, label_folders) in split_folders.items():
    for zmx_path in sorted((raw_directory / lens_folder).rglob("*.zmx")):
        label_folder = next(
            (raw_directory / folder for folder in label_folders
             if (raw_directory / folder / "distortion" / (zmx_path.stem + ".pth")).exists()),
            None
        )

        if label_folder is None or not (label_folder / "ill" / (zmx_path.stem + ".pth")).exists():
            skipped += 1
            continue

        label_name, distortion = distortion_curve(label_folder / "distortion" / (zmx_path.stem + ".pth"))
        illumination = illumination_curve(label_folder / "ill" / (zmx_path.stem + ".pth"))

        lens = parse_lens_name(label_name)
        surfaces = parse_zmx(zmx_path.read_text(encoding="utf-16"))
        features = lens_features(lens, surfaces, glass_catalog)
        labels = [lens["rms_spot"], distortion[-1], illumination[-1]]

        rows.append([split, zmx_path.stem] + features + labels)

        library.append({
            "split": split,
            "name": zmx_path.stem,
            "features": [round(value, 6) for value in features],
            "labels": [round(value, 6) for value in labels],
            "distortion": [round(float(value), 5) for value in distortion[keep]],
            "illumination": [round(float(value), 5) for value in illumination[keep]],
            "surfaces": [
                {
                    "c": surface["curvature"],
                    "t": round(surface["thickness"], 5),
                    "r": round(surface["semi_diameter"], 5),
                    "k": surface["conic"],
                    "a": surface["aspheric"],
                    "glass": surface["glass"],
                    "stop": surface["stop"]
                }
                for surface in surfaces
            ]
        })


#Save_Dataset_CSV
dataset_path.parent.mkdir(parents=True, exist_ok=True)

with open(dataset_path, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["split", "lens"] + feature_names + label_names)
    writer.writerows(rows)


#Export_Web_Lens_Library
with open(library_path, "w", encoding="utf-8") as js_file:
    js_file.write("//Real lens designs from the UniCAC dataset (Residual/UniCAC on Hugging Face)\n")
    js_file.write("const LENS_LIBRARY = ")
    json.dump({"feature_names": feature_names, "label_names": label_names, "lenses": library}, js_file)
    js_file.write(";\n")


#Dataset_Summary
printer("UniCAC Lens Dataset")

for split in split_folders:
    print(f"{split:6s} {sum(1 for row in rows if row[0] == split):5d} lenses")

print(f"Skipped (no label file) = {skipped}")

labels = np.asarray([row[-3:] for row in rows], dtype=float)

for index, name in enumerate(label_names):
    print(f"{name:22s} min {labels[:, index].min():8.4f}  max {labels[:, index].max():8.4f}  mean {labels[:, index].mean():8.4f}")

printer("Export Completed")
print(f"Dataset file = {dataset_path}")
print(f"Web library file = {library_path}")
