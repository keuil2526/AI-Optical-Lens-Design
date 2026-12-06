import csv
import re
import urllib.request
import zipfile
from pathlib import Path

from src.deep_learning.regression_mlp import printer


#Project_Path_Setting
project_directory = Path(__file__).resolve().parents[1]
raw_directory = project_directory / "datasets" / "raw"

#refractiveindex.info database (CC0 1.0, public domain)
database_url = (
    "https://github.com/polyanskiy/refractiveindex.info-database/"
    "releases/download/v2026-05-24/rii-database-2026-05-24.zip"
)
zip_path = raw_directory / "rii-database-2026-05-24.zip"
catalog_path = raw_directory / "glass_catalog.csv"

manufacturers = ["schott", "ohara", "cdgm", "hoya", "hikari", "sumita"]


#Download_Database
raw_directory.mkdir(parents=True, exist_ok=True)

if not zip_path.exists():
    print(f"Downloading {database_url}")
    urllib.request.urlretrieve(database_url, zip_path)

print(f"Database file = {zip_path}")


#Read_nd_And_Vd_From_Glass_Files
glass_rows = []

with zipfile.ZipFile(zip_path) as archive:
    for name in sorted(archive.namelist()):
        match = re.fullmatch(r"database/data/specs/([a-z]+)/optical/(.+)\.yml", name)

        if match is None or match.group(1) not in manufacturers:
            continue

        text = archive.read(name).decode("utf-8")
        nd = re.search(r"^\s+nd:\s*([0-9.]+)", text, re.MULTILINE)
        vd = re.search(r"^\s+Vd:\s*([0-9.]+)", text, re.MULTILINE)

        if nd is None or vd is None:
            continue

        #Remove_Data_Errors (SCHOTT N-LAF32 is listed with Vd = 4.553)
        if float(vd.group(1)) < 15.0:
            continue

        glass_rows.append({
            "manufacturer": match.group(1).upper(),
            "glass": match.group(2),
            "nd": float(nd.group(1)),
            "vd": float(vd.group(1))
        })


#Save_Catalog_CSV
with open(catalog_path, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=["manufacturer", "glass", "nd", "vd"])
    writer.writeheader()
    writer.writerows(glass_rows)


#Catalog_Summary
printer("Glass Catalog")

for manufacturer in manufacturers:
    count = sum(1 for row in glass_rows if row["manufacturer"] == manufacturer.upper())
    print(f"{manufacturer.upper():8s} {count:4d} glasses")

print()
print(f"Total glasses = {len(glass_rows)}")
print(f"nd range = {min(r['nd'] for r in glass_rows):.4f} ~ {max(r['nd'] for r in glass_rows):.4f}")
print(f"Vd range = {min(r['vd'] for r in glass_rows):.2f} ~ {max(r['vd'] for r in glass_rows):.2f}")

printer("Export Completed")

print(f"Catalog file = {catalog_path}")
