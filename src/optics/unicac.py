import csv
import pickle
import re
import zipfile

import numpy as np


#UniCAC_Dataset_Location
#Hugging Face dataset Residual/UniCAC, pinned to one revision
dataset_revision = "98f6adf272440994d00a8f6e8b466ee691696ca5"
dataset_url = f"https://huggingface.co/datasets/Residual/UniCAC/resolve/{dataset_revision}/"
tree_url = f"https://huggingface.co/api/datasets/Residual/UniCAC/tree/{dataset_revision}/"

#Official_Splits (lens folder, label folders)
split_folders = {
    "train": ["CACBench_Zmx_release/train", ["CACBench_Lib_release/Train_Lib"]],
    "val": ["CACBench_Zmx_release/val", ["CACBench_Lib_release/Val_Lib"]],
    "test": [
        "CACBench_Zmx_release/test_all",
        [f"CACBench_Lib_release/Test_Lib/Level_{level}" for level in range(1, 6)]
    ]
}

#Plastics are not in the glass catalog, so their nd and Vd are left out of the mean
default_plastic_index = 1.53
default_plastic_abbe = 56.0

feature_names = [
    "piece",
    "fov",
    "fnum",
    "ttl",
    "aspheric",
    "stop_position",
    "glass_ratio",
    "max_semi_diameter",
    "first_semi_diameter",
    "last_semi_diameter",
    "mean_nd",
    "mean_vd",
    "plastic_ratio",
    "curvature_abs_sum",
    "curvature_sum",
    "track_length"
]

label_names = [
    "rms_spot",
    "distortion",
    "relative_illumination"
]


#Lens_Name_Parsing
#piece5_fov30_fnum4.0_aper4_imgr14_ttl48.5_bfl4.8_aspFalse_rms0.039_idx7
def parse_lens_name(name):
    values = dict(re.findall(r"(piece|fov|fnum|aper|imgr|ttl|bfl|asp|rms|idx)([A-Za-z0-9.]+?)(?=_|$)", name))

    lens = {
        "piece": int(values["piece"]),
        "fov": float(values["fov"]),
        "fnum": float(values["fnum"]),
        "ttl": float(values["ttl"]),
        "aspheric": values["asp"] == "True"
    }

    if "rms" in values:
        lens["rms_spot"] = float(values["rms"])

    return lens


#Zemax_Prescription_Parsing
#Surfaces between the object and the image surface
def parse_zmx(text):
    blocks = re.split(r"^SURF \d+", text, flags=re.MULTILINE)[2:-1]
    surfaces = []

    for block in blocks:
        def number(key, default=0.0):
            match = re.search(rf"^\s+{key} (\S+)", block, re.MULTILINE)
            return float(match.group(1)) if match else default

        glass = re.search(r"^\s+GLAS (\S+)", block, re.MULTILINE)
        aspheric = [
            float(value)
            for _, value in sorted(
                re.findall(r"^\s+PARM (\d+) (\S+)", block, re.MULTILINE),
                key=lambda item: int(item[0])
            )
        ]

        surfaces.append({
            "curvature": number("CURV"),
            "thickness": number("DISZ"),
            "semi_diameter": number("DIAM"),
            "conic": number("CONI"),
            "aspheric": aspheric,
            "glass": glass.group(1) if glass else "",
            "stop": re.search(r"^\s+STOP", block, re.MULTILINE) is not None
        })

    return surfaces


#Prescription_Features
def lens_features(lens, surfaces, glass_catalog):
    z = 0.0
    stop_z = 0.0
    glass_length = 0.0
    nd_values = []
    vd_values = []
    plastic_count = 0

    for surface in surfaces:
        if surface["stop"]:
            stop_z = z

        if surface["glass"]:
            glass_length += surface["thickness"]
            glass = glass_catalog.get(surface["glass"].upper())

            if glass is None:
                plastic_count += 1
            else:
                nd_values.append(glass[0])
                vd_values.append(glass[1])

        z += surface["thickness"]

    curvatures = np.asarray([surface["curvature"] for surface in surfaces])
    semi_diameters = [surface["semi_diameter"] for surface in surfaces]

    return [
        lens["piece"],
        lens["fov"],
        lens["fnum"],
        lens["ttl"],
        float(lens["aspheric"]),
        stop_z / z,
        glass_length / z,
        max(semi_diameters),
        semi_diameters[0],
        semi_diameters[-1],
        np.mean(nd_values) if nd_values else default_plastic_index,
        np.mean(vd_values) if vd_values else default_plastic_abbe,
        plastic_count / lens["piece"],
        float(np.sum(np.abs(curvatures))),
        float(np.sum(curvatures)),
        z
    ]


#Glass_Catalog_Dictionary
def load_glass_dictionary(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        return {
            row["glass"].upper(): (float(row["nd"]), float(row["vd"]))
            for row in csv.DictReader(csv_file)
        }


#Label_File_Reading_Without_Torch_Or_Scipy
#Label files are torch zip archives; only the stored arrays are read
class StoredObject:
    def __setstate__(self, state):
        self.state = state


class AnyAttribute(type):
    def __getattr__(cls, name):
        return name


class StoredClass(StoredObject, metaclass=AnyAttribute):
    pass


class LabelUnpickler(pickle.Unpickler):
    def __init__(self, file, storages):
        super().__init__(file)
        self.storages = storages

    def find_class(self, module, name):
        if module.startswith("scipy"):
            return StoredClass

        if module.startswith("torch"):
            if name == "_rebuild_tensor_v2":
                return lambda storage, offset, size, *rest: storage[offset:offset + size[0]]
            return name

        #The interpolator stores getattr(interp1d, "_call_spline"); keep only the name
        if module in ("__builtin__", "builtins") and name == "getattr":
            return lambda obj, attribute: attribute

        if module.startswith(("numpy", "_codecs", "collections")):
            return super().find_class(module, name)

        raise pickle.UnpicklingError(f"Blocked class {module}.{name}")

    def persistent_load(self, persistent_id):
        return self.storages[persistent_id[2]]


def read_label_file(path):
    with zipfile.ZipFile(path) as archive:
        pickle_name = next(name for name in archive.namelist() if name.endswith("data.pkl"))
        storages = {
            name.split("/")[-1]: np.frombuffer(archive.read(name), dtype="<f4")
            for name in archive.namelist()
            if "/data/" in name
        }

        with archive.open(pickle_name) as pickle_file:
            value = LabelUnpickler(pickle_file, storages).load()

    #The archive folder name carries the RMS spot value of the lens
    return pickle_name.split("/")[0], value


#Distortion_Label
#Real image height curve y(x); distortion compared with the paraxial slope (y(0) offset removed)
def distortion_curve(path):
    name, value = read_label_file(path)
    state = {}

    for part in value.state:
        if isinstance(part, dict):
            state.update(part)

    x = np.asarray(state["x"], dtype=float)
    y = np.asarray(state["y"], dtype=float)
    slope = (y[1] - y[0]) / (x[1] - x[0])

    curve = np.zeros_like(y)
    curve[1:] = (y[1:] - y[0]) / (slope * x[1:]) - 1.0

    return name, curve


#Relative_Illumination_Label
def illumination_curve(path):
    return np.asarray(read_label_file(path)[1], dtype=float)
