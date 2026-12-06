from pathlib import Path

import numpy as np
import pytest

from src.optics.unicac import (
    distortion_curve,
    feature_names,
    illumination_curve,
    lens_features,
    parse_lens_name,
    parse_zmx
)


#Two-element lens in the Zemax text layout used by UniCAC
SAMPLE_ZMX = """FNUM 4 0
SURF 0
  CURV 0.0 0 0 0 0 ""
  DISZ INFINITY
  DIAM 0 0 0 0 1 ""
SURF 1
  STOP
  CURV 1.0E-10 0 0 0 0 ""
  DISZ 2.0
  DIAM 3.0 1 0 0 1 ""
SURF 2
  TYPE EVENASPH
  CURV 0.05 1 0 0 0 ""
  PARM 1 0
  PARM 2 -1.5e-07
  DISZ 4.0
  GLAS H-ZF4A 0 0 1.5 40 0 0 0 0 0 0 
  CONI -2.5
  DIAM 5.0 1 0 0 1 ""
SURF 3
  CURV -0.02 1 0 0 0 ""
  DISZ 1.0
  DIAM 5.5 1 0 0 1 ""
SURF 4
  CURV 0.01 1 0 0 0 ""
  DISZ 3.0
  GLAS PMMA 0 0 1.5 40 0 0 0 0 0 0 
  DIAM 6.0 1 0 0 1 ""
SURF 5
  CURV 0.0 1 0 0 0 ""
  DISZ 10.0
  DIAM 6.0 1 0 0 1 ""
SURF 6
  CURV 0.0 0 0 0 0 ""
  DISZ 0
  DIAM 7.0 0 0 0 1 ""
"""

project_directory = Path(__file__).resolve().parents[1]
label_directory = project_directory / "datasets" / "raw" / "unicac" / "CACBench_Lib_release" / "Val_Lib"


#Lens_Name_Is_Parsed
def test_parse_lens_name():
    lens = parse_lens_name("piece5_fov30_fnum4.0_aper4_imgr14_ttl48.5_bfl4.8_aspFalse_rms0.039_idx7")

    assert lens == {"piece": 5, "fov": 30.0, "fnum": 4.0, "ttl": 48.5, "aspheric": False, "rms_spot": 0.039}


#Zemax_Surfaces_Are_Parsed_Without_Object_And_Image
def test_parse_zmx_reads_surfaces():
    surfaces = parse_zmx(SAMPLE_ZMX)

    assert len(surfaces) == 5
    assert surfaces[0]["stop"]
    assert surfaces[1]["glass"] == "H-ZF4A"
    assert surfaces[1]["conic"] == -2.5
    assert surfaces[1]["aspheric"] == [0.0, -1.5e-07]
    assert surfaces[4]["thickness"] == 10.0


#Features_Use_Catalog_Glass_And_Count_Plastics
def test_lens_features():
    lens = {"piece": 2, "fov": 20.0, "fnum": 4.0, "ttl": 20.0, "aspheric": True}
    features = dict(zip(feature_names, lens_features(lens, parse_zmx(SAMPLE_ZMX), {"H-ZF4A": (1.7, 30.0)})))

    assert features["track_length"] == pytest.approx(20.0)
    assert features["stop_position"] == 0.0
    assert features["glass_ratio"] == pytest.approx(7.0 / 20.0)
    assert features["mean_nd"] == 1.7
    assert features["plastic_ratio"] == 0.5
    assert features["max_semi_diameter"] == 6.0


#Real_Label_Files_Decode (runs after experiments.02_build_unicac_dataset)
@pytest.mark.skipif(not label_directory.exists(), reason="UniCAC label files are not downloaded")
def test_real_label_files_decode():
    path = sorted((label_directory / "distortion").glob("*.pth"))[0]
    name, distortion = distortion_curve(path)
    illumination = illumination_curve(label_directory / "ill" / path.name)

    assert "rms_spot" in parse_lens_name(name)
    assert distortion.shape == (64,) and distortion[0] == 0.0
    assert illumination.shape == (64,) and illumination[0] == pytest.approx(1.0, abs=1e-3)
    assert np.all((illumination >= 0) & (illumination <= 1.0 + 1e-6))
