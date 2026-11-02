"""Verify the extraction software against the IBSI 1 digital phantom reference values.

Settings follow the IBSI 1 manual, Section 5.1.1: no discretisation, symmetric matrices,
Chebyshev distance 1, NGLDM coarseness 0. Each feature is classed as match, mismatch or
not computed. Usage: python ibsi_verify_digital.py <phantom_dir> <reference_csv> <out_csv>
"""
import sys
from math import floor, log10

import pandas as pd
from mirp import extract_features
from mirp.settings.generic import SettingsClass
from mirp.settings.transformation_parameters import ImageTransformationSettingsClass
from mirp.settings.feature_parameters import FeatureExtractionSettingsClass
from mirp.settings.resegmentation_parameters import ResegmentationSettingsClass
from mirp.settings.perturbation_parameters import ImagePerturbationSettingsClass
from mirp.settings.image_processing_parameters import ImagePostProcessingClass
from mirp.settings.interpolation_parameters import ImageInterpolationSettingsClass, MaskInterpolationSettingsClass
from mirp.settings.general_parameters import GeneralSettingsClass

phantom, ref_csv, out_csv = sys.argv[1:4]
g = GeneralSettingsClass(by_slice=False)
f = FeatureExtractionSettingsClass(
    by_slice=False, ibsi_compliant=g.ibsi_compliant, no_approximation=True,
    base_feature_families="all", base_discretisation_method="none", ivh_discretisation_method="none",
    glcm_distance=[1.0],
    glcm_spatial_method=["2d_average", "2d_slice_merge", "2.5d_direction_merge", "2.5d_volume_merge", "3d_average", "3d_volume_merge"],
    glrlm_spatial_method=["2d_average", "2d_slice_merge", "2.5d_direction_merge", "2.5d_volume_merge", "3d_average", "3d_volume_merge"],
    glszm_spatial_method=["2d", "2.5d", "3d"], gldzm_spatial_method=["2d", "2.5d", "3d"],
    ngtdm_spatial_method=["2d", "2.5d", "3d"], ngldm_distance=[1.0],
    ngldm_spatial_method=["2d", "2.5d", "3d"], ngldm_difference_level=[0.0])
s = SettingsClass(
    general_settings=g, post_process_settings=ImagePostProcessingClass(),
    img_interpolate_settings=ImageInterpolationSettingsClass(by_slice=False, anti_aliasing=False),
    roi_interpolate_settings=MaskInterpolationSettingsClass(), roi_resegment_settings=ResegmentationSettingsClass(),
    perturbation_settings=ImagePerturbationSettingsClass(),
    img_transform_settings=ImageTransformationSettingsClass(by_slice=False, response_map_feature_settings=None),
    feature_extr_settings=f)
data = extract_features(write_features=False, export_features=True,
                        image=f"{phantom}/nifti/image/phantom.nii.gz", mask=f"{phantom}/nifti/mask/mask.nii.gz",
                        image_modality="ct", settings=s)[0]

data.T.to_csv(out_csv.replace(".csv", "_computed.csv"))
ref = pd.read_csv(ref_csv, sep=";")


def rounded(x):
    return x if x == 0 else round(x, 3 - int(floor(log10(abs(x)))) - 1)


rows = []
for _, r in ref.iterrows():
    tag = r["tag"]
    if tag not in data.columns:
        rows.append((tag, r["reference value"], r["tolerance"], None, "not computed"))
        continue
    v = float(data[tag].values[0])
    ok = abs(rounded(v) - float(r["reference value"])) <= float(r["tolerance"]) + 1e-12
    rows.append((tag, r["reference value"], r["tolerance"], v, "match" if ok else "mismatch"))
out = pd.DataFrame(rows, columns=["feature", "reference", "tolerance", "computed", "class"])
out.to_csv(out_csv, index=False)
print(out["class"].value_counts().to_string())
print(out[out["class"] != "match"].to_string(index=False))
