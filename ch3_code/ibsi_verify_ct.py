"""Run the IBSI 1 CT radiomics phantom under the published configurations A to E (B added 6 November 2026,
settings from test_ibsi_1_chest_config_b in the MIRP test suite).

Settings reproduce IBSI 1 manual Table 5.1 as implemented in the MIRP test suite. The CT phantom is
CC BY-NC 3.0 and is used here only as a verification input; it is never reproduced as an image.
Usage: python ibsi_verify_ct.py <ct_phantom_dir> <out_dir> [configs] [exact] [families]
'families' defaults to all; the exact setting changes only Moran's I and Geary's C (morphological family).
"""
import sys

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

M2 = ["2d_average", "2d_slice_merge", "2.5d_direction_merge", "2.5d_volume_merge"]
M3 = ["3d_average", "3d_volume_merge"]
CONF = {
    'a': dict(by_slice=True, interp={}, reseg=dict(resegmentation_intensity_range=[-500.0, 400.0]),
              feat=dict(base_discretisation_method="fixed_bin_size", base_discretisation_bin_width=25.0,
                        ivh_discretisation_method="none"), m=M2, z=["2d", "2.5d"]),
    'b': dict(by_slice=True, interp=dict(spline_order=1, new_spacing=2.0),
              reseg=dict(resegmentation_intensity_range=[-500.0, 400.0]),
              feat=dict(base_discretisation_method="fixed_bin_number", base_discretisation_n_bins=32,
                        ivh_discretisation_method="none"), m=M2, z=["2d", "2.5d"]),
    'c': dict(by_slice=False, interp=dict(spline_order=1, new_spacing=2.0),
              reseg=dict(resegmentation_intensity_range=[-1000.0, 400.0]),
              feat=dict(base_discretisation_method="fixed_bin_size", base_discretisation_bin_width=25.0,
                        ivh_discretisation_method="fixed_bin_size", ivh_discretisation_bin_width=2.5), m=M3, z=["3d"]),
    'd': dict(by_slice=False, interp=dict(spline_order=1, new_spacing=2.0), reseg=dict(resegmentation_sigma=3.0),
              feat=dict(base_discretisation_method="fixed_bin_number", base_discretisation_n_bins=32), m=M3, z=["3d"]),
    'e': dict(by_slice=False, interp=dict(spline_order=3, new_spacing=2.0),
              reseg=dict(resegmentation_intensity_range=[-1000.0, 400.0], resegmentation_sigma=3.0),
              feat=dict(base_discretisation_method="fixed_bin_number", base_discretisation_n_bins=32,
                        ivh_discretisation_method="fixed_bin_number", ivh_discretisation_n_bins=1000), m=M3, z=["3d"]),
}

phantom, out_dir = sys.argv[1:3]
which = sys.argv[3] if len(sys.argv) > 3 else 'acde'
exact = len(sys.argv) > 4 and sys.argv[4] == 'exact'
families = sys.argv[5] if len(sys.argv) > 5 else 'all'
for c in which:
    k = CONF[c]
    g = GeneralSettingsClass(by_slice=k['by_slice'])
    f = FeatureExtractionSettingsClass(
        by_slice=k['by_slice'], no_approximation=exact, base_feature_families=families, glcm_distance=1.0,
        glcm_spatial_method=k['m'], glrlm_spatial_method=k['m'], glszm_spatial_method=k['z'],
        gldzm_spatial_method=k['z'], ngtdm_spatial_method=k['z'], ngldm_distance=1.0,
        ngldm_spatial_method=k['z'], ngldm_difference_level=0.0, **k['feat'])
    s = SettingsClass(
        general_settings=g, post_process_settings=ImagePostProcessingClass(),
        img_interpolate_settings=ImageInterpolationSettingsClass(by_slice=k['by_slice'], anti_aliasing=False, **k['interp']),
        roi_interpolate_settings=MaskInterpolationSettingsClass(),
        roi_resegment_settings=ResegmentationSettingsClass(**k['reseg']),
        perturbation_settings=ImagePerturbationSettingsClass(),
        img_transform_settings=ImageTransformationSettingsClass(by_slice=k['by_slice'], response_map_feature_settings=None),
        feature_extr_settings=f)
    data = extract_features(write_features=False, export_features=True,
                            image=f"{phantom}/nifti/image/phantom.nii.gz", mask=f"{phantom}/nifti/mask/mask.nii.gz",
                            image_modality="ct", settings=s)[0]
    data.T.to_csv(f"{out_dir}/ct_config_{c}{'_exact' if exact else ''}_computed.csv")
    print('config', c, 'features computed:', data.shape[1])
