"""Perturbation robustness of IBSI features in the worked case (Methods 3.3 and 3.4).

Two declared perturbation chains, each run on the common isotropic arm because MIRP's mask erosion requires
uniform voxel spacing (it warns on the anisotropic native PET grid):
  mask   (segmentation sensitivity, 3.3): volume adaptation by fractions ADAPT x supervoxel contour
         randomisation, REPS repetitions; the image is unchanged, only the ROI moves
  image  (acquisition-like robustness, 3.4): rotation by ANGLES x translation by fractions SHIFT of a voxel
         along each axis; image and contour move together and are re-interpolated
Noise addition was tried and dropped: MIRP's automatic estimate on these SUV images was 0.00046 SUV (STS_002),
orders of magnitude below visible PET noise, so the noised copies were identical to five significant figures.
An estimated noise level must be checked against the image before a noise perturbation is trusted.
Every perturbation value is a declared screening choice recorded in the output JSON, not a recommended default.
These are robustness experiments, not repeatability: no second acquisition exists in this collection.
Usage: python extract_perturbed.py <cohort_table.csv> <sts_root> <out_dir> <mask|image> <bin_width> [patients...]
"""
import contextlib
import io
import json
import sys
from pathlib import Path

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

ADAPT, REPS = [-0.2, 0.0, 0.2], 3           # mask chain: 9 perturbed ROIs per patient
ANGLES, SHIFT = [-15.0, 0.0, 15.0], [0.0, 0.5]   # image chain: 3 x 2**3 = 24 perturbed images per patient

table, root, out, chain, width = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], float(sys.argv[5])
only = sys.argv[6:]
out.mkdir(parents=True, exist_ok=True)
c = pd.read_csv(table)
c = c[c['eligible']]
if only:
    c = c[c['patient'].isin(only)]
spacing = 5.46875                             # coarsest acquired spacing, as in extract_cohort.py 'common'

if chain == 'mask':
    pert = ImagePerturbationSettingsClass(perturbation_roi_adapt_type='fraction', perturbation_roi_adapt_size=ADAPT,
                                          perturbation_randomise_roi_repetitions=REPS)
    declared = dict(volume_adaptation_fractions=ADAPT, contour_randomisation_repetitions=REPS)
elif chain == 'image':
    pert = ImagePerturbationSettingsClass(perturbation_rotation_angles=ANGLES, perturbation_translation_fraction=SHIFT)
    declared = dict(rotation_angles_deg=ANGLES, translation_fractions_per_axis=SHIFT)
else:
    sys.exit('chain must be mask or image')

m3 = ['3d_volume_merge']
f = FeatureExtractionSettingsClass(
    by_slice=False, no_approximation=True, base_feature_families='all',
    base_discretisation_method='fixed_bin_size', base_discretisation_bin_width=width, ivh_discretisation_method='none',
    glcm_distance=1.0, glcm_spatial_method=m3, glrlm_spatial_method=m3, glszm_spatial_method=['3d'],
    gldzm_spatial_method=['3d'], ngtdm_spatial_method=['3d'], ngldm_distance=1.0,
    ngldm_spatial_method=['3d'], ngldm_difference_level=0.0)
settings = SettingsClass(
    general_settings=GeneralSettingsClass(by_slice=False), post_process_settings=ImagePostProcessingClass(),
    img_interpolate_settings=ImageInterpolationSettingsClass(by_slice=False, spline_order=1, new_spacing=spacing,
                                                             anti_aliasing=False),
    roi_interpolate_settings=MaskInterpolationSettingsClass(roi_spline_order=1, roi_interpolation_mask_inclusion_threshold=0.5),
    roi_resegment_settings=ResegmentationSettingsClass(resegmentation_intensity_range=[0.0, float('nan')]),
    perturbation_settings=pert,
    img_transform_settings=ImageTransformationSettingsClass(by_slice=False, response_map_feature_settings=None),
    feature_extr_settings=f)

rows = []
for pid in c['patient']:
    p = root / pid
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        d = pd.concat(extract_features(write_features=False, export_features=True, image=str(next(p.glob("PT_*"))),
                             mask=str(next(p.glob('RTSTRUCT_*'))), roi_name='GTV_Mass', image_modality='pet',
                             settings=settings), ignore_index=True)
    d.insert(0, 'patient', pid)
    rows.append(d)
    print(chain, pid, d.shape, flush=True)
feats = pd.concat(rows, ignore_index=True)
stem = f'perturbed_{chain}_fbs{width:g}' + ('_subset' if only else '')
feats.to_csv(out / f'{stem}.csv', index=False)
(out / f'{stem}.json').write_text(json.dumps(dict(chain=chain, bin_width_suv=width, lower_bound_suv=0.0,
    common_spacing_mm=spacing, roi='GTV_Mass', n_patients=len(rows), rows=len(feats), **declared), indent=1))
print('done')
