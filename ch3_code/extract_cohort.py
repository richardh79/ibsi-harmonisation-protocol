"""Extract IBSI features for the worked-case cohort under a declared chain, one run per configuration.

Chain (declared, recorded in the output):
  data conversion   body-weight SUV, MIRP route, verified against the IBSI-SUV reference objects (suv_dro_check.py)
  segmentation      GTV_Mass from the PET-grid RTSTRUCT, rasterised by MIRP
  interpolation     arm 'native': none; arm 'common': trilinear image, linear mask with partial-volume
                    threshold 0.5, isotropic spacing set to the coarsest acquired spacing in the cohort, so that
                    no batch is upsampled beyond its own resolution
  re-segmentation   intensity range [0, open]: excludes nothing in SUV images, and fixes the first bin's lower
                    edge at 0 SUV, which is how IBSI defines the fixed-bin-size origin
  discretisation    fixed bin size in SUV, origin 0 (from the re-segmentation range); bin widths are inputs and the chapter reports results
                    for each, because no single width is a default
  features          all IBSI 1 families, 3D, merged matrices; Moran's I and Geary's C computed exactly
ROI: environment variable ROI (default GTV_Mass); patients whose RTSTRUCT lacks the ROI are skipped and listed.
Usage: python extract_cohort.py <cohort_table.csv> <sts_root> <out_dir> <arm native|common> <bin_width> [...]
"""
import contextlib
import io
import json
import os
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

table, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
arm, widths = sys.argv[4], [float(w) for w in sys.argv[5:]]
out.mkdir(parents=True, exist_ok=True)
ROI = os.environ.get('ROI', 'GTV_Mass')
c = pd.read_csv(table)
c = c[c['eligible']]
coarsest = max(max(float(v) for v in str(p).split(';')) for p in c['pixel_mm'])
coarsest = max(coarsest, max(float(v) for v in str(c['slice_mm'].iloc[0]).split(';')))


def settings(width):
    g = GeneralSettingsClass(by_slice=False)
    interp = (ImageInterpolationSettingsClass(by_slice=False, spline_order=1, new_spacing=coarsest, anti_aliasing=False)
              if arm == 'common' else ImageInterpolationSettingsClass(by_slice=False, anti_aliasing=False))
    m3 = ['3d_volume_merge']
    f = FeatureExtractionSettingsClass(
        by_slice=False, no_approximation=True, base_feature_families='all',
        base_discretisation_method='fixed_bin_size', base_discretisation_bin_width=width,
        ivh_discretisation_method='none',
        glcm_distance=1.0, glcm_spatial_method=m3, glrlm_spatial_method=m3, glszm_spatial_method=['3d'],
        gldzm_spatial_method=['3d'], ngtdm_spatial_method=['3d'], ngldm_distance=1.0,
        ngldm_spatial_method=['3d'], ngldm_difference_level=0.0)
    return SettingsClass(
        general_settings=g, post_process_settings=ImagePostProcessingClass(), img_interpolate_settings=interp,
        roi_interpolate_settings=MaskInterpolationSettingsClass(roi_spline_order=1, roi_interpolation_mask_inclusion_threshold=0.5),
        roi_resegment_settings=ResegmentationSettingsClass(resegmentation_intensity_range=[0.0, float('nan')]), perturbation_settings=ImagePerturbationSettingsClass(),
        img_transform_settings=ImageTransformationSettingsClass(by_slice=False, response_map_feature_settings=None),
        feature_extr_settings=f)


for w in widths:
    rows, skipped = [], []
    for pid in c['patient']:
        p = root / pid
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                d = extract_features(write_features=False, export_features=True, image=str(next(p.glob('PT_*'))),
                                     mask=str(next(p.glob('RTSTRUCT_*'))), roi_name=ROI, image_modality='pet',
                                     settings=settings(w))[0]
        except Exception as e:                      # ROI absent from this patient's RTSTRUCT
            skipped.append(pid)
            print(arm, w, pid, 'skipped:', type(e).__name__, str(e)[:80], flush=True)
            continue
        if d is None:                               # MIRP returns None when the ROI is absent
            skipped.append(pid)
            print(arm, w, pid, 'skipped: ROI absent', flush=True)
            continue
        d.insert(0, 'patient', pid)
        rows.append(d)
        print(arm, w, pid, d.shape[1], flush=True)
    feats = pd.concat(rows, ignore_index=True)
    stem = f'features_{arm}_fbs{w:g}' + ('' if ROI == 'GTV_Mass' else f'_{ROI}')
    feats.to_csv(out / f'{stem}.csv', index=False)
    (out / f'{stem}.json').write_text(json.dumps(dict(
        arm=arm, bin_width_suv=w, lower_bound_suv=0.0, common_spacing_mm=coarsest if arm == 'common' else None,
        roi=ROI, skipped=skipped, families='all IBSI 1, 3D merged', moran_geary='exact', n_patients=len(feats),
        n_columns=feats.shape[1]), indent=1))
print('done')
