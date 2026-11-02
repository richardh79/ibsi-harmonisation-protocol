"""Export one patient's PET image and MIRP's perturbed masks for Figure 3 (mask chain of extract_perturbed.py).

Same settings as the cohort run: common isotropic grid, volume adaptation fractions ADAPT, supervoxel contour
randomisation REPS. Saves image (SUV), the unperturbed mask and every perturbed mask to an .npz with spacing.
Usage: python fig3_case_masks.py <sts_root> <patient> <out_npz>
"""
import contextlib
import io
import re
import sys
from pathlib import Path

import numpy as np
from mirp import extract_images
from mirp.settings.generic import SettingsClass
from mirp.settings.transformation_parameters import ImageTransformationSettingsClass
from mirp.settings.feature_parameters import FeatureExtractionSettingsClass
from mirp.settings.resegmentation_parameters import ResegmentationSettingsClass
from mirp.settings.perturbation_parameters import ImagePerturbationSettingsClass
from mirp.settings.image_processing_parameters import ImagePostProcessingClass
from mirp.settings.interpolation_parameters import ImageInterpolationSettingsClass, MaskInterpolationSettingsClass
from mirp.settings.general_parameters import GeneralSettingsClass

# the perturbation constants are read from extract_perturbed.py so the two scripts cannot drift apart
_src = (Path(__file__).parent / 'extract_perturbed.py').read_text(encoding='utf-8')
ADAPT, REPS = eval(re.search(r'^ADAPT, REPS = (.+?)\s+#', _src, flags=re.M).group(1))

root, pid, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
spacing = 5.46875


def run(pert):
    s = SettingsClass(
        general_settings=GeneralSettingsClass(by_slice=False), post_process_settings=ImagePostProcessingClass(),
        img_interpolate_settings=ImageInterpolationSettingsClass(by_slice=False, spline_order=1, new_spacing=spacing,
                                                                 anti_aliasing=False),
        roi_interpolate_settings=MaskInterpolationSettingsClass(roi_spline_order=1,
                                                                roi_interpolation_mask_inclusion_threshold=0.5),
        roi_resegment_settings=ResegmentationSettingsClass(resegmentation_intensity_range=[0.0, float('nan')]),
        perturbation_settings=pert,
        img_transform_settings=ImageTransformationSettingsClass(by_slice=False, response_map_feature_settings=None),
        feature_extr_settings=FeatureExtractionSettingsClass(by_slice=False, base_feature_families='none'))
    p = root / pid
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return extract_images(export_images=True, image_export_format='numpy', image=str(next(p.glob('PT_*'))),
                              mask=str(next(p.glob('RTSTRUCT_*'))), roi_name='GTV_Mass', image_modality='pet',
                              settings=s)


base = run(ImagePerturbationSettingsClass())
pert = run(ImagePerturbationSettingsClass(perturbation_roi_adapt_type='fraction', perturbation_roi_adapt_size=ADAPT,
                                          perturbation_randomise_roi_repetitions=REPS))


def unpack(res):
    r = res[0]
    images, masks = r[0], r[1]
    return np.asarray(images[0], float), [np.asarray(m, bool) for m in masks]


img, m0 = unpack(base)
_, mp = unpack(pert)
print(pid, 'image', img.shape, 'base masks', len(m0), 'perturbed masks', len(mp),
      'volumes ml', [round(m.sum() * spacing ** 3 / 1000, 1) for m in m0 + mp])
np.savez_compressed(out, image=img, base=np.stack(m0), perturbed=np.stack(mp), spacing=spacing,
                    adapt=np.array(ADAPT), reps=REPS)
