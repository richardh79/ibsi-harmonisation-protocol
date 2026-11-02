"""Independent body-weight SUV calculation from DICOM PET, for checking an extraction tool's SUV conversion.

Implements the IBSI-SUV manual (v3.1.0, github.com/oncoray/suv_computation) for Units BQML and Decay
Correction START: per-slice Rescale Slope and Intercept; dose in MBq below 10^4; weight in grams at or
above 1000; scan start from the vendor private tag (GE, Siemens), else acquisition time when it equals the
series time, else back-computed from frame timing (GE formula differs); administration date checked for
plausibility, with refusal for long-lived radionuclides when the date is unknown. Anything outside that
pathway is refused rather than guessed.

The ROI comes from a NIfTI mask and is mapped onto the DICOM grid through world coordinates
(NIfTI RAS converted to DICOM LPS), so no voxel-order assumption is shared with the tool under test.

Usage: python suv_independent.py <pet_dicom_dir> <mask_nifti> -> prints SUVmin, SUVmedian, SUVmax
"""
import glob
import math
import sys
from datetime import datetime, timedelta

import nibabel as nib
import numpy as np
import pydicom


class Refused(Exception):
    pass


def dt(date, time):
    time = str(time).split('.')[0].ljust(6, '0')
    return datetime.strptime(f"{date}{time}", "%Y%m%d%H%M%S")


def series_volume(folder):
    files = [pydicom.dcmread(f) for f in glob.glob(f"{folder}/*.dcm")]
    if not files:
        raise Refused('no DICOM files')
    first = files[0]
    if str(first.get('Units', '')).upper() != 'BQML':
        raise Refused(f"Units {first.get('Units')!r} outside the BQML pathway")
    if str(first.get('DecayCorrection', '')).upper() != 'START':
        raise Refused(f"DecayCorrection {first.get('DecayCorrection')!r} outside the START pathway")
    row, col = np.array(first.ImageOrientationPatient[:3], float), np.array(first.ImageOrientationPatient[3:], float)
    normal = np.cross(row, col)
    files.sort(key=lambda d: float(np.dot(normal, np.array(d.ImagePositionPatient, float))))
    vol = np.stack([d.pixel_array.astype(float) * float(d.get('RescaleSlope', 1)) + float(d.get('RescaleIntercept', 0))
                    for d in files])
    dr, dc = (float(v) for v in first.PixelSpacing)
    origin = np.array(files[0].ImagePositionPatient, float)
    if len(files) > 1:
        step = (np.array(files[-1].ImagePositionPatient, float) - origin) / (len(files) - 1)
    else:
        step = normal * float(first.SliceThickness)
    # voxel (k, i, j) -> LPS world: origin + j*dc*row + i*dr*col + k*step
    affine = np.eye(4)
    affine[:3, 0] = step
    affine[:3, 1] = col * dr
    affine[:3, 2] = row * dc
    affine[:3, 3] = origin
    return files, vol, affine


def _private_dt(d, tag):
    if tag in d and d[tag].value:
        v = d[tag].value
        v = v.decode(errors='ignore') if isinstance(v, bytes) else str(v)
        try:
            return datetime.strptime(v.strip().split('.')[0][:14], "%Y%m%d%H%M%S")
        except ValueError:
            return None
    return None


def scan_start(files, half):
    """Scan start datetime, in the rule order of the IBSI-SUV manual (v3.1.0)."""
    d = files[0]
    mfr = str(d.get('Manufacturer', '')).upper()
    if 'GE' in mfr.split() or mfr.startswith('GE'):
        t = _private_dt(d, (0x0009, 0x100D))
        if t:
            return t, 'GE private scan start (0009,100D)'
    if 'SIEMENS' in mfr:
        t = _private_dt(d, (0x0071, 0x1022))
        if t:
            return t, 'Siemens private decay-correction datetime (0071,1022)'
    series = dt(d.SeriesDate, d.SeriesTime)
    acqs = [dt(f.AcquisitionDate, f.AcquisitionTime) for f in files]
    if all(a == series for a in acqs):
        return series, 'acquisition equals series datetime'
    lam = math.log(2) / half
    starts = []
    for f, a in zip(files, acqs):
        if f.get('FrameReferenceTime') is None:
            raise Refused('Frame Reference Time absent, scan start cannot be back-computed')
        delta = float(f.FrameReferenceTime) / 1000.0
        if mfr.startswith('GE'):
            starts.append(a - timedelta(seconds=delta))
            continue
        if f.get('ActualFrameDuration') in (None, ''):
            raise Refused('Actual Frame Duration absent and not GE')
        T = float(f.ActualFrameDuration) / 1000.0
        t_ave = math.log(lam * T / (1 - math.exp(-lam * T))) / lam
        starts.append(a + timedelta(seconds=t_ave - delta))
    return min(starts), 'back-computed from acquisition and frame timing'


def suv_factor(files, report=False):
    """Body-weight SUV factor following the IBSI-SUV manual (v3.1.0) for Units BQML and Decay Correction START."""
    d = files[0]
    try:
        rp = d.RadiopharmaceuticalInformationSequence[0]
        dose = float(rp.RadionuclideTotalDose)
        half = float(rp.RadionuclideHalfLife)
        weight = float(d.PatientWeight)
    except (AttributeError, IndexError, TypeError, ValueError) as e:
        raise Refused(f'missing dose, half-life or weight: {e}')
    if dose <= 0 or half <= 0 or weight <= 0:
        raise Refused('non-positive dose, half-life or weight')
    if dose < 1e4:
        dose *= 1e6                                   # stored in MBq
    weight_g = weight if weight >= 1000 else weight * 1000.0
    start, rule = scan_start(files, half)
    inj = None
    if rp.get('RadiopharmaceuticalStartDateTime'):
        inj = datetime.strptime(str(rp.RadiopharmaceuticalStartDateTime).split('.')[0][:14], "%Y%m%d%H%M%S")
        elapsed = (start - inj).total_seconds()
        if elapsed < 0 or elapsed > 10 * half:        # date component implausible: treat as altered
            inj = None
            if half > 86400:
                raise Refused('administration datetime implausible for a long-lived radionuclide')
    if inj is None:
        if not rp.get('RadiopharmaceuticalStartTime'):
            raise Refused('no administration time')
        if half > 86400:
            raise Refused('administration date unknown for a long-lived radionuclide')
        inj = dt(start.strftime('%Y%m%d'), rp.RadiopharmaceuticalStartTime)
        if inj > start:
            inj -= timedelta(days=1)                  # uptake spanning midnight
    elapsed = (start - inj).total_seconds()
    decayed = dose * math.exp(-math.log(2) * elapsed / half)
    factor = weight_g / decayed
    return (factor, rule, elapsed) if report else factor


def roi_values(vol, affine, mask_path):
    m = nib.load(mask_path)
    data = np.asarray(m.dataobj) > 0.5
    ijk = np.argwhere(data)
    ras = nib.affines.apply_affine(m.affine, ijk)
    lps = ras * np.array([-1, -1, 1])
    idx = np.rint(nib.affines.apply_affine(np.linalg.inv(affine), lps)).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(vol.shape)), axis=1)
    if not ok.all():
        raise Refused(f'{(~ok).sum()} mask voxels fall outside the PET grid')
    return vol[idx[:, 0], idx[:, 1], idx[:, 2]]


if __name__ == '__main__':
    folder, mask = sys.argv[1:3]
    try:
        files, vol, affine = series_volume(folder)
        v = roi_values(vol, affine, mask) * suv_factor(files)
        print(f"{v.min():.4f},{np.median(v):.4f},{v.max():.4f}")
    except Refused as e:
        print(f"REFUSED: {e}")
