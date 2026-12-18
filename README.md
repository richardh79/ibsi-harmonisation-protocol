# Feature harmonisation, reproducibility and IBSI: worked example

Code and derived data for the worked example of the protocol chapter *Feature Harmonisation, Reproducibility, and
the Image Biomarker Standardisation Initiative (IBSI)*, by Abdulrahman Nasser Al Mopti, in *Segmentation in Cancer
Imaging: Principles, Protocols, and Applications* (Methods in Molecular Biology, Springer).

The example carries one public FDG PET/CT cohort through every step of the protocol: software verification against
IBSI reference values, SUV verification, segmentation sensitivity, perturbation robustness, batch detection and
cross-fitted ComBat harmonisation with a permuted-batch null.

## Contents

| Path | What it holds |
|---|---|
| `ch3_code/` | Analysis scripts (Python) and the two shell drivers `run_all.sh` and `run_statistics.sh` |
| `ch3_code/gate/` | Patient-level cohort tables, scan-start rules, SUV checks and partition support |
| `ch3_code/verification/` | Digital phantom comparison, CT configuration summary and ComBat benchmark |
| `ch3_code/results/` | Every recorded result reported in the chapter |
| `ch3_code/reference_data/`, `ch3_code/reference_values/` | IBSI 1 digital phantom and its reference values |
| `_data_ch3/features/` | Feature tables for the 50 patients, restricted to IBSI-verified features |
| `_data_ch3/series.json` | Series identifiers used to fetch the images |
| `figure_scripts/make_figures_ch3.py` | Figures 1 to 4 of the chapter |

## Environment

Python 3.14.3 with the packages pinned in `ch3_code/requirements_ch3.txt` (MIRP 2.7.0):

```
python -m venv env
env/Scripts/python -m pip install -r ch3_code/requirements_ch3.txt   # env/bin/python on Linux and macOS
```

## Reproduce the statistics

From the repository root, with the feature tables supplied here:

```
PYTHON=env/Scripts/python sh ch3_code/run_all.sh
```

The permuted-batch null runs with six parallel jobs; set `OPENBLAS_NUM_THREADS=1` (the driver does) to keep memory
use bounded.

## Reproduce the features from the images

1. Fetch the PET series and PET-grid RTSTRUCTs: `python ch3_code/fetch_sts.py _data_ch3/series.json _data_ch3/sts`.
2. Build the cohort table: `python ch3_code/build_cohort_table.py` (see its docstring for arguments).
3. Extract features with `ch3_code/extract_cohort.py` and the perturbed versions with `ch3_code/extract_perturbed.py`
   or `ch3_code/run_image_chain_parallel.py`.
4. Keep only IBSI-verified features: `python ch3_code/drop_unverified.py _data_ch3/features`.

## Verify the software

- Digital phantom: `python ch3_code/ibsi_verify_digital.py ch3_code/reference_data/ibsi_1_digital_phantom ch3_code/reference_values/ibsi_1_dig_phantom.csv <out.csv>`.
- CT configurations A to E: `python ch3_code/ibsi_verify_ct.py <ct_phantom_dir> <out_dir> [configs] [exact] [families]`
  (default `acde`; add `b` for configuration B, `exact` to compute Moran's I and Geary's C without approximation). The IBSI CT
  radiomics phantom and its reference values are released under CC BY-NC 3.0 and are not redistributed here;
  download them from https://github.com/theibsi/data_sets.
- SUV: `ch3_code/suv_dro_check.py` against the IBSI-SUV digital reference objects
  (https://github.com/oncoray/suv_computation), and `ch3_code/suv_voxelwise_check.py` against the independent route
  in `ch3_code/suv_independent.py`.

## Data and licences

- Code: MIT licence (`LICENSE`).
- Images: The Cancer Imaging Archive, Soft-tissue-Sarcoma collection, CC BY 3.0. Vallières M, Freeman CR, Skamene SR,
  El Naqa I (2015) Data from a radiomics model from joint FDG-PET and MRI texture features for the prediction of lung
  metastases in soft-tissue sarcomas of the extremities (Soft-tissue-Sarcoma). The Cancer Imaging Archive. doi:10.7937/K9/TCIA.2015.7GO2GSKS.
  The feature tables here are derived from that collection under the same licence.
- IBSI 1 digital phantom and reference values: CC BY 4.0, https://github.com/theibsi/data_sets.

## Citation

Cite the chapter; `CITATION.cff` gives the repository record.
