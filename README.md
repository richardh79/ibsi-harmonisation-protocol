# Feature harmonisation, reproducibility and IBSI: worked example

Code and derived data for the worked example of the protocol chapter *Feature Harmonisation, Reproducibility, and
the Image Biomarker Standardisation Initiative (IBSI)*, by Abdulrahman Al Mopti, in *Segmentation in Cancer
Imaging: Principles, Protocols, and Applications* (Methods in Molecular Biology, Springer).

The example carries one public FDG PET/CT cohort through every step of the protocol: software verification against
IBSI reference values, SUV verification, segmentation sensitivity, perturbation robustness, batch detection and
cross-fitted ComBat harmonisation with a permuted-batch null.

## Contents

| Path | What it holds |
|---|---|
| `ch3_code/` | Analysis scripts (Python) and the two shell drivers `run_all.sh` and `run_statistics.sh` |
| `ch3_code/gate/` | Cohort tables, scan-start rules, SUV checks and partition support, read by the statistics scripts |
| `ch3_code/verification/` | Digital phantom comparison, CT configuration summary (`summary.csv`) and ComBat benchmark |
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

The drivers are POSIX shell scripts. On Windows, run them from Git Bash.

## Reproduce the statistics

From the repository root, with the feature tables supplied here:

```
PYTHON=env/Scripts/python sh ch3_code/run_all.sh
```

The driver overwrites the files in `ch3_code/results/`, so compare a fresh run against a copy of that folder. The
permuted-batch null is the slowest step; it runs six parallel jobs, and the driver sets `OPENBLAS_NUM_THREADS=1`
to keep memory use bounded. `sh ch3_code/run_statistics.sh` reruns only batch detection, cross-fitted ComBat,
the null and the simulation.

## Reproduce the features from the images

Run from the repository root. Images are downloaded to `_data_ch3/sts`.

1. Fetch the PET series and PET-grid RTSTRUCTs from The Cancer Imaging Archive:
   `python ch3_code/fetch_sts.py _data_ch3/series.json _data_ch3/sts`
2. Download the clinical spreadsheet `INFOclinical_STS.xlsx` from the Soft-tissue-Sarcoma collection page
   (doi:10.7937/K9/TCIA.2015.7GO2GSKS) into `_data_ch3/`. Its SHA-256 is recorded in
   `ch3_code/gate/cohort_provenance.json`; check it before use. Then build the cohort table:
   `python ch3_code/build_cohort_table.py _data_ch3 <out_dir>`
3. Extract features on each grid at the two bin widths, 0.1 and 0.5 SUV.

   ```
   python ch3_code/extract_cohort.py <out_dir>/cohort_table.csv _data_ch3/sts _data_ch3/features native 0.1 0.5
   python ch3_code/extract_cohort.py <out_dir>/cohort_table.csv _data_ch3/sts _data_ch3/features common 0.1 0.5
   ```
   For the oedema-inclusive contour, set the environment variable `ROI=GTV_Edema` and repeat both commands with
   bin width 0.5; the outputs end in `_GTV_Edema.csv`.
4. Run the perturbation chains at 0.5 SUV:
   ```
   python ch3_code/extract_perturbed.py <out_dir>/cohort_table.csv _data_ch3/sts _data_ch3/features mask 0.5
   python ch3_code/run_image_chain_parallel.py <out_dir>/cohort_table.csv _data_ch3/sts _data_ch3/features 0.5 <n_jobs>
   ```
   The second command runs the image chain of `extract_perturbed.py` in parallel subsets and merges them. Both
   chains run on the common isotropic grid by design (see the docstring of `extract_perturbed.py`).
5. Keep only IBSI-verified features: `python ch3_code/drop_unverified.py _data_ch3/features`. The unfiltered
   tables are kept in `_data_ch3/features_unfiltered/`.
6. Figure 3 case data: `python ch3_code/fig3_case_masks.py _data_ch3/sts STS_032 _data_ch3/features/fig3_STS_032.npz`

The `image_directory` column of the feature tables records relative paths written on Windows
(`_data_ch3\sts\...`). It is provenance only and is not read by any script.

## Verify the software

- Digital phantom:
  `python ch3_code/ibsi_verify_digital.py ch3_code/reference_data/ibsi_1_digital_phantom ch3_code/reference_values/ibsi_1_dig_phantom.csv <out.csv>`
- CT configurations A to E. The IBSI CT radiomics phantom and its reference values are released under
  CC BY-NC 3.0 and are not redistributed here; download them from https://github.com/theibsi/data_sets. Then:
  ```
  python ch3_code/ibsi_verify_ct.py <ct_phantom_dir> <out_dir> abcde
  python ch3_code/ibsi_verify_ct.py <ct_phantom_dir> <out_dir> abcde exact
  ```
  The arguments are `<ct_phantom_dir> <out_dir> [configs] [exact] [families]`; `configs` defaults to `acde`,
  and `families` defaults to `all`. The `exact` option computes Moran's I and Geary's C without approximation;
  it changes only the morphological family, so `exact morphological` is enough for that check. Outputs are named
  `ct_config_<c>[_exact]_computed.csv`. Compare each with its reference values:
  `python ch3_code/ibsi_compare.py <out_dir>/ct_config_<c>_exact_computed.csv <reference_csv> <out_csv>`
  Here `<reference_csv>` is the semicolon-separated reference-value file for the matching configuration in the
  downloaded IBSI CT phantom folder. The recorded counts for every run are in `ch3_code/verification/summary.csv`;
  `ct_b_exact` was run with `exact morphological`.
- SUV: `python ch3_code/suv_dro_check.py <dro_root> <out_csv>` against the IBSI-SUV digital reference objects
  (https://github.com/oncoray/suv_computation), and `python ch3_code/suv_voxelwise_check.py _data_ch3/sts <out_csv>`
  against the independent route in `ch3_code/suv_independent.py`.

## Figures

`python figure_scripts/make_figures_ch3.py [fig1 fig2 fig3 fig4]` writes EPS, PNG and TIFF files to `figures/`,
which it creates. With no argument it draws all four. Every value drawn is read from a result file, and each run
prints a ledger of those values.

## Data and licences

- Code: MIT licence (`LICENSE`).
- Images: The Cancer Imaging Archive, Soft-tissue-Sarcoma collection, CC BY 3.0. Vallières M, Freeman CR, Skamene SR,
  El Naqa I (2015) Data from a radiomics model from joint FDG-PET and MRI texture features for the prediction of lung
  metastases in soft-tissue sarcomas of the extremities (Soft-tissue-Sarcoma). The Cancer Imaging Archive. doi:10.7937/K9/TCIA.2015.7GO2GSKS.
  The feature tables here are derived from that collection under the same licence.
- IBSI 1 digital phantom and reference values: CC BY 4.0, https://github.com/theibsi/data_sets.

## Citation

Cite the chapter; `CITATION.cff` gives the repository record.
