#!/bin/sh
# Full recomputation of the worked example from the feature tables. Run from the repository root.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=${PYTHON:-python}
F=_data_ch3/features
R=ch3_code/results
for g in native common; do
  $P ch3_code/robustness.py target $F/features_${g}_fbs0.5.csv $F/features_${g}_fbs0.5_GTV_Edema.csv $R/target_definition_${g}_fbs0.5.csv > $R/target_definition_${g}_fbs0.5.txt 2>&1 &
done
$P ch3_code/robustness.py robust $F/perturbed_mask_fbs0.5.csv $R/robust_mask_fbs0.5.csv 0.90 > $R/robust_mask_fbs0.5.txt 2>&1 &
$P ch3_code/robustness.py robust $F/perturbed_image_fbs0.5.csv $R/robust_image_fbs0.5.csv 0.90 > $R/robust_image_fbs0.5.txt 2>&1 &
wait
sh ch3_code/run_statistics.sh
echo all done
