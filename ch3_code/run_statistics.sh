#!/bin/sh
# Batch detection, cross-fitted ComBat, the permuted-batch null and the simulation.
# Run from the repository root.
P=${PYTHON:-python}
T=ch3_code/gate/cohort_table.csv
G=ch3_code/gate/cohort_table_grade2.csv
F=_data_ch3/features
R=ch3_code/results
$P ch3_code/batch_detect.py $T $F $R/batch_detect.csv > $R/batch_detect.txt 2>&1 &
for g in native common; do for w in 0.5 0.1; do
  LOG_SKEW=1 $P ch3_code/crossfit_combat.py $T $F/features_${g}_fbs${w}.csv $R/crossfit_log1_${g}_fbs${w} 5 20 > $R/crossfit_log1_${g}_fbs${w}.txt 2>&1 &
  $P ch3_code/crossfit_combat.py $T $F/features_${g}_fbs${w}.csv $R/crossfit_${g}_fbs${w} 5 20 > $R/crossfit_${g}_fbs${w}.txt 2>&1 &
done; done
COVAR=Grade LOG_SKEW=1 $P ch3_code/crossfit_combat.py $G $F/features_native_fbs0.5.csv $R/crossfit_grade2_log1_native_fbs0.5 5 20 > $R/crossfit_grade2_log1_native_fbs0.5.txt 2>&1 &
COVAR=Grade COVAR_UNPROTECTED=1 LOG_SKEW=1 $P ch3_code/crossfit_combat.py $G $F/features_native_fbs0.5.csv $R/crossfit_grade2unprot_log1_native_fbs0.5 5 20 > $R/crossfit_grade2unprot_log1_native_fbs0.5.txt 2>&1 &
wait
rm -rf _data_ch3/null_crossfit
$P ch3_code/null_crossfit.py $T $F _data_ch3/null_crossfit 20 6 > $R/null_crossfit.txt 2>&1
echo done
