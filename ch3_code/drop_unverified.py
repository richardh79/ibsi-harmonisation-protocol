"""Apply Methods 3.2, step 3 to the worked-case feature tables: keep only features with an IBSI reference value.

A feature column is kept when its name, with the bin-width suffix removed, is a feature that matched its IBSI
digital phantom reference value (`verification/compare_digital.csv`, column `mirp_name`). Implementation-specific
features without a reference value (for MIRP 2.7.0, the intensity-volume histogram points at 25, 50 and 75
percent and their differences) are dropped. Non-feature columns (identifiers and image, mask and diagnostic
metadata) are kept. The unfiltered tables are copied once to `features_unfiltered/` beside the input folder.
Usage: python drop_unverified.py <features_dir>
"""
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

fdir = Path(sys.argv[1])
ref = pd.read_csv(Path(__file__).parent / 'verification' / 'compare_digital.csv')
ok = set(ref.loc[ref['class'] == 'match', 'mirp_name'].astype(str))
META = ('patient', 'img_', 'image_', 'int_mask_', 'morph_mask_', 'diag_', 'sample_')
backup = fdir.parent / 'features_unfiltered'
backup.mkdir(exist_ok=True)
for f in sorted(fdir.glob('*.csv')):
    if not (backup / f.name).exists():
        shutil.copy2(f, backup / f.name)
    d = pd.read_csv(backup / f.name)
    feats = [c for c in d.columns if not c.startswith(META) and d[c].dtype.kind in 'fi']
    drop = [c for c in feats if re.sub(r'_fbs_w[0-9.]+', '', c) not in ok]
    d.drop(columns=drop).to_csv(f, index=False)
    print(f'{f.name}: dropped {len(drop)} {sorted(set(re.sub(r"_fbs_w[0-9.]+", "", c) for c in drop))}')
