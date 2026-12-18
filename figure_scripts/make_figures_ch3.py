"""Generate the figures for "Feature Harmonisation, Reproducibility, and the IBSI" (chapter 3).

Fig 1  schematic: the IBSI extraction chain and the reference data that verify each part.
Fig 2  computed: the IBSI 1 digital phantom and one worked co-occurrence matrix (ch3_code/reference_data).
Fig 3  computed: sensitivity of features to the contour, case STS_032 and all 50 patients
       (_data_ch3/features/fig3_STS_032.npz, ch3_code/results/robust_mask_fbs0.5_size.csv).
Fig 4  computed: ComBat on simulated data with a known truth, five design scenarios
       (ch3_code/results/simulation_combat_summary.csv, simulate_combat.py, seed 20261102).

Every number drawn is read from a result file; nothing is typed. Each run prints a ledger of the drawn values
so the captions can be checked against the data. Greyscale encoding throughout (the volume prints in black and
white). Figures are written as EPS, PNG and TIFF to the output folder, which is created if missing.

Usage: python figure_scripts/make_figures_ch3.py [fig1 fig2 fig3 fig4]
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).parent.parent
OUT = ROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / 'ch3_code' / 'results'
AUTHOR = 'Dr Abdulrahman Al Mopti'

for fam in ('Times New Roman', 'Nimbus Roman', 'DejaVu Serif'):
    if any(f.name == fam for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams['font.serif'] = [fam]
        break
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9, 'axes.titlesize': 10,
    'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'axes.linewidth': 0.8, 'lines.linewidth': 1.2,
    'ps.fonttype': 3,          # Type 3, never 42 (see the chapter 1 EPS incident)
    'mathtext.fontset': 'stix',
})
PNG_DPI, TIFF_DPI = 600, 1200
INK, MID, LIGHT = '#0b0b0b', '#52514e', '#8a8983'
LEDGER = []


def ledger(value, meaning, source):
    LEDGER.append((value, meaning, source))


def _finalise_raster(path, dpi, greyscale=False):
    with Image.open(path) as im:
        im.load()
        flat = Image.new('RGB', im.size, 'white')
        flat.paste(im, mask=im.split()[-1] if im.mode in ('RGBA', 'LA') else None)
    if greyscale:
        flat = flat.convert('L')
    kw = {'dpi': (dpi, dpi)}
    if path.suffix.lower() in ('.tif', '.tiff'):
        kw['compression'] = 'tiff_lzw'
    flat.save(path, **kw)


def save(fig, stem):
    eps, png, tif = (OUT / f'{stem}.{e}' for e in ('eps', 'png', 'tif'))
    fig.savefig(eps, format='eps', bbox_inches='tight', pad_inches=0.05)
    fig.savefig(png, format='png', dpi=PNG_DPI, bbox_inches='tight', pad_inches=0.05, metadata={'Software': None})
    fig.savefig(tif, format='tiff', dpi=TIFF_DPI, bbox_inches='tight', pad_inches=0.05,
                pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    raw = eps.read_bytes().decode('latin-1')
    raw = re.sub(r'%%Creator: [Mm]atplotlib.*', f'%%Creator: {AUTHOR}', raw, count=1)
    raw = re.sub(r'%%Title: .*', f'%%Title: {stem}.eps', raw, count=1)
    raw = raw.replace('Converted from TrueType to Type 3 by Matplotlib.', 'Converted from TrueType to Type 3.')
    raw = re.sub(r'(?m)^(%%\w+:).*[Mm]atplotlib.*$', lambda m: m.group(1) + ' ' + AUTHOR, raw)
    eps.write_bytes(raw.encode('latin-1'))
    _finalise_raster(png, PNG_DPI)
    _finalise_raster(tif, TIFF_DPI, greyscale=True)
    print(f'  {eps.name} {eps.stat().st_size // 1024} KB  {png.name} {png.stat().st_size // 1024} KB  '
          f'{tif.name} {tif.stat().st_size // 1024} KB')


# ------------------------------------------------------------------ figure 1
def figure1():
    """The IBSI extraction chain as it branches, with the reference data that verifies each part.
    Message: image and mask travel separate paths, re-segmentation splits the mask in two, only histogram and
    texture features use discretised values, and SUV conversion is verified by different reference data than the
    rest of the chain. Schematic: no data drawn; chain order from the IBSI reference manual (zwanenburg2020)."""
    fig, ax = plt.subplots(figsize=(5.6, 2.75))
    ax.set_xlim(0, 105.5); ax.set_ylim(-3, 52); ax.axis('off')
    H = 7.6
    box = {}

    def node(key, x, y, text, w, fill='white', bold=False):
        box[key] = (x, y, w)
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x - w / 2, y - H / 2), w, H,
                     boxstyle='round,pad=0,rounding_size=1.2', fc=fill, ec=INK, lw=0.8))
        ax.text(x, y, text, ha='center', va='center', fontsize=8, fontweight='bold' if bold else 'normal',
                linespacing=1.0)

    def R(k, dy=0.0): x, y, w = box[k]; return x + w / 2, y + dy
    def L(k, dy=0.0): x, y, w = box[k]; return x - w / 2, y + dy
    def T(k): x, y, w = box[k]; return x, y + H / 2
    def B(k): x, y, w = box[k]; return x, y - H / 2

    def arrow(p0, p1, ls='-'):
        ax.annotate('', xy=p1, xytext=p0, arrowprops=dict(arrowstyle='-|>', lw=0.8, ls=ls, color=INK,
                    mutation_scale=7, shrinkA=0, shrinkB=0.6))

    yi, ym = 41, 21            # image lane, mask lane
    node('pet', 8.5, yi, 'PET image\n(Bq/ml)', 15, fill='#ececec', bold=True)
    node('con', 8.5, ym, 'Contour', 15, fill='#ececec', bold=True)
    node('suv', 25.5, yi, 'SUV\nconversion', 14.5)
    node('ii', 42.5, yi, 'Image\ninterpolation', 15)
    node('mi', 42.5, ym, 'Mask\ninterpolation', 15)
    node('rs', 59.5, ym, 'Re-\nsegmentation', 15.5)
    node('im', 79.5, yi + 6, 'Intensity\nmask', 15)
    node('mm', 79.5, ym - 8, 'Morphological\nmask', 17)
    node('di', 79.5, yi - 8.5, 'Discretisation', 16.5)
    node('st', 97.8, yi + 6, 'Statistics', 14)
    node('ht', 97.8, yi - 8.5, 'Histogram,\ntexture', 14)
    node('mo', 97.8, ym - 8, 'Morphology', 14)
    arrow(R('pet'), L('suv'))
    arrow(R('suv'), L('ii'))
    arrow(R('con'), L('mi'))
    arrow(R('mi'), L('rs'))
    arrow(R('ii'), T('rs'), ls='--')                     # re-segmentation reads image intensities
    arrow(R('rs', 1.5), L('im', -1.5))
    arrow(R('rs', -1.5), L('mm', 1.0))
    arrow(R('im'), L('st'))
    arrow(B('im'), T('di'))
    arrow(R('di'), L('ht'))
    arrow(R('mm'), L('mo'))
    # verification brackets
    def bracket(x0, x1, y, label):
        ax.plot([x0, x0, x1, x1], [y + 1.4, y, y, y + 1.4], color=MID, lw=0.8)
        ax.text((x0 + x1) / 2, y - 1.2, label, ha='center', va='top', fontsize=8, color=MID)
    bracket(L('suv')[0], R('suv')[0], 2.5, 'IBSI-SUV')
    bracket(L('ii')[0], R('mo')[0], 2.5, 'IBSI 1: digital phantom and CT configurations')
    save(fig, 'Fig1')


# ------------------------------------------------------------------ figure 2
def figure2():
    """IBSI digital phantom (CC BY 4.0) and one worked grey-level co-occurrence matrix.
    Message: a feature is defined down to which voxels count, which grey levels exist and which neighbours pair;
    the phantom fixes all three, so two implementations must agree on it exactly.
    Data of record: ch3_code/reference_data/ibsi_1_digital_phantom (NIfTI image and mask, as released)."""
    import nibabel as nib
    d = ROOT / 'ch3_code' / 'reference_data' / 'ibsi_1_digital_phantom' / 'nifti'
    img = np.asarray(nib.load(d / 'image' / 'phantom.nii.gz').dataobj).astype(int)
    msk = np.asarray(nib.load(d / 'mask' / 'mask.nii.gz').dataobj).astype(bool)
    nx, ny, nz = img.shape
    levels = np.arange(1, img[msk].max() + 1)          # grey levels 1..max inside the mask, absent ones kept
    ledger(sorted(set(img[msk].tolist())), 'Fig 2 grey levels present in the mask', 'phantom.nii.gz')
    ledger(int((~msk).sum()), 'Fig 2 voxels outside the mask', 'mask.nii.gz')
    fig = plt.figure(figsize=(5.6, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.18)
    gl = gs[0].subgridspec(2, 2, wspace=0.10, hspace=0.30)
    plt.rcParams['hatch.color'] = LIGHT
    plt.rcParams['hatch.linewidth'] = 0.5
    grey = {1: '#ffffff', 2: '#ffffff', 3: '#d9d9d9', 4: '#bdbdbd', 5: '#ffffff', 6: '#8c8c8c'}
    for k in range(nz):
        ax = fig.add_subplot(gl[k // 2, k % 2])
        for y in range(ny):
            for x in range(nx):
                v, inside = img[x, y, k], msk[x, y, k]
                ax.add_patch(plt.Rectangle((x, y), 1, 1, fc=grey.get(v, '#ffffff') if inside else '#ffffff',
                                           ec=INK, lw=0.6, hatch=None if inside else '///'))
                ax.text(x + 0.5, y + 0.52, str(v), ha='center', va='center', fontsize=8,
                        color='white' if inside and v == 6 else INK,
                        style='normal' if inside else 'italic',
                        bbox=None if inside else dict(fc='white', ec='none', pad=0.3))
        ax.set_xlim(0, nx); ax.set_ylim(ny, 0); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'Slice {k + 1}', fontsize=8, pad=3)
        if k == 0:
            ax.text(-0.3, -0.75, 'A', fontsize=12, fontweight='bold', ha='right', va='bottom')
    # worked matrix: slice 1, neighbours one voxel apart along x, both orders counted
    k = 0
    G = np.zeros((len(levels), len(levels)), int)
    for y in range(ny):
        for x in range(nx - 1):
            if msk[x, y, k] and msk[x + 1, y, k]:
                i, j = img[x, y, k] - 1, img[x + 1, y, k] - 1
                G[i, j] += 1
                G[j, i] += 1
    ledger(int(G.sum()), 'Fig 2B total pair count (slice 1, x direction, symmetric)', 'phantom.nii.gz')
    ledger(G.tolist(), 'Fig 2B matrix', 'phantom.nii.gz')
    ax = fig.add_subplot(gs[1])
    n = len(levels)
    for i in range(n):
        for j in range(n):
            absent = levels[i] not in img[msk] or levels[j] not in img[msk]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fc='#ececec' if absent else 'white', ec=INK, lw=0.6))
            ax.text(j + 0.5, i + 0.53, str(G[i, j]), ha='center', va='center', fontsize=8,
                    color=MID if absent else INK, fontweight='bold' if G[i, j] else 'normal')
    ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect('equal')
    ax.set_xticks(np.arange(n) + 0.5); ax.set_xticklabels(levels)
    ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels(levels)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position('top')
    ax.tick_params(length=0)
    ax.set_xlabel('Grey level j', fontsize=8, labelpad=3); ax.set_ylabel('Grey level i', fontsize=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(-1.0, -1.45, 'B', fontsize=12, fontweight='bold', ha='right', va='bottom')
    save(fig, 'Fig2')


# ------------------------------------------------------------------ figure 3
def figure3():
    """Segmentation sensitivity in the worked example.
    Message: perturbing the contour moves features, and it moves them most in small lesions.
    Data of record: _data_ch3/features/fig3_STS_032.npz (fig3_case_masks.py, MIRP mask chain on STS_032) and
    ch3_code/results/robust_mask_fbs0.5_size.csv (robustness.py robust, all 50 patients)."""
    from skimage import measure
    case = 'STS_032'
    z = np.load(ROOT / '_data_ch3' / 'features' / f'fig3_{case}.npz')
    img, base, pert, sp = z['image'], z['base'][0], z['perturbed'], float(z['spacing'])
    k = int(np.argmax(base.sum(axis=(1, 2))))                       # axial slice with the largest lesion area
    ledger(k, 'Fig 3A slice index (largest mask area, MIRP common grid)', f'fig3_{case}.npz')
    ys, xs = np.where(np.any(np.concatenate([base[None], pert])[:, k], axis=0))
    pad = 4
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad + 1, xs.min() - pad, xs.max() + pad + 1
    sl = img[k, y0:y1, x0:x1]
    vmax = float(np.ceil(img[k][base[k]].max()))
    ledger(vmax, 'Fig 3A SUV window upper bound (ceil of slice maximum in the mask)', f'fig3_{case}.npz')
    vols = [round(m.sum() * sp ** 3 / 1000, 1) for m in [base] + list(pert)]
    ledger(vols, 'Fig 3A volumes, unperturbed then the 9 perturbed masks (ml)', f'fig3_{case}.npz')

    fig = plt.figure(figsize=(5.6, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.42)
    a = fig.add_subplot(gs[0])
    ext = (0, sl.shape[1] * sp, sl.shape[0] * sp, 0)
    im = a.imshow(sl, cmap='Greys', vmin=0, vmax=vmax, extent=ext, interpolation='nearest')
    for m in pert:
        for c in measure.find_contours(m[k, y0:y1, x0:x1].astype(float), 0.5):
            a.plot((c[:, 1] + 0.5) * sp, (c[:, 0] + 0.5) * sp, color=MID, lw=0.6)
    for c in measure.find_contours(base[k, y0:y1, x0:x1].astype(float), 0.5):
        a.plot((c[:, 1] + 0.5) * sp, (c[:, 0] + 0.5) * sp, color='white', lw=2.2)
        a.plot((c[:, 1] + 0.5) * sp, (c[:, 0] + 0.5) * sp, color=INK, lw=1.0)
    w = ext[1]
    a.plot([w - 6 - 50, w - 6], [ext[2] - 6] * 2, color=INK, lw=1.6, solid_capstyle='butt')
    a.text(w - 6 - 25, ext[2] - 9, '50 mm', ha='center', va='bottom', fontsize=8,
           bbox=dict(fc='white', ec='none', pad=0.5))
    a.set_xticks([]); a.set_yticks([])
    for sp_ in a.spines.values():
        sp_.set_linewidth(0.6)
    cb = fig.colorbar(im, ax=a, orientation='horizontal', fraction=0.06, pad=0.04, ticks=[0, vmax])
    cb.set_label('SUV', fontsize=8, labelpad=-8)
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_linewidth(0.6)
    a.text(-0.04, 1.03, 'A', transform=a.transAxes, fontsize=12, fontweight='bold', ha='right', va='bottom')

    b = fig.add_subplot(gs[1])
    src = RES / 'robust_mask_fbs0.5_size.csv'
    d = pd.read_csv(src).set_index('patient')
    feats = [c for c in d.columns if c != 'volume_ml']
    med = d[feats].median(axis=1)
    from scipy.stats import spearmanr
    rho = spearmanr(d.volume_ml, med).statistic
    ledger(round(rho, 2), 'Fig 3B Spearman rho, median scaled within-patient SD vs volume', src.name)
    ledger((round(d.volume_ml.min(), 1), round(d.volume_ml.max(), 1)), 'Fig 3B volume range (ml)', src.name)
    b.scatter(d.volume_ml, med, s=14, facecolor='white', edgecolor=INK, linewidth=0.8, zorder=2)
    b.scatter(d.volume_ml[case], med[case], s=22, facecolor=INK, edgecolor=INK, zorder=3)
    b.annotate(case, (d.volume_ml[case], med[case]), xytext=(260, 0.30), textcoords='data', fontsize=8,
               ha='left', va='center', arrowprops=dict(arrowstyle='-', lw=0.6, color=MID, shrinkA=2, shrinkB=4))
    ledger(round(med[case], 3), f'Fig 3B {case} median scaled within-patient SD', src.name)
    b.set_xscale('log')
    b.set_xticks([10, 100, 1000]); b.set_xticklabels(['10', '100', '1000'])
    b.minorticks_off()
    b.set_xlabel('Lesion volume (ml)')
    b.set_ylabel('Within-patient change\n(median over features, cohort SD)')
    b.set_ylim(bottom=0)
    b.spines[['top', 'right']].set_visible(False)
    b.text(-0.02, 1.03, 'B', transform=b.transAxes, fontsize=12, fontweight='bold', ha='right', va='bottom')
    save(fig, 'Fig3')


# ------------------------------------------------------------------ figure 4
def figure4():
    src = RES / 'simulation_combat_summary.csv'
    s = pd.read_csv(src)
    scen = [('supported', 'Supported'), ('imbalanced', 'Imbalanced\ncovariate'),
            ('violated', 'Batch effect\ndiffers by z'), ('confounded', 'Confounded'), ('no_batch', 'No batch\neffect')]
    meth = [('unharmonised', 'Unharmonised', dict(marker='o', mfc='white', mec=INK)),
            ('ComBat, z protected', 'ComBat, z protected', dict(marker='s', mfc=INK, mec=INK)),
            ('ComBat, z omitted', 'ComBat, z omitted', dict(marker='^', mfc=MID, mec=MID))]
    get = lambda sc, me: s[(s.scenario == sc) & (s.method == me)].iloc[0]

    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 3.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    ys = np.arange(len(scen))[::-1].astype(float)
    off = {'unharmonised': 0.22, 'ComBat, z protected': 0.0, 'ComBat, z omitted': -0.22}

    # panel A: error in the biological effect, median and 5th to 95th percentile over replicates
    floor = get('no_batch', 'unharmonised').bio_error
    a.axvline(floor, color=LIGHT, lw=0.8, ls=':', zorder=0)
    ledger(round(floor, 3), 'Fig 4A dotted line: no-batch biological error, unharmonised', src.name)
    for y, (sc, _) in zip(ys, scen):
        for me, lab, st in meth:
            r = get(sc, me)
            yy = y + off[me]
            if str(r.status).startswith('refused'):
                a.text(0.19, yy, 'refused', va='center', ha='left', fontsize=8, color=INK, style='italic')
                ledger('refused', f'Fig 4A {sc} {me}', src.name)
                continue
            a.plot([r.err_q05, r.err_q95], [yy, yy], color=st['mec'], lw=0.9, zorder=1)
            a.plot(r.bio_error, yy, ls='none', ms=5, mew=0.9, zorder=2, **st)
            ledger(round(r.bio_error, 3), f'Fig 4A {sc} {me} median biological error', src.name)
    a.set_xlim(0, 0.95)
    a.set_xlabel('Error in biological effect (residual SD)')
    a.set_yticks(ys)
    a.set_yticklabels([t for _, t in scen])
    a.text(-0.02, 1.02, 'A', transform=a.transAxes, fontsize=12, fontweight='bold', ha='right', va='bottom')

    # panel B: batch effect size before and after ComBat (z protected), pooled and within z
    nb = get('no_batch', 'unharmonised')
    b.axvspan(nb.batch_eps2, nb.batch_eps2_cond, color='#e4e3df', lw=0, zorder=0)
    ledger((round(nb.batch_eps2, 3), round(nb.batch_eps2_cond, 3)), 'Fig 4B shaded null band, no-batch pooled to within-z', src.name)
    for y, (sc, _) in zip(ys, scen):
        u = get(sc, 'unharmonised')
        c = get(sc, 'ComBat, z protected')
        for key, dy, ls in (('batch_eps2', 0.13, '-'), ('batch_eps2_cond', -0.13, '--')):
            x0 = u[key]
            b.plot(x0, y + dy, ls='none', marker='o', mfc='white', mec=INK, ms=5, mew=0.9, zorder=3)
            ledger(round(x0, 3), f'Fig 4B {sc} unharmonised {key}', src.name)
            if str(c.status).startswith('refused'):
                continue
            x1 = c[key]
            b.plot([x0, x1], [y + dy, y + dy], color=INK, lw=0.9, ls=ls, zorder=2)
            b.plot(x1, y + dy, ls='none', marker='s', mfc=INK, mec=INK, ms=4.5, zorder=3)
            ledger(round(x1, 3), f'Fig 4B {sc} ComBat z protected {key}', src.name)
        if str(c.status).startswith('refused'):
            b.text(0.30, y, 'stop: refused', va='center', ha='left', fontsize=8, style='italic', color=INK)
    b.set_xlim(0, 0.47)
    b.set_xlabel('Batch effect size (epsilon-squared)')
    b.text(-0.02, 1.02, 'B', transform=b.transAxes, fontsize=12, fontweight='bold', ha='right', va='bottom')
    for ax in (a, b):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(-0.6, len(scen) - 0.4)

    # one shared key, below both panels
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls='none', ms=5, mew=0.9, label=lab, **st) for _, lab, st in meth]
    h += [Line2D([], [], color=INK, lw=0.9, ls='-', label='Pooled'),
          Line2D([], [], color=INK, lw=0.9, ls='--', label='Within z strata')]
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.53, -0.07),
               handlelength=1.6, columnspacing=1.0, handletextpad=0.4, fontsize=8)
    save(fig, 'Fig4')


FIGS = {'fig1': figure1, 'fig2': figure2, 'fig3': figure3, 'fig4': figure4}

if __name__ == '__main__':
    for k in (sys.argv[1:] or FIGS):
        print(k)
        FIGS[k]()
    print('\nLedger (value | meaning | source):')
    for v, m, f in LEDGER:
        print(f'  {v} | {m} | {f}')
