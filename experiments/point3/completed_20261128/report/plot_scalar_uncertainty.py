"""Render saved paired-bootstrap results without running inference."""
from pathlib import Path
import csv
import math
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
with (ROOT / 'extended_evidence/paired_effects.csv').open(encoding='utf-8') as f:
    rows = {r['hypothesis']: r for r in csv.DictReader(f) if r['control'] == 'scalar'}
with (ROOT / 'evidence/paired_hypotheses.csv').open(encoding='utf-8') as f:
    paired = list(csv.DictReader(f))
assert len(paired) == 36
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, ax = plt.subplots(figsize=(3.35, 1.85), dpi=300)
for y, h, color in zip([2, 1, 0], ['H1', 'H2', 'H3'], ['#2464a9', '#c77025', '#795292']):
    r = rows[h]
    mean, lo, hi = [float(r[k]) for k in ['mean_delta', 'mean_delta_ci95_low', 'mean_delta_ci95_high']]
    assert int(r['n']) == 36 and lo < 0 < hi
    assert math.isclose(mean, statistics.mean(float(p[h])-float(p['scalar']) for p in paired), abs_tol=1e-12)
    ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt='o', color=color,
                markersize=5, capsize=4, linewidth=1.5)
ax.axvline(0, color='#555555', linewidth=1, linestyle='--', zorder=0)
ax.set_yticks([2, 1, 0], ['H1', 'H2', 'H3'])
ax.set_ylim(-0.45, 2.45)
ax.set_xlim(-1.75, 0.85)
ax.set_xticks([-1.5, -1, -0.5, 0, 0.5])
ax.set_xlabel('Mean change in normalized Chamfer error', fontsize=8)
ax.set_title('Compared with single-scalar steering', fontsize=9, pad=9)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.grid(axis='x', color='#e7e7e7', linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout(pad=0.7)
for ext in ['pdf', 'png']:
    fig.savefig(ROOT / 'figures' / ('scalar_uncertainty.' + ext), dpi=300)
plt.close(fig)
print('Verified all three plotted means against the 36 paired landmark records.')
