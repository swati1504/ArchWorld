"""Build a portable, self-contained Point 3 results notebook from frozen evidence."""
from pathlib import Path
import hashlib
import json
import textwrap
import nbformat as nbf

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / 'report' / 'evidence'
FILES = ['paired_hypotheses.csv', 'comparison_summary.json', 'drive_provenance.json',
         'verified_statistics.json', 'team_split_overlap.json',
         'h3_study.json', 'h3_selection.json', 'h3_calibration.json',
         'h3_summary.json', 'h3_paired_results.csv', 'h3_environment.json']
for h in ['h1', 'h2']:
    FILES += [f'{h}_run_study.json', f'{h}_run_selection.json',
              f'{h}_run_calibration_scores.json', f'{h}_run_summary.json',
              f'{h}_report_paired_results.csv', f'{h}_run_execution_environment.json']
raw = {name: (EVIDENCE/name).read_bytes().decode('utf-8') for name in FILES}
manifest = {name: hashlib.sha256(text.encode('utf-8')).hexdigest() for name, text in raw.items()}
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))


def code(s, **metadata):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip(), metadata=metadata))


md(r'''
# AdaptiveAttend — Point 3 results analysis

**H1: layer-dependent strength · H2: view-dependent strength · H3: anchor-dependent strength**

Prepared **November 25, 2026**, from the completed, comparable results snapshot verified on November 24.
This notebook contains the data and saved outputs needed to explore **54 landmarks: 18 calibration and 36 confirmation**.

**Use:** open in Jupyter or upload this `.ipynb` to Colab, select a **CPU runtime**, and run all cells.
It needs only Python, NumPy, pandas, Matplotlib, and IPython. The delivered notebook already includes executed tables and plots.
The snapshot is embedded: no Drive mount, credentials, GPU, model downloads, or running experiment session is required.

The notebook covers calibration, overall performance, all **23 confirmation anchor labels**, separate H1/H2/H3 analyses,
individual landmarks, and sensitivity to individual cases. Section 10 lets you choose an anchor, method, and reference.

**Scope:** this recomputes analysis of saved numerical results. It does not rerun inference, ICP, mask review,
or the original prediction-buffer validation. The 36-landmark cohort is internal confirmation, not a full-benchmark test.
''')
code('''
import hashlib, io, json, math, platform, textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from IPython.display import display, Markdown

pd.set_option('display.max_rows', 60)
pd.set_option('display.max_columns', 16)
pd.set_option('display.precision', 5)
plt.rcParams.update({'figure.dpi': 120, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42})
METHODS = ['H1', 'H2', 'H3']
CONTROLS = ['scalar', 'baseline']
CONDITIONS = ['baseline', 'scalar', *METHODS]
LABELS = {'baseline': 'No intervention', 'scalar': 'Scalar eta=1000',
          'H1': 'H1: layer-dependent', 'H2': 'H2: view-dependent', 'H3': 'H3: anchor-dependent'}
FIGURES = {}
print(f'Python {platform.python_version()} | pandas {pd.__version__} | NumPy {np.__version__} | Matplotlib {matplotlib.__version__}')
''')
md('''
## 1. Embedded evidence and integrity checks

The next cell contains the original saved CSV/JSON evidence as text, with SHA-256 hashes of those packaged bytes.
It is collapsed for readability. No data is fetched from the network.

The checks confirm the 18/36 split, scene identities, executed anchor labels, matched scalar/baseline scores,
frozen selections, calibration hashes, source/environment records, and completed run counts.
''')
snapshot = json.dumps(raw, ensure_ascii=True, indent=2)
code('SNAPSHOT_TEXT = json.loads(r\'\'\''+snapshot+'\'\'\')\n'
     +'SNAPSHOT_SHA256 = '+repr(manifest)+'\n'
     +'''for name, text in SNAPSHOT_TEXT.items():
    assert hashlib.sha256(text.encode('utf-8')).hexdigest() == SNAPSHOT_SHA256[name], name

def load_json(name):
    return json.loads(SNAPSHOT_TEXT[name])

def load_csv(name):
    return pd.read_csv(io.StringIO(SNAPSHOT_TEXT[name]), float_precision='round_trip')

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()

print(f'Embedded evidence hashes verified: {len(SNAPSHOT_TEXT)} files.')''',
     jupyter={'source_hidden': True})
code('''
df = load_csv('paired_hypotheses.csv')
comparison = load_json('comparison_summary.json')
recorded = load_json('verified_statistics.json')
studies = {h: load_json('h3_study.json' if h == 'H3' else f'{h.lower()}_run_study.json') for h in METHODS}
selections = {h: load_json('h3_selection.json' if h == 'H3' else f'{h.lower()}_run_selection.json') for h in METHODS}
calibration = {h: load_json('h3_calibration.json' if h == 'H3' else f'{h.lower()}_run_calibration_scores.json') for h in METHODS}
plan = studies['H3']['plan']
plan_rows = pd.DataFrame(plan['rows'])
cal_scenes = set(plan_rows.loc[plan_rows['split'].eq('calibration'), 'scene'])
confirm_plan = plan_rows.loc[plan_rows['split'].eq('confirmation')].set_index('scene')
assert len(cal_scenes) == 18 and len(confirm_plan) == 36
assert len(df) == 36 and df['scene'].is_unique
assert set(df['scene']) == set(confirm_plan.index)
assert set(df['scene']).isdisjoint(cal_scenes)
assert set(plan_rows['scene']).isdisjoint(plan['heldout_ids'])
assert np.isfinite(df[CONDITIONS].to_numpy()).all()
assert comparison['status'] == 'complete_and_comparable'
for row in df.itertuples():
    assert row.anchor == confirm_plan.loc[row.scene, 'anchor']

completion = []
for h in METHODS:
    study, selection, scores = studies[h], selections[h], calibration[h]
    assert study['source_sha256'] == comparison['source_sha256']
    assert selection['plan_sha256'] == fingerprint(study['plan'])
    assert selection['calibration_scores_sha256'] == fingerprint(scores)
    assert selection['selection_uses_confirmation'] is False
    assert set(scores) == set(selection['calibration_scenes']) == cal_scenes
    summary = load_json('h3_summary.json' if h == 'H3' else f'{h.lower()}_run_summary.json')
    assert summary['status'] == 'complete' and summary['incomplete_landmarks'] == 0
    assert summary['confirmation_complete'] == 36
    own = load_csv('h3_paired_results.csv' if h == 'H3' else f'{h.lower()}_report_paired_results.csv').set_index('scene').loc[df['scene']]
    assert np.array_equal(own[['baseline','scalar']].to_numpy(), df[['baseline','scalar']].to_numpy())
    assert np.array_equal(own['structured'].to_numpy(), df[h].to_numpy())
    assert np.array_equal(own['num_views'].to_numpy(), df['num_views'].to_numpy())
    environment = load_json('h3_environment.json' if h == 'H3' else f'{h.lower()}_run_execution_environment.json')
    assert environment == load_json('h3_environment.json')
    completion.append({'Method': h, 'Calibration': 18, 'Confirmation': 36,
                       'Completed scene/condition jobs': summary['numeric_conditions_complete']})
completion = pd.DataFrame(completion).set_index('Method')
assert completion['Completed scene/condition jobs'].to_dict() == {'H1':198, 'H2':198, 'H3':129}
assert int(df['num_views'].sum()) == 1776
display(completion)
print('All saved-evidence checks passed. Total completed jobs: 525; repeated controls are included.')
''')
md(r'''
## 2. What was tested and how parameters were chosen

All methods modify activations in a frozen VGGT model, retaining the reference attention objective and accept/revert rule.

| Method | Strength rule | Calibration choice |
|---|---|---|
| Scalar | One coefficient for the scene | $eta=1000$ |
| H1 | Per-layer activation/gradient norm scaling | $alpha=0.02$ |
| H2 | Per-view anchor-visibility weights, normalized to preserve RMS coefficient | Base $eta=100$ |
| H3 | Anchor-category lookup with global-scalar fallback | $eta=100$ for column/statue; $1000$ otherwise |

Candidates were selected using only the 18 calibration landmarks. Confirmation scores never enter selection.
H2's selected base differs from the scalar control, so that comparison is not a pure equal-base view-weighting ablation.
''')
code('''
calibration_rows = []
for h in METHODS:
    means = pd.DataFrame.from_dict(calibration[h], orient='index').mean()
    assert means[['scalar_eta100','scalar_eta1000']].idxmin() == selections[h]['global_scalar']
    if h != 'H3':
        prefix = 'layer_' if h == 'H1' else 'view_'
        assert means[[x for x in means.index if x.startswith(prefix)]].idxmin() == selections[h][h]
    for candidate, mean in means.items():
        calibration_rows.append({'Study': h, 'Candidate': candidate, 'Mean calibration error': mean,
                                 'Chosen global scalar': candidate == selections[h]['global_scalar'],
                                 'Chosen structured setting': candidate == selections[h].get(h)})
calibration_table = pd.DataFrame(calibration_rows)
display(calibration_table)

h3_calibration_rows = []
for anchor in plan['supported_anchor_types']:
    members = plan_rows.loc[plan_rows['split'].eq('calibration') & plan_rows['anchor'].eq(anchor), 'scene']
    means = {c: np.mean([calibration['H3'][s][c] for s in members]) for c in ['scalar_eta100','scalar_eta1000']}
    selected = min(means, key=means.get)
    assert selected == selections['H3']['H3'][anchor]
    h3_calibration_rows.append({'Anchor': anchor, 'Calibration n': len(members),
        'Confirmation n': int(df['anchor'].eq(anchor).sum()),
        'Mean at eta=100': means['scalar_eta100'], 'Mean at eta=1000': means['scalar_eta1000'],
        'Frozen eta': int(selected.replace('scalar_eta',''))})
h3_calibration_table = pd.DataFrame(h3_calibration_rows)
display(h3_calibration_table)
''')
md(r'''
## 3. Overall confirmation results

The metric is whole-landmark normalized Chamfer error:
$C_s=1000\,\mathrm{Scale}_s\,\mathrm{CD}_s/\mathrm{Extent}_s$, using unsquared symmetric nearest-neighbor distances after alignment and filtering.
**Lower is better.** Landmarks have equal weight; images are not independent evaluation samples.

For a method $h$ and reference $r$, the paired difference is $C_{s,h}-C_{s,r}$.
Reported percentages are **ratios of cohort/group means**, not averages of landmark percentages.
''')
code('''
def paired_metrics(frame, method, reference):
    delta = frame[method].to_numpy() - frame[reference].to_numpy()
    return {'Mean difference': float(np.mean(delta)), 'Median difference': float(np.median(delta)),
            'Change in mean (%)': float(100*(frame[method].mean()/frame[reference].mean()-1)),
            'Wins': int((delta < 0).sum()), 'Ties': int((delta == 0).sum()), 'Losses': int((delta > 0).sum())}

overall = pd.DataFrame({'Condition': [LABELS[h] for h in CONDITIONS],
                        'Mean error': [df[h].mean() for h in CONDITIONS],
                        'Median error': [df[h].median() for h in CONDITIONS]})
for h in CONDITIONS:
    assert math.isclose(df[h].mean(), recorded['conditions'][h]['mean'], abs_tol=1e-12)
paired_rows = []
for h in METHODS:
    for ref in CONTROLS:
        result = paired_metrics(df, h, ref)
        saved = recorded['hypotheses'][h]['vs_scalar' if ref == 'scalar' else 'vs_baseline']
        assert math.isclose(result['Mean difference'], saved['mean'], abs_tol=1e-12)
        assert math.isclose(result['Median difference'], saved['median'], abs_tol=1e-12)
        for key in ['Wins', 'Ties', 'Losses']: assert result[key] == saved[key.lower()]
        paired_rows.append({'Method': h, 'Reference': LABELS[ref], **result})
paired_summary = pd.DataFrame(paired_rows)
display(overall)
display(paired_summary)
''')
md('''
**Reading the result:** H1 has the lowest mean among intervention policies and the lowest median overall.
H1 and H3 improve mean error relative to the calibrated scalar. H2 is nearly unchanged in mean.
**None of the three improves the full-cohort mean over no intervention.** A lower median or a majority of wins can coexist with a few large regressions.
''')
code('''
ordered = df.sort_values('H1_minus_scalar').reset_index(drop=True)
fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharex=True, sharey=True)
all_deltas = np.concatenate([(ordered[h]-ordered[ref]).to_numpy() for ref in CONTROLS for h in METHODS])
lo, hi = min(-1, all_deltas.min()-1), max(4, all_deltas.max()+4)
for row, ref in enumerate(CONTROLS):
    for col, h in enumerate(METHODS):
        ax = axes[row, col]
        delta = (ordered[h]-ordered[ref]).to_numpy(); x = np.arange(1,37)
        colors = np.where(delta < 0, '#197b82', np.where(delta > 0, '#b44d33', '#888888'))
        ax.axhline(0, color='#555555', linewidth=.8)
        ax.vlines(x, 0, delta, color=colors, linewidth=.9)
        ax.scatter(x, delta, c=colors, s=18)
        ax.axhline(delta.mean(), color='#23395b', linestyle='--', linewidth=1)
        v = paired_metrics(ordered, h, ref)
        ax.set_title(f'{h} vs {LABELS[ref]}', fontsize=10)
        ax.text(.03,.97, f"Mean {v['Mean difference']:+.3f} | W/T/L {v['Wins']}/{v['Ties']}/{v['Losses']}",
                transform=ax.transAxes, va='top', fontsize=8)
        ax.set_ylim(lo,hi); ax.set_xticks([1,12,24,36]); ax.grid(axis='y', alpha=.2)
        if col == 0: ax.set_ylabel('Method error minus reference')
        if row == 1: ax.set_xlabel('Landmark index (same order)')
fig.suptitle('Paired effects: all 36 landmarks, ordered by H1 minus scalar', fontsize=13)
fig.tight_layout(rect=[0,0,1,.95]); FIGURES['paired_effects_both_controls'] = fig
plt.show()
''')
md('''
## 4. Complete anchor breakdown

We group by the **executed anchor label**, keeping labels such as pillar/column and tower/bell tower distinct.
This does not verify the semantic accuracy of those labels or masks.

There are **23 confirmation labels**: six groups with multiple landmarks (19 landmarks total), and 17 singleton groups.
Every result below measures **whole-scene geometry**, not geometry localized to the anchor.
The analysis is post-hoc and descriptive; it does not select a new policy on confirmation data.
''')
code('''
anchor_counts = df.groupby('anchor', sort=True).size().sort_values(ascending=False, kind='stable')
anchor_order = sorted(anchor_counts.index, key=lambda a: (-int(anchor_counts[a]), a))
group_rows = []
for anchor in anchor_order:
    group = df[df['anchor'].eq(anchor)]
    for h in METHODS:
        for ref in CONTROLS:
            group_rows.append({'Anchor': anchor, 'n': len(group), 'Method': h, 'Reference': ref,
                               'Method mean': group[h].mean(), 'Reference mean': group[ref].mean(),
                               **paired_metrics(group,h,ref)})
anchor_long = pd.DataFrame(group_rows)
assert len(anchor_long) == 23*3*2
for h in METHODS:
    for ref in CONTROLS:
        part = anchor_long[anchor_long['Method'].eq(h) & anchor_long['Reference'].eq(ref)]
        assert math.isclose(np.average(part['Mean difference'], weights=part['n']),
                            paired_metrics(df,h,ref)['Mean difference'], abs_tol=1e-12)
anchor_percent = anchor_long.pivot(index='Anchor', columns=['Method','Reference'], values='Change in mean (%)').reindex(anchor_order)
anchor_percent.columns = [f'{h} vs {LABELS[ref]}' for h,ref in anchor_percent.columns]
anchor_percent.insert(0,'n',anchor_counts.reindex(anchor_order).astype(int))
display(anchor_percent)
print('Negative percentages mean lower error. n=1 rows describe one landmark only.')
''')
code('''
def anchor_heatmap(anchors, title):
    lookup = anchor_long.set_index(['Anchor','Method','Reference'])
    values = [np.array([[lookup.loc[(a,h,ref),'Change in mean (%)'] for h in METHODS] for a in anchors]) for ref in CONTROLS]
    limit = max(5, float(np.ceil(max(np.abs(v).max() for v in values)/5)*5))
    cmap = LinearSegmentedColormap.from_list('anchor_effect', ['#197b82','#f8f8f6','#b44d33'])
    height = max(3.7, .36*len(anchors)+1.8)
    fig, axes = plt.subplots(1,2,figsize=(11,height),sharey=True)
    for ax,val,ref in zip(axes, values, CONTROLS):
        im = ax.imshow(val, aspect='auto', cmap=cmap, norm=TwoSlopeNorm(0,-limit,limit))
        ax.set_title('Versus '+LABELS[ref], fontsize=11)
        ax.set_xticks(range(3),METHODS)
        ax.set_yticks(range(len(anchors)),[f'{a} (n={int(anchor_counts[a])})' for a in anchors])
        ax.tick_params(length=0)
        for spine in ax.spines.values(): spine.set_visible(False)
        for i in range(len(anchors)):
            for j in range(3):
                v = val[i,j]
                ax.text(j,i, '0.0%' if abs(v)<.05 else f'{v:+.1f}%', ha='center',va='center',
                        color='white' if abs(v)>.65*limit else '#172a35', fontsize=9)
    fig.suptitle(title+' — change in group mean error',fontsize=13)
    fig.tight_layout(rect=[0,.07,1,.94])
    cax = fig.add_axes([.35,.03,.5,.018]); cb=fig.colorbar(im,cax=cax,orientation='horizontal')
    cb.set_label('Negative = lower error; exploratory subgroup comparison', fontsize=9)
    return fig

repeated = [a for a in anchor_order if anchor_counts[a]>=2]
singletons = [a for a in anchor_order if anchor_counts[a]==1]
assert len(repeated)==6 and len(singletons)==17
FIGURES['repeated_anchor_groups'] = anchor_heatmap(repeated,'Groups with multiple landmarks')
plt.show()
''')
code('''
FIGURES['single_landmark_anchors'] = anchor_heatmap(singletons,'Single-landmark groups (individual cases only)')
plt.show()
''')
md('''
## 5. H1 — layer-dependent strength

H1 improves the scalar mean by **4.22%** and wins on **23/36** landmarks, but its mean is **1.55% worse than no intervention**.
The clearest repeated-group gain is **facade**: all three landmarks improve against both controls.
Window means also improve; arches, bridges, and pillars worsen in mean. The statue mean improves versus the scalar but remains worse than no intervention.

Large individual gains and regressions coexist. Place Jacques-Cartier (recorded label *minaret*) is the largest scalar-relative improvement;
Heian-jingū (*pagoda*) is the largest scalar-relative regression. These labels require semantic review before architectural interpretation.
''')
code('''
def method_detail(method):
    part = anchor_long[anchor_long['Method'].eq(method) & anchor_long['Anchor'].isin(repeated)].copy()
    part['W/T/L'] = part[['Wins','Ties','Losses']].astype(str).agg('/'.join,axis=1)
    display(part[['Anchor','n','Reference','Method mean','Reference mean','Change in mean (%)','W/T/L']])
    cases = df.copy()
    cases['Delta vs scalar'] = cases[method]-cases['scalar']
    cases['Delta vs no intervention'] = cases[method]-cases['baseline']
    gains = cases[cases['Delta vs scalar']<0].nsmallest(3,'Delta vs scalar').assign(Case='Largest scalar-relative gains')
    losses = cases[cases['Delta vs scalar']>0].nlargest(3,'Delta vs scalar').assign(Case='Largest scalar-relative regressions')
    display(pd.concat([gains,losses])[['Case','scene','anchor','baseline','scalar',method,'Delta vs scalar','Delta vs no intervention']])

method_detail('H1')
''')
md('''
## 6. H2 — view-dependent strength

The scalar-relative mean changes by only **+0.03%**, while **13 landmarks improve and 23 worsen**.
The mean is **6.05% worse than no intervention**. Aggregate similarity does not imply similar individual predictions.

Both pillar-labeled landmarks improve against both controls. Statues improve in mean, but only one improves versus the scalar.
All facade and window cases improve versus no intervention yet worsen versus the scalar. Arches and bridges worsen in mean against both controls.
Remember that H2 uses a calibrated base of 100 whereas the scalar uses 1000.
''')
code("method_detail('H2')")
md('''
## 7. H3 — anchor-dependent strength

H3 reduces the scalar mean by **2.41%**, entirely through **three changed predictions**:
two statues and one column landmark use eta=100. The other 33 reuse the scalar prediction at eta=1000.

The statue-group mean improves **19.86% versus the scalar** and **15.90% versus no intervention**;
both statues improve over no intervention, but only one improves over the scalar.
The column case improves **21.27% versus the scalar**, but only **0.82% versus no intervention**.
Any H3 benefit over no intervention in other groups is inherited scalar behavior, not an extra category-selection effect.
''')
code('''
h3_own = load_csv('h3_paired_results.csv')
same = h3_own['same_prediction_as_scalar'].astype(str).str.lower().eq('true')
fallback = df['H3_fallback'].astype(str).str.lower().eq('true')
assert int(same.sum())==33 and int(fallback.sum())==19
changed = df.loc[df['H3'].ne(df['scalar'])].copy()
assert len(changed)==3 and set(changed['anchor'])=={'statue','column'}
print('Supported-anchor landmarks: 17 | fallback: 19 | changed predictions: 3 | exact scalar reuses: 33')
method_detail('H3')

fig,ax=plt.subplots(figsize=(10,4.4)); x=np.arange(len(changed))
for offset,h,color in [(-.25,'baseline','#888888'),(0,'scalar','#d59c47'),(.25,'H3','#197b82')]:
    ax.bar(x+offset,changed[h],width=.24,label=LABELS[h],color=color)
ax.set_xticks(x,['\\n'.join(textwrap.wrap(s.replace('_',' '),22)) for s in changed['scene']])
ax.set_ylabel('Normalized Chamfer error'); ax.set_title('The three H3 predictions that differ from the scalar')
ax.legend(frameon=False); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
fig.tight_layout(); FIGURES['h3_changed_landmarks']=fig; plt.show()
''')
md('''
## 8. Sensitivity to individual landmarks

For each method/control pair, omit each of the 36 landmarks in turn and recompute the mean difference on the remaining 35.
**The policies remain fixed.** These ranges are descriptive, not confidence intervals, new tuned results, or replacements for the full-cohort means.
''')
code('''
sensitivity_rows=[]
for h in METHODS:
    for ref in CONTROLS:
        delta=(df[h]-df[ref]).to_numpy()
        leave_one_out=(delta.sum()-delta)/35
        sensitivity_rows.append({'Method':h,'Reference':LABELS[ref],
            'Full-cohort mean difference':delta.mean(), 'Min after one omission':leave_one_out.min(),
            'Max after one omission':leave_one_out.max(),
            'Always lower after one omission':bool((leave_one_out<0).all())})
sensitivity=pd.DataFrame(sensitivity_rows)
display(sensitivity)
print('H1 and H3 retain a negative scalar-relative mean after any single omission; H2 can change sign.')
print('Against no intervention, H1 can change sign, while H2 and H3 remain worse after every single omission.')
''')
md('''
## 9. What can we conclude?

- H1 provides the broadest improvement over the calibrated scalar; the facade subgroup is promising but has only three landmarks.
- H2 has useful cases (including both pillars) but no overall mean advantage over the scalar.
- H3 has a concentrated, mixed statue effect and one favorable column case; 33 predictions are unchanged from the scalar.
- None of the three beats no intervention on the overall mean. The tables include failures as well as improvements.
- Post-hoc groups are small, and the outcome is whole-scene error. These data do not establish a reliable rule such as “always use H1 for facades.”
- Semantic mask review, qualitative reconstruction inspection, repeated seeds, broader evaluation, and a matched oracle sweep remain outstanding.
- The separate 79-landmark pool was unused by this contribution. Fifteen of those IDs occur in earlier team development/test lists,
  so it cannot be described as untouched across the whole team.

The next cell is for exploration only. Choosing a method after looking at these confirmation scores does not constitute a newly validated selector.
''')
md('''
## 10. Explore an anchor

Change `ANCHOR`, `METHOD`, and `REFERENCE`, then rerun this cell. Use `ANCHOR = "ALL"` to inspect every landmark.
In Colab, this cell also exposes form fields. Exact anchor names are listed in Section 4.
''')
code('''
ANCHOR = "facade" #@param {type:"string"}
METHOD = "H1" #@param ["H1", "H2", "H3"]
REFERENCE = "scalar" #@param ["scalar", "baseline"]

if METHOD not in METHODS or REFERENCE not in CONTROLS:
    raise ValueError('Choose H1/H2/H3 and scalar/baseline.')
if ANCHOR != 'ALL' and ANCHOR not in anchor_order:
    raise ValueError('Unknown anchor. Choose ALL or one of: '+', '.join(anchor_order))
selected = df.copy() if ANCHOR == 'ALL' else df[df['anchor'].eq(ANCHOR)].copy()
selected['Paired difference']=selected[METHOD]-selected[REFERENCE]
selected['Landmark change (%)']=100*(selected[METHOD]/selected[REFERENCE]-1)
selected=selected.sort_values('Paired difference')
display(pd.DataFrame([{'Anchor':ANCHOR,'n':len(selected),'Method':METHOD,'Reference':LABELS[REFERENCE],
                       **paired_metrics(selected,METHOD,REFERENCE)}]))
display(selected[['scene','anchor','num_views','baseline','scalar',METHOD,'Paired difference','Landmark change (%)']])
fig,ax=plt.subplots(figsize=(10,max(2.6,.3*len(selected)+1)))
delta=selected['Paired difference']; y=np.arange(len(selected))
ax.barh(y,delta,color=np.where(delta<0,'#197b82',np.where(delta>0,'#b44d33','#888888')))
ax.set_yticks(y,[s.replace('_',' ') for s in selected['scene']]); ax.invert_yaxis()
ax.axvline(0,color='#555555',linewidth=.8); ax.set_xlabel('Method error minus reference error')
ax.set_title(f'{METHOD} vs {LABELS[REFERENCE]} | anchor: {ANCHOR} | n={len(selected)}')
fig.tight_layout(); plt.show()
''', cellView='form')
md('''
## 11. Export tables, plots, and evidence provenance

Running this cell writes a new `point3_analysis_exports` folder in the notebook's working directory.
It contains numerical tables and figures computed above. It does not modify any experiment results.
The evidence links identify the original saved comparison; this notebook remains usable offline.
''')
code('''
EXPORT_DIR=Path.cwd()/'point3_analysis_exports'; EXPORT_DIR.mkdir(exist_ok=True)
df.to_csv(EXPORT_DIR/'landmark_results.csv',index=False)
overall.to_csv(EXPORT_DIR/'overall_results.csv',index=False)
paired_summary.to_csv(EXPORT_DIR/'paired_results.csv',index=False)
anchor_long.to_csv(EXPORT_DIR/'anchor_comparisons.csv',index=False)
anchor_percent.to_csv(EXPORT_DIR/'anchor_percent_changes.csv')
calibration_table.to_csv(EXPORT_DIR/'calibration_means.csv',index=False)
h3_calibration_table.to_csv(EXPORT_DIR/'h3_anchor_selection.csv',index=False)
sensitivity.to_csv(EXPORT_DIR/'omission_sensitivity.csv',index=False)
for name,fig in FIGURES.items():
    fig.savefig(EXPORT_DIR/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(EXPORT_DIR/(name+'.pdf'),bbox_inches='tight')
(EXPORT_DIR/'evidence_sha256.json').write_text(json.dumps(SNAPSHOT_SHA256,indent=2)+'\\n',encoding='utf-8')
(EXPORT_DIR/'drive_provenance.json').write_text(SNAPSHOT_TEXT['drive_provenance.json'],encoding='utf-8')
display(pd.DataFrame(load_json('drive_provenance.json'))[['file','url','modified']])
print(f'Exported {len(list(EXPORT_DIR.iterdir()))} analysis files to: {EXPORT_DIR}')
print('Analysis complete. All frozen-cohort numerical checks passed.')
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
    'language_info': {'name':'python','version':'3.12'},
    'colab': {'name':'Point3_Results_Analysis.ipynb','provenance':[]},
    'point3': {'snapshot_verified_date':'2026-11-24','prepared_date':'2026-11-25',
               'scope':'Completed H1/H2/H3 results; embedded evidence; CPU-only analysis'}
})
nbf.validate(nb)
path=HERE/'Point3_Results_Analysis.ipynb'
nbf.write(nb,path)
print(json.dumps({'notebook':str(path),'cells':len(cells),'embedded_files':len(raw),'bytes':path.stat().st_size},indent=2))
