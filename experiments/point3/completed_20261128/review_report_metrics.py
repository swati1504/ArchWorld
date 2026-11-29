from pathlib import Path
import csv, json, hashlib
import numpy as np

pkg=Path(__file__).resolve().parent
source=pkg/'provenance/review_inputs/drift_variants.csv'
with source.open(encoding='utf-8') as f:
    rows=list(csv.DictReader(f))
for r in rows:
    for k in r:
        if k not in ('scene','split'): r[k]=float(r[k])
dev=[r for r in rows if r['split']=='dev']
test=[r for r in rows if r['split']=='test']
assert len(dev)==39 and len(test)==40
base=np.array([r['cd_1000'] for r in test])
oracle=np.array([min(r['cd_1000'],r['cd_5000']) for r in test])
result={}
for stat in ['median','p75','p90','view_max','view_p75','frac05','frac10']:
    taus=sorted({0.,np.inf}|{r[stat] for r in dev})
    def cd(r,t): return r['cd_5000'] if r[stat]<=t else r['cd_1000']
    def regret(r,t): return cd(r,t)/min(r['cd_1000'],r['cd_5000'])
    chosen=[min(taus,key=lambda t:(np.mean([regret(o,t) for j,o in enumerate(dev) if i!=j]),t)) for i in range(len(dev))]
    tau=float(np.median(chosen))
    pred=np.array([cd(r,tau) for r in test])
    delta=pred/base-1
    bad=[r for r in test if r['cd_5000']>1.2*r['cd_1000']]
    devbad=[r for r in dev if r['cd_5000']>1.2*r['cd_1000']]
    result[stat]={'threshold':tau,'dev_loo_regret':float(np.mean([regret(r,t) for r,t in zip(dev,chosen)])),
      'test_mean_cd':float(pred.mean()),'test_mean_regret':float(np.mean(pred/oracle)),
      'test_wtl':[int(np.sum(delta < -1e-12)),int(np.sum(abs(delta)<=1e-12)),int(np.sum(delta>1e-12))],
      'test_failures_caught':sum(r[stat]>tau for r in bad),'test_failures':len(bad),
      'dev_failures_caught':sum(r[stat]>tau for r in devbad),'dev_failures':len(devbad)}
assert result['median']['test_wtl']==[4,33,3]
assert result['median']['test_failures_caught']==5
assert result['p75']['dev_loo_regret'] < result['median']['dev_loo_regret']
assert all(v['dev_failures_caught']==7 for v in result.values())
assert [result[k]['test_failures_caught'] for k in ['p90','frac05','frac10']]==[6,6,6]
report={'source':'swati/results_drift_variants.csv','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
 'dev_n':39,'test_n':40,'test_scalar_mean_cd':float(base.mean()),'test_oracle_mean_cd':float(oracle.mean()),
 'frozen_mean_increase_percent':float(100*(result['median']['test_mean_cd']/base.mean()-1)),
 'two_choice_oracle_reduction_percent':float(100*(1-oracle.mean()/base.mean())),
 'drift_summaries':result}
with (pkg/'provenance/review_inputs/test_picks.csv').open(encoding='utf-8') as handle:
    picks=list(csv.DictReader(handle))
thresholds=[0.]+[float(r['drift']) for r in picks]+[float('inf')]
best=min((float(np.mean([float(r['cd_5000'] if float(r['drift'])<=t else r['cd_1000']) for r in picks])),t) for t in thresholds)
report['hindsight_median_threshold']={'threshold':best[1],'mean_cd':best[0],'reduction_percent':100*(1-best[0]/base.mean()),'uses_test_outcomes':True}
report['tail_mean_change_percent']={k:100*(v['test_mean_cd']/base.mean()-1) for k,v in result.items()}
import argparse
parser=argparse.ArgumentParser(description='Recompute the final report drift-summary audit from saved scores, with no model inference.')
parser.add_argument('--output',type=Path)
args=parser.parse_args()
if args.output:args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
