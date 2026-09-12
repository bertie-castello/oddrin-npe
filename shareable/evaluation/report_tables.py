#!/usr/bin/env python3
"""Recompute report tables from the isolated public data and archived forecasts.

Tables 4.1, 4.3, 5.2, 6.1 and A.1 are scored again from posterior predictive
samples. Table 6.2 averages individually scored spatial fits. Appendix A.2
uses archived spatial summaries and reaggregates all 18 nonlinear event-score reports. Historical timings and RNPE
retained dimensions are recorded measurements, not rerun timing estimates.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import torch
from oddrin_npe.core.data import (load_events, load_multi_impacts, multi_observed_vectors,
                                  multi_event_totals, observed_vectors)
from oddrin_npe.core.evaluation import crps_ensemble, threshold_weighted_crps
from oddrin_npe.core.repeated_splits import aggregate_archived

RESULTS = ROOT / 'results'
CORE = RESULTS / 'benchmarks/core_models_seed0/runs'
MODELS = [
    ('ABC-SMC', 'abc_smc__joint_reference', 18750000),
    ('Joint Gaussian', 'multivariate_gaussian__pooled_across_impacts__n245760__seed0',245760),
    ('Joint Student-t', 'multivariate_student_t__pooled_across_impacts__n524288__seed0',524288),
    ('Mortality Gaussian', 'univariate_gaussian__hierarchical_mortality__n61440__seed0',61440),
    ('Mortality Student-t', 'univariate_student_t__hierarchical_mortality__n61440__seed0',61440),
    ('Local Student-t', 'univariate_local_student_t__hierarchical_mortality__n61440__seed0',61440),
]
METRICS = ['Event-total CRPS','Polygon-equal CRPS','Event-equal polygon CRPS',
           'Event-total twCRPS@100','Polygon-equal twCRPS@100']


def save_table(frame, destination):
    """Write machine-readable numbers and a standalone booktabs table fragment."""
    frame.to_csv(destination.with_suffix('.csv'), index=False)
    def format_value(value):
        if isinstance(value, (float,np.floating)):
            return '' if not np.isfinite(value) else f'{value:.5f}'
        return str(value).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('&',r'\&').replace('%',r'\%')
    lines=[r'\begin{tabular}{'+('l'*len(frame.columns))+'}',r'\toprule',
           ' & '.join(map(format_value,frame.columns))+r' \\',r'\midrule']
    lines.extend(' & '.join(map(format_value,row))+r' \\' for row in frame.itertuples(index=False,name=None))
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    destination.with_suffix('.tex').write_text('\n'.join(lines)+'\n')


def load_predictions(path):
    value=torch.load(path,weights_only=False,map_location='cpu')
    return value['total_log'].numpy(), value['polygon_log'].numpy()


def mortality_scores(events, multi, total, poly):
    """Return point scores plus whole-event contributions for paired bootstrap."""
    yev,ypoly,pe,empty,train,_=[v.numpy() for v in observed_vectors(events)]
    ids=np.flatnonzero(~train); mask=(~train[pe])&~empty; evpoly=pe[mask]
    if total.ndim==3:
        mortality=multi_observed_vectors(multi)['impact_index'].numpy()==0
        total=total[:,:,0];poly=poly[:,mortality]
    et=crps_ensemble(yev[ids],total[:,ids]);pp=crps_ensemble(ypoly[mask],poly[:,mask])
    tt=threshold_weighted_crps(yev[ids],total[:,ids]);tp=threshold_weighted_crps(ypoly[mask],poly[:,mask])
    counts=np.array([(evpoly==e).sum() for e in ids])
    sums=np.array([pp[evpoly==e].sum() for e in ids]); tsums=np.array([tp[evpoly==e].sum() for e in ids])
    if np.any(counts==0):raise ValueError('Mortality test event has no scored polygons')
    values=np.array([et.mean(),pp.mean(),(sums/counts).mean(),tt.mean(),tp.mean()])
    return values, [et,sums,sums/counts,tt,tsums],counts


def paired(values_a, vectors_a, values_b, vectors_b, counts, indices):
    rows=[]
    for k,name in enumerate(METRICS[:3]):
        delta=vectors_a[k]-vectors_b[k]
        draws=(delta[indices].sum(1)/counts[indices].sum(1) if k==1 else delta[indices].mean(1))
        lo,hi=np.quantile(draws,[.025,.975])
        rows.append({'Metric':name,'Reference':values_b[k],'Candidate':values_a[k],
                     'Difference':values_a[k]-values_b[k],'Lower95':lo,'Upper95':hi})
    return pd.DataFrame(rows)


def all_impacts(events,multi,npe,abc,resamples,seed):
    obs=multi_observed_vectors(multi); yt,available=multi_event_totals(events,multi)
    yt=yt.numpy();available=available.numpy(); test=np.array([e.flag=='Test' for e in events])
    yp=obs['log_obs'].numpy();pe=obs['event_index'].numpy(); usable=obs['usable'].numpy(); impact=obs['impact_index'].numpy()
    records=[]
    for j,label in enumerate(['Mortality','Displacement','Building damage']):
        emask=test&available[:,j];pmask=test[pe]&usable&(impact==j)
        eids=np.flatnonzero(emask); pids=np.unique(pe[pmask]); union=np.union1d(eids,pids)
        counts=np.array([(pe[pmask]==e).sum() for e in union]); haspoly=counts>0;has_event=np.isin(union,eids)
        vectors=[];values=[]
        for totals,polygons in (abc,npe):
            es=crps_ensemble(yt[emask,j],totals[:,emask,j]);ps=crps_ensemble(yp[pmask],polygons[:,pmask])
            sums=np.array([ps[pe[pmask]==e].sum() for e in union]);means=np.divide(sums,counts,out=np.zeros_like(sums),where=haspoly)
            event_values=np.zeros(len(union));event_values[np.searchsorted(union,eids)]=es
            vectors.append([event_values,sums,means]);values.append([es.mean(),ps.mean(),means[haspoly].mean()])
        for k,name in enumerate(METRICS[:3]):
            delta=vectors[1][k]-vectors[0][k]
            denominator=(has_event if k==0 else counts if k==1 else haspoly)
            cohort=np.flatnonzero(denominator>0)
            idx=cohort[np.random.default_rng(seed).integers(0,len(cohort),size=(resamples,len(cohort)))]
            den=denominator[idx].sum(1); valid=den>0
            draws=delta[idx].sum(1)[valid]/den[valid]
            lo,hi=np.quantile(draws,[.025,.975])
            records.append({'Impact':label,'Metric':name,'ABC-SMC':values[0][k],'Gaussian NPE':values[1][k],
                            'Difference':values[1][k]-values[0][k],'Lower95':lo,'Upper95':hi,
                            'Events':len(eids),'Polygons':int(pmask.sum())})
    return pd.DataFrame(records)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'tables')
    parser.add_argument('--resamples',type=int,default=20000)
    parser.add_argument('--seed',type=int,default=20260827)
    args=parser.parse_args(argv)
    if args.resamples<1:parser.error('--resamples must be positive')
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    events=load_events();multi=load_multi_impacts(events)
    if len(events)!=170:raise ValueError('Expected 170 report events')
    saved={}; rows=[]
    for label,run,budget in MODELS:
        folder=(RESULTS/'benchmarks/local_student_t_seed0/runs' if label=='Local Student-t' else CORE)/run
        total,poly=load_predictions(folder/'predictive.pt')
        vals,vecs,counts=mortality_scores(events,multi,total,poly)
        saved[label]=(vals,vecs,counts)
        rows.append({'Model':label,'Simulations':budget,**dict(zip(METRICS,vals))})
    indices=np.random.default_rng(args.seed).integers(0,len(counts),size=(args.resamples,len(counts)))
    gauss=saved['Joint Gaussian'];abc=saved['ABC-SMC']
    t41=paired(gauss[0],gauss[1],abc[0],abc[1],counts,indices).rename(columns={'Reference':'ABC-SMC','Candidate':'Gaussian NPE'})
    save_table(t41,out/'table_4_1_mortality_crps')
    save_table(pd.DataFrame(rows),out/'table_6_1_error_distributions')
    # The same individual fit is used in the appendix, including observed-data availability masks.
    save_table(all_impacts(events,multi,load_predictions(CORE/MODELS[1][1]/'predictive.pt'),
        load_predictions(CORE/MODELS[0][1]/'predictive.pt'),args.resamples,args.seed),out/'table_a_1_all_impacts')
    # Re-evaluate the exact context-width and pooling ablations; budgets are per fit.
    ablations=[]
    for width in (32,64,128,192):
        total,poly=load_predictions(RESULTS/f'embedding_width/context_{width}/predictive.pt')
        vals,_,_=mortality_scores(events,multi,total,poly)
        ablations.append({'Comparison':'Context width','Simulator':'Gaussian','Encoder':f'Pooled, context {width}',
                          'Simulations':245760,METRICS[0]:vals[0],METRICS[1]:vals[1]})
    for family in ('gaussian','student_t'):
        for budget in (61440,245760):
            for encoding in ('pooled_across_impacts','per_impact'):
                run=f'multivariate_{family}__{encoding}__n{budget}__seed0'
                total,poly=load_predictions(CORE/run/'predictive.pt');vals,_,_=mortality_scores(events,multi,total,poly)
                ablations.append({'Comparison':'Impact pooling','Simulator':family,'Encoder':encoding,
                                  'Simulations':budget,METRICS[0]:vals[0],METRICS[1]:vals[1]})
    save_table(pd.DataFrame(ablations),out/'table_4_3_embedding_architecture')
    # GBI archived samples are already log(count+10), aligned to the public event/polygon order.
    gbi_dir=RESULTS/'robustness/gbi'
    total=pd.read_parquet(gbi_dir/'predictive_total_3000_standard_seed.parquet').to_numpy()
    poly=pd.read_parquet(gbi_dir/'predictive_poly_3000_standard_seed.parquet').to_numpy()
    vals,vecs,_=mortality_scores(events,multi,total,poly)
    t52=paired(vals,vecs,gauss[0],gauss[1],counts,indices).rename(columns={'Reference':'Gaussian NPE','Candidate':'GBI'})
    save_table(t52,out/'table_5_2_gbi_crps')
    # Each spatial row is one independently evaluated fit, not a pooled ensemble.
    spatial=pd.read_csv(RESULTS/'model_alterations/spatial_individual_scores.csv')
    score_columns=['event_crps','polygon_crps','polygon_crps_equal_event','event_twcrps','polygon_twcrps']
    if not spatial.groupby('model')['seed'].apply(lambda x:set(x)=={31,32,33}).all():
        raise ValueError('Spatial comparison requires all three fitted seeds per model')
    means=spatial.groupby('model')[score_columns].mean().reindex(['gaussian','reference','km_exp','km_matern32','km_matern32_nugget','twoscale_t']).reset_index()
    save_table(means,out/'table_6_2_spatial_kernels')
    spatial_summary=json.loads((RESULTS/'model_alterations/spatial_kernel_comparison.json').read_text())
    nonlinear=aggregate_archived(RESULTS/'model_alterations/nonlinear_repeated_splits')
    alteration_rows=[]
    for name in ('km_exp','km_matern32','km_matern32_nugget'):
        v=spatial_summary['variants'][name]['pooled_seed_averaged_event_bootstrap']['C']
        alteration_rows.append({'Model':name,'Metric':'Composite CRPS C','Difference':v['mean_difference'],
                               'Lower95':v['percentile_95_interval'][0],'Upper95':v['percentile_95_interval'][1],'Events':57,'Seeds':'31,32,33'})
    v=nonlinear['paired_event_bootstrap']['metrics']['C']
    alteration_rows.append({'Model':'Nonlinear MMI','Metric':'Composite CRPS C','Difference':v['mean_difference'],
                           'Lower95':v['percentile_95_interval'][0],'Upper95':v['percentile_95_interval'][1],'Events':170,'Seeds':'31,32,33'})
    for seed in (17,18,19):
        f=pd.read_csv(RESULTS/f'model_alterations/zero_deflation_seed{seed}.csv')
        r=f[(f.model!=f.reference)&(f.metric=='total_crps_overall')].iloc[0]
        alteration_rows.append({'Model':'Zero deflation','Metric':'Event-total CRPS','Difference':r.difference,
                               'Lower95':r.diff_ci_low,'Upper95':r.diff_ci_high,'Events':int(r.n_events),'Seeds':str(seed)})
    save_table(pd.DataFrame(alteration_rows),out/'table_a_2_model_alterations')
    # The nominal dimensions follow directly from the public observed-data layout.
    train=[e for e in events if e.flag=='Train']; n=len(train)
    nonempty=sum(int((~e.poly_empty).sum()) for e in train)
    metadata=json.loads((RESULTS/'robustness/rnpe_representations.json').read_text())
    rnpe=pd.DataFrame([{'Representation':name,'Nominal':nominal,'Retained':retained} for name,nominal,retained in
        [('Total and largest polygon',2*n,metadata['totals_and_maximum']),
         ('Total, polygon mean and maximum',3*n,metadata['totals_mean_maximum']),
         ('Event totals and polygons',n+nonempty,metadata['direct_counts'])]])
    save_table(rnpe,out/'table_5_1_rnpe_representations')
    benchmark=pd.read_csv(RESULTS/'comparison/core_model_benchmark_seed0.csv')
    training=float(benchmark.loc[benchmark.run_id==MODELS[1][1],'training_minutes'].iloc[0])
    timing=json.loads((RESULTS/'computational_cost.json').read_text())
    estimate=timing['extension_minutes']*245760/(timing['extension_final_rows']-timing['extension_initial_rows'])
    save_table(pd.DataFrame([
        {'Stage':'NPE bank generation','Minutes':estimate,'Evidence':'Estimate scaled from later CUDA bank extension; excludes initialisation'},
        {'Stage':'NPE training','Minutes':training,'Evidence':'Recorded seed-0 training loop, 350 epochs; hardware model not recorded'},
        {'Stage':'ABC-SMC fitting','Minutes':timing['abc_weeks']*7*24*60,'Evidence':'Published approximate runtime, 48 CPUs; different hardware'},
    ]),out/'table_4_2_computational_cost')
    manifest={'schema':'report-tables-v1','events':len(events),'training_events':n,'test_events':len(counts),
        'score_scale':'log(count+10)','tail_transform':'max(log(count+10)-log(110),0)',
        'bootstrap_resamples':args.resamples,'bootstrap_seed':args.seed,
        'nonlinear_archived_bootstrap':{'resamples':20000,'seed':26214101},'bootstrap_unit':'held-out event; all-impact tables resample the available event cohort for each estimand',
        'gbi_temperature':{'sum_event_cost':0.0316,'mean_event_cost':0.0316*n,'report_rounded':3.57},
        'spatial_aggregation':'arithmetic mean of separately scored seeds 31,32,33',
        'historical_evidence':['Table 4.2 records historical timings; no common-hardware speedup is inferred.',
            'Table 5.1 retained dimensions are archived fit/report metadata; nominal dimensions are recomputed.',
            'Table 6.2 and spatial A.2 use retained per-fit/paired experiment summaries; nonlinear A.2 averages all 18 event-score reports and recomputes the paired event bootstrap.'],
        'outputs':[p.name for p in sorted(out.glob('table_*.csv'))]}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Regenerated {len(manifest["outputs"])} tables in {out}')
    print(t41.to_string(index=False))
    print(t52.to_string(index=False))
    return manifest

if __name__=='__main__': main()
