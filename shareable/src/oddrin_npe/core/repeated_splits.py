"""Event-paired scoring and aggregation for the reported nonlinear-MMI study.

C is the mean of event-total and event-equal polygon CRPS. T is the same
combination after the log(110) tail transform. Z combines zero-count Brier
scores. S=C+T+0.25*Z. These definitions match the original repeated-split study.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .evaluation import crps_ensemble

METRICS = ('C', 'S', 'T', 'Z', 'zero_fraction_crps')
MODEL_SEEDS = (31, 32, 33)
AGGREGATE_BOOTSTRAP_SEED = 26214101


def load_plan(path, events=None):
    plan = json.loads(Path(path).read_text())
    ids = plan['event_ids']
    if len(ids) != len(set(ids)):
        raise ValueError('Repeated-split plan has duplicate event IDs')
    for repeat in plan['repeats']:
        assignment = repeat['assignment']
        if len(assignment) != len(ids) or not set(assignment) <= set(range(plan['n_folds'])):
            raise ValueError('Repeated-split assignment does not match the event design')
    if events is not None and [e.event_id for e in events] != ids:
        raise ValueError('Event order differs from the saved repeated-split plan')
    return plan


def event_scores(events, total_log, polygon_log, heldout):
    """Score the held-out counts using exact log(count+10), one value per event."""
    total_log = np.asarray(total_log)
    polygon_log = np.asarray(polygon_log)
    if total_log.ndim != 2 or total_log.shape[1] != len(events):
        raise ValueError('Total forecast dimensions do not match the event design')
    if polygon_log.shape != (len(total_log),sum(e.n_poly for e in events)):
        raise ValueError('Polygon forecast dimensions do not match the event design')
    if len(total_log) < 2 or not np.isfinite(total_log).all() or not np.isfinite(polygon_log).all():
        raise ValueError('At least two finite predictive draws are required')
    total = np.maximum(np.rint(np.exp(total_log.astype(np.float64))-10),0)
    polygon = np.maximum(np.rint(np.exp(polygon_log.astype(np.float64))-10),0)
    offsets = np.concatenate(([0],np.cumsum([e.n_poly for e in events])))
    result = {name:[] for name in METRICS}
    threshold = np.log(110.)
    for index in heldout:
        event = events[int(index)]
        keep = ~event.poly_empty.numpy()
        if not keep.any():raise ValueError('Scored event has no nonempty mortality polygon')
        observed_total = float(event.total_mort)
        observed_poly = event.poly_obs.numpy()[keep].astype(np.float64)
        if observed_total < 0 or not np.isfinite(observed_total) or not np.isfinite(observed_poly).all() or (observed_poly<0).any():
            raise ValueError('Invalid held-out observations')
        pred_total = total[:,index:index+1]
        pred_poly = polygon[:,offsets[index]:offsets[index+1]][:,keep]
        y_total=np.log(np.array([observed_total])+10);y_poly=np.log(observed_poly+10)
        p_total=np.log(pred_total+10);p_poly=np.log(pred_poly+10)
        c=.5*(crps_ensemble(y_total,p_total)[0]+crps_ensemble(y_poly,p_poly).mean())
        t=.5*(crps_ensemble(np.maximum(y_total,threshold),np.maximum(p_total,threshold))[0]
              +crps_ensemble(np.maximum(y_poly,threshold),np.maximum(p_poly,threshold)).mean())
        z=.5*((float((pred_total==0).mean())-(observed_total==0))**2
              +np.square((pred_poly==0).mean(0)-(observed_poly==0)).mean())
        zero=crps_ensemble(np.array([(observed_poly==0).mean()]),(pred_poly==0).mean(1)[:,None])[0]
        for name,value in zip(METRICS,(c,c+t+.25*z,t,z,zero)):
            result[name].append(float(value))
    return {key:np.asarray(value) for key,value in result.items()}


def paired_bootstrap(comparison, *, seed=AGGREGATE_BOOTSTRAP_SEED, resamples=20000):
    if resamples < 1:raise ValueError('Bootstrap resamples must be positive')
    n=len(comparison['candidate']['C'])
    index=np.random.default_rng(seed).integers(0,n,size=(resamples,n))
    metrics={}
    for key,candidate in comparison['candidate'].items():
        candidate=np.asarray(candidate,dtype=float);reference=np.asarray(comparison['reference'][key],dtype=float)
        delta=candidate-reference;finite=np.isfinite(delta)
        chosen=finite[index];denominator=chosen.sum(1)
        if (denominator==0).any():raise ValueError(f'Bootstrap has no eligible {key} observations')
        draws=np.where(chosen,delta[index],0).sum(1)/denominator
        metrics[key]={'candidate_mean':float(np.nanmean(candidate)),'reference_mean':float(np.nanmean(reference)),
            'mean_difference':float(np.nanmean(delta)),'upper_90':float(np.quantile(draws,.90)),
            'upper_95':float(np.quantile(draws,.95)),
            'percentile_95_interval':np.quantile(draws,[.025,.975]).tolist(),'n_events':int(finite.sum())}
    return {'seed':seed,'replicates':resamples,'resampling_unit':'whole event after averaging model seeds and repeats',
            'same_event_indices_for_all_metrics':True,'metrics':metrics}


def aggregate_reports(reports, plan, *, repeats=None, folds=None, seeds=None,
                      resamples=20000, seed=AGGREGATE_BOOTSTRAP_SEED, allow_partial=False):
    """Average fitted seeds and repeats before the paired event bootstrap."""
    repeats=list(range(len(plan['repeats']))) if repeats is None else list(repeats)
    folds=list(range(plan['n_folds'])) if folds is None else list(folds)
    seeds=list(plan['model_seeds']) if seeds is None else list(seeds)
    expected={(r,f,s) for r in repeats for f in folds for s in seeds}
    cells={(int(r['repeat']),int(r['fold']),int(r['model_seed'])):r for r in reports}
    if set(cells)!=expected or len(cells)!=len(reports):
        raise ValueError('Aggregate requires exactly one score report for every requested repeat/fold/seed cell')
    ids=plan['event_ids'];n=len(ids)
    available={key:{role:np.full((len(repeats),len(seeds),n),np.nan) for role in ('candidate','reference')}
               for key in METRICS}
    filled=np.zeros((len(repeats),len(seeds),n),dtype=bool)
    for (repeat,fold,model_seed),report in cells.items():
        ri=repeats.index(repeat);si=seeds.index(model_seed)
        assignment=plan['repeats'][repeat]['assignment']
        for row in report['event_score_rows']:
            position=int(row['global_event_index'])
            if position<0 or position>=n or ids[position]!=int(row['event_id']) or assignment[position]!=fold:
                raise ValueError('Score row does not belong to its planned event/fold')
            if filled[ri,si,position]:raise ValueError('Duplicate event score within repeat and model seed')
            filled[ri,si,position]=True
            for metric in METRICS:
                for role in ('candidate','reference'):
                    value=float(row[f'{role}_{metric}'])
                    if not np.isfinite(value):raise ValueError('Nonfinite primary event score')
                    available[metric][role][ri,si,position]=value
    if not allow_partial and not filled.all():raise ValueError('Full aggregation requires every event in every repeat and model seed')
    active=filled.any(axis=(0,1))
    if not active.any():raise ValueError('No event scores to aggregate')
    comparison={role:{} for role in ('candidate','reference')}
    for metric in METRICS:
        for role in comparison:
            values=available[metric][role][:,:,active]
            comparison[role][metric]=np.nansum(values,axis=(0,1))/np.isfinite(values).sum(axis=(0,1))
    bootstrap=paired_bootstrap(comparison,seed=seed,resamples=resamples)
    fold_summary=[]
    for repeat in repeats:
        for fold in folds:
            row={'repeat':repeat,'fold':fold}
            selected=[v for (r,f,_),report in cells.items() if r==repeat and f==fold for v in report['event_score_rows']]
            row['n_events']=len(selected)//len(seeds)
            for metric in METRICS:
                for role in comparison:row[f'{role}_{metric}']=float(np.mean([v[f'{role}_{metric}'] for v in selected]))
                row[f'delta_{metric}']=row[f'candidate_{metric}']-row[f'reference_{metric}']
            fold_summary.append(row)
    return {'schema':'nonlinear-repeated-splits-aggregate-v1','paired_event_bootstrap':bootstrap,
            'fold_summary':fold_summary,'score_cells':len(cells),'n_events':int(active.sum()),
            'model_seeds':seeds,'repeats':repeats,'folds':folds,'partial':not filled.all(),
            'aggregation':'Average model seeds and repeats for each event, then resample events.',
            'scope':'Mortality-only nonlinear MMI versus the same Student-t baseline; no held-out outcomes used for fitting.'}


def aggregate_archived(directory, *, resamples=20000, seed=AGGREGATE_BOOTSTRAP_SEED):
    directory=Path(directory);plan=load_plan(directory/'split_assignments.json')
    reports=[json.loads(p.read_text()) for p in sorted((directory/'scores').glob('*.json'))]
    return aggregate_reports(reports,plan,resamples=resamples,seed=seed)
