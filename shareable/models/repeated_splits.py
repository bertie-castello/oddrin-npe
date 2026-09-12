#!/usr/bin/env python3
"""Train and compare nonlinear MMI with Student-t on the reported repeated folds.

`run` trains both arms, persists all requested forecasts, then scores held-out
outcomes and averages fitted seeds/repeats before event-cluster bootstrap.
`aggregate` rebuilds the published nonlinear comparison from the 18 bundled
individual score reports, without training.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from oddrin_npe.core.config import PROJECT_ROOT
from oddrin_npe.core.data import load_events
from oddrin_npe.core.repeated_splits import (
    METRICS, aggregate_archived, aggregate_reports, event_scores, load_plan, paired_bootstrap,
)
from oddrin_npe.workflows.training import fit_model, specification

ARCHIVE=PROJECT_ROOT/'results/model_alterations/nonlinear_repeated_splits'
ARMS={'reference':'univariate_student_t','candidate':'nonlinear_mmi'}


def write_json(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def make_bank(model_id,events,path,args,seed):
    """Banks are shared across fitted seeds within a fold, with its frozen basis."""
    if path.is_file():return torch.load(path,weights_only=True,map_location='cpu')
    simulator,prior,_,_=specification(model_id,events,None,args.sim_device)
    torch.manual_seed(seed)
    theta=prior.sample(args.simulations)
    parts=[]
    for first in range(0,len(theta),args.simulation_batch):
        parts.append(simulator.simulate(theta[first:first+args.simulation_batch],subset='All',seed=seed+first+1000))
    bank={'theta':theta,**{key:torch.cat([p[key] for p in parts]) for key in ('total','poly')}}
    if not all(torch.isfinite(value).all() for value in bank.values()):raise RuntimeError('Nonfinite simulation bank')
    path.parent.mkdir(parents=True,exist_ok=True);torch.save(bank,path)
    return bank


def run(args):
    events=load_events();plan=load_plan(args.plan,events)
    if args.smoke:
        args.repeats=[0];args.folds=[0];args.seeds=[31]
        args.simulations=64;args.epochs=2;args.patience=2
        args.posterior_draws=16;args.predictive_draws=8;args.batch_size=16;args.simulation_batch=16
        args.resamples=200
    for values,allowed,label in [(args.repeats,range(len(plan['repeats'])),'repeat'),
                                  (args.folds,range(plan['n_folds']),'fold')]:
        if not values or len(set(values))!=len(values) or not set(values)<=set(allowed):raise ValueError(f'Invalid {label} selection')
    if not args.seeds or len(set(args.seeds))!=len(args.seeds):raise ValueError('Model seeds must be unique')
    if args.simulations<20 or args.predictive_draws<2 or args.posterior_draws<args.predictive_draws:
        raise ValueError('Need >=20 simulations and posterior draws >= predictive draws >=2')
    output=args.output or PROJECT_ROOT/'results/runs'/('nonlinear_repeated_splits_smoke' if args.smoke else 'nonlinear_repeated_splits')
    configuration={'schema':'nonlinear-repeated-splits-run-v1','plan_sha256':digest(args.plan),
        'repeats':args.repeats,'folds':args.folds,'seeds':args.seeds,'simulations_per_fit':args.simulations,
        'epochs':args.epochs,'patience':args.patience,'posterior_draws':args.posterior_draws,
        'predictive_draws':args.predictive_draws,'batch_size':args.batch_size,'simulation_batch':args.simulation_batch,
        'device':args.device,'sim_device':args.sim_device,'smoke':args.smoke,
        'source_sha256':{name:digest(path) for name,path in {
            'models/repeated_splits.py':Path(__file__),
            'core/repeated_splits.py':Path(__file__).resolve().parents[1]/'src/oddrin_npe/core/repeated_splits.py',
            'workflows/training.py':Path(__file__).resolve().parents[1]/'src/oddrin_npe/workflows/training.py',
            'modifications/nonlinear_mmi.py':Path(__file__).resolve().parents[1]/'src/oddrin_npe/modifications/nonlinear_mmi.py',
        }.items()},
        'forecast_protocol':'Held-out numeric outcomes replaced with zero placeholders during fitting; predictions persisted before real held-out scoring.',
        'basis_protocol':'Nonlinear MMI basis frozen from each fold training design; its bank reused only within that fold.',
        'scope':'Fresh fitted reproduction; stochastic fits need not equal the historical checkpoint samples.'}
    config_path=output/'experiment.json'
    if config_path.exists() and json.loads(config_path.read_text())!=configuration:
        raise ValueError('Output contains a different experiment; select a new --output directory')
    write_json(config_path,configuration)
    cells=[]
    # Forecast stage: no actual held-out outcomes are passed to fit_model.
    for repeat in args.repeats:
        assignment=np.asarray(plan['repeats'][repeat]['assignment'])
        for fold in args.folds:
            selected=np.arange(len(events))
            if args.smoke:
                fit=sorted(np.flatnonzero(assignment!=fold),key=lambda i:events[i].n_cells)[:3]
                test=sorted(np.flatnonzero(assignment==fold),key=lambda i:events[i].n_cells)[:2]
                selected=np.asarray(sorted(fit+test))
            redacted=copy.deepcopy([events[int(i)] for i in selected])
            for index,event in zip(selected,redacted):
                event.flag='Test' if assignment[index]==fold else 'Train'
                if event.flag=='Test':event.total_mort=0.;event.poly_obs=torch.zeros_like(event.poly_obs)
            for role,model_id in ARMS.items():
                bank_path=output/f'banks/repeat{repeat}_fold{fold}/{model_id}.pt'
                bank=make_bank(model_id,redacted,bank_path,args,27100000+repeat*100000+fold*10000+(1000 if role=='candidate' else 0))
                for seed in args.seeds:
                    directory=output/f'fits/repeat{repeat}_fold{fold}_seed{seed}/{role}'
                    forecast=directory/'predictive.pt'
                    if not forecast.exists():
                        print(f'Fitting {role}: repeat {repeat}, fold {fold}, seed {seed}',flush=True)
                        fit_model(model_id,redacted,None,directory,simulations=args.simulations,epochs=args.epochs,
                            patience=args.patience,batch_size=args.batch_size,sim_batch=args.simulation_batch,
                            posterior_draws=args.posterior_draws,predictive_draws=args.predictive_draws,seed=seed,
                            device=args.device,sim_device=args.sim_device,context_dim=16 if args.smoke else 128,
                            bank=bank,smoke=args.smoke,evaluate=False)
                    payload=torch.load(forecast,weights_only=False,map_location='cpu')
                    if payload['metadata']['event_ids']!=[events[int(i)].event_id for i in selected]:
                        raise ValueError('Saved forecast has a different event design')
                    if not json.loads((directory/'metrics.json').read_text()).get('evaluation_skipped'):
                        raise ValueError('Forecast does not record the held-out-label firewall')
                del bank
            for seed in args.seeds:cells.append((repeat,fold,seed,selected.tolist()))
    # Persist the closure before reading actual held-out outcome values for any score.
    forecast_files=[output/f'fits/repeat{r}_fold{f}_seed{s}/{role}/predictive.pt'
                    for r,f,s,_ in cells for role in ARMS]
    write_json(output/'forecasts_complete.json',{'fits':len(forecast_files),
        'files':{str(path.relative_to(output)):digest(path) for path in forecast_files},
        'heldout_outcomes_scored':False})
    reports=[]
    for repeat,fold,seed,selected in cells:
        actual=[events[i] for i in selected]
        assignment=plan['repeats'][repeat]['assignment']
        heldout=np.asarray([j for j,i in enumerate(selected) if assignment[i]==fold])
        comparison={}
        for role in ARMS:
            p=output/f'fits/repeat{repeat}_fold{fold}_seed{seed}/{role}/predictive.pt'
            forecast=torch.load(p,weights_only=False,map_location='cpu')
            comparison[role]=event_scores(actual,forecast['total_log'].numpy(),forecast['polygon_log'].numpy(),heldout)
        rows=[]
        for local,index in enumerate(heldout):
            global_index=selected[int(index)]
            row={'global_event_index':global_index,'event_id':events[global_index].event_id}
            for metric in METRICS:
                for role in ARMS:row[f'{role}_{metric}']=float(comparison[role][metric][local])
                row[f'delta_{metric}']=row[f'candidate_{metric}']-row[f'reference_{metric}']
            rows.append(row)
        report={'schema':'nonlinear-repeated-splits-score-v1','repeat':repeat,'fold':fold,'model_seed':seed,
            'event_score_rows':rows,'forecasts_persisted_before_scoring':True,
            'paired_event_bootstrap':paired_bootstrap(comparison,resamples=args.resamples,
                                                     seed=30950000+repeat*10000+fold*1000+seed)}
        write_json(output/f'scores/repeat{repeat}_fold{fold}_seed{seed}.json',report);reports.append(report)
    partial=args.smoke or len(args.repeats)!=len(plan['repeats']) or len(args.folds)!=plan['n_folds']
    result=aggregate_reports(reports,plan,repeats=args.repeats,folds=args.folds,seeds=args.seeds,
                             resamples=args.resamples,allow_partial=partial)
    result['smoke']=args.smoke
    write_json(output/'aggregate.json',result)
    c=result['paired_event_bootstrap']['metrics']['C']
    print(f"Completed {len(cells)} paired cells; delta C={c['mean_difference']:.6f}; {output}")
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','aggregate'])
    parser.add_argument('--plan',type=Path,default=ARCHIVE/'split_assignments.json')
    parser.add_argument('--archive',type=Path,default=ARCHIVE)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--repeats',type=int,nargs='+',default=[0,1])
    parser.add_argument('--folds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--seeds',type=int,nargs='+',default=[31,32,33])
    parser.add_argument('--simulations',type=int,default=61440)
    parser.add_argument('--epochs',type=int,default=300)
    parser.add_argument('--patience',type=int,default=20)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--simulation-batch',type=int,default=128)
    parser.add_argument('--posterior-draws',type=int,default=4096)
    parser.add_argument('--predictive-draws',type=int,default=4096)
    parser.add_argument('--resamples',type=int,default=20000)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--sim-device',default='cpu')
    parser.add_argument('--smoke',action='store_true',help='One fold/seed pair, both models, five smallest real events, 64 simulations and two epochs')
    args=parser.parse_args(argv);torch.set_num_threads(2)
    if args.command=='aggregate':
        result=aggregate_archived(args.archive,resamples=args.resamples)
        output=args.output or PROJECT_ROOT/'tables/nonlinear_repeated_splits.json'
        write_json(output,result);print(f'Reaggregated {result["score_cells"]} original score cells into {output}');return result
    return run(args)

if __name__=='__main__':main()
