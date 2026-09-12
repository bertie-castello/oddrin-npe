#!/usr/bin/env python3
"""Train, sample and evaluate a core model or a report model alteration."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import torch
from oddrin_npe.core.config import PROJECT_ROOT
from oddrin_npe.core.data import load_events_cached, load_multi_impacts_cached
from oddrin_npe.simulation.bank import load as load_bank
from oddrin_npe.workflows.training import MODEL_IDS, fit_model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODEL_IDS)
    p.add_argument('--output',type=Path)
    p.add_argument('--simulations',type=int)
    p.add_argument('--epochs',type=int,default=600)
    p.add_argument('--patience',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--simulation-batch',type=int,default=128)
    p.add_argument('--posterior-draws',type=int,default=2000)
    p.add_argument('--predictive-draws',type=int,default=1000)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cpu')
    p.add_argument('--sim-device',default='cpu')
    p.add_argument('--context-dim',type=int,default=128)
    p.add_argument('--encoder',choices=['pooled_across_impacts','per_impact'],default='pooled_across_impacts')
    p.add_argument('--bank',type=Path,help='Optional compatible simulation-bank directory')
    p.add_argument('--smoke',action='store_true',help='Train on 64 simulations of five smallest real events for two epochs')
    args=p.parse_args()
    torch.set_num_threads(2)
    events=load_events_cached()
    multi=load_multi_impacts_cached(events) if args.model.startswith('multivariate') else None
    if args.smoke:
        selected={e.event_id for flag,n in [('Train',3),('Test',2)]
                  for e in sorted([e for e in events if e.flag==flag],key=lambda e:e.n_cells)[:n]}
        if args.model == 'zero_deflation':
            eligible=[e for e in events if e.flag=='Train' and int((~e.poly_empty).sum())>=2]
            if not eligible:p.error('zero deflation requires a training event with multiple nonempty polygons')
            selected.add(min(eligible,key=lambda e:e.n_cells).event_id)
        if multi is not None:multi=[m for e,m in zip(events,multi) if e.event_id in selected]
        events=[e for e in events if e.event_id in selected]
        if args.bank:p.error('--smoke builds its own bank on the reduced event design')
    n=args.simulations or (64 if args.smoke else 524288 if args.model=='multivariate_student_t' else
                           245760 if args.model=='multivariate_gaussian' else 61440)
    if args.bank and (args.bank/'bank.json').exists():
        bank_meta=json.loads((args.bank/'bank.json').read_text())
        if bank_meta.get('model') != args.model:
            p.error(f"bank was generated for {bank_meta.get('model')}, not {args.model}")
        if bank_meta.get('event_ids') != [e.event_id for e in events]:
            p.error('bank event ordering differs from the loaded data')
    output=args.output or PROJECT_ROOT/'results'/'runs'/(args.model+('_smoke' if args.smoke else '')+f'_seed{args.seed}')
    if (output/'metrics.json').exists():
        p.error(f'{output} already contains a completed run; choose a new --output')
    result=fit_model(args.model,events,multi,output,simulations=n,
        epochs=2 if args.smoke else args.epochs,patience=args.patience,batch_size=args.batch_size,
        sim_batch=args.simulation_batch,posterior_draws=16 if args.smoke else args.posterior_draws,
        predictive_draws=8 if args.smoke else args.predictive_draws,seed=args.seed,
        device=args.device,sim_device=args.sim_device,context_dim=16 if args.smoke else args.context_dim,
        encoder=args.encoder,bank=load_bank(n,bank_dir=args.bank) if args.bank else None,smoke=args.smoke)
    print(f"Completed {args.model}; held-out mortality event CRPS={result['mortality_event_crps']:.5f}; {output}")

if __name__=='__main__':main()
