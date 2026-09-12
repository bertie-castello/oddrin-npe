#!/usr/bin/env python3
"""Build a reusable simulation bank for any trainable report model."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from oddrin_npe.core.config import CACHE_DIR
from oddrin_npe.core.data import load_events_cached,load_multi_impacts_cached
from oddrin_npe.simulation.bank import build,CHUNK
from oddrin_npe.workflows.training import MODEL_IDS,specification


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=MODEL_IDS)
    p.add_argument('--simulations',type=int,default=61440)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--device',default='cpu')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.simulations<1 or args.batch_size<1:p.error('simulation and batch counts must be positive')
    torch.set_num_threads(2)
    output=args.output or CACHE_DIR/('simbank' if args.model=='univariate_gaussian' else args.model)
    output.mkdir(parents=True,exist_ok=True)
    events=load_events_cached()
    multi=load_multi_impacts_cached(events) if args.model.startswith('multivariate') else None
    simulator,prior,_,_=specification(args.model,events,multi,args.device)
    manifest=dict(model=args.model,event_ids=[e.event_id for e in events],device=args.device,seed=args.seed,chunk_size=CHUNK)
    path=output/'bank.json'
    chunks=sorted(output.glob('chunk_*.pt'))
    if [f.name for f in chunks]!=[f'chunk_{i:04d}.pt' for i in range(len(chunks))]:
        p.error('existing bank has missing or noncontiguous chunks')
    if chunks and not path.exists():p.error('existing bank has no model metadata; choose a new output')
    if path.exists() and json.loads(path.read_text())!=manifest:p.error('bank metadata differs; choose a new output')
    path.write_text(json.dumps(manifest,indent=2)+'\n')
    count=build(args.simulations,events,batch=args.batch_size,seed0=args.seed,
                sim=simulator,prior=prior,bank_dir=output)
    print(f'{output}: {count} simulations (rounded to {CHUNK}-row chunks)')
if __name__=='__main__':main()
