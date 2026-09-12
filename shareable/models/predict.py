#!/usr/bin/env python3
"""Use a supplied report checkpoint without retraining."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from oddrin_npe.workflows.prediction import predict_checkpoint
from oddrin_npe.workflows.training import MODEL_IDS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',choices=MODEL_IDS)
    p.add_argument('--draws',type=int,default=1000)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--sim-device',default='cpu')
    args=p.parse_args()
    if args.draws<2:p.error('--draws must be at least two')
    torch.set_num_threads(2)
    result=predict_checkpoint(args.checkpoint,model_id=args.model,draws=args.draws,
                              seed=args.seed,sim_device=args.sim_device)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(result,args.output)
    print(f"{result['model_id']}: {args.draws} posterior/predictive draws saved to {args.output}")
if __name__=='__main__':main()
