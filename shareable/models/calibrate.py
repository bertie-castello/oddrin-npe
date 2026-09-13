#!/usr/bin/env python3
"""Run simulation-based calibration for a trained core model."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from oddrin_npe.models import CORE_MODELS
from oddrin_npe.core.sbc import randomized_normalized_ranks,diagnostics,plot_rank_ecdfs
from oddrin_npe.core.conditioning import conditioning_data
from oddrin_npe.workflows.prediction import load_checkpoint
from oddrin_npe.workflows.training import specification


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=CORE_MODELS)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--observations',type=int,default=1000)
    p.add_argument('--posterior-draws',type=int,default=1000)
    p.add_argument('--simulation-batch',type=int,default=20)
    p.add_argument('--seed',type=int,default=41000021)
    p.add_argument('--sim-device',default='cpu')
    args=p.parse_args()
    if args.observations<2 or args.posterior_draws<2:p.error('need at least two observations and posterior draws')
    torch.set_num_threads(2)
    args.output.mkdir(parents=True,exist_ok=True)
    _,model,events,multi=load_checkpoint(args.checkpoint,args.model)
    sim,prior,_,_=specification(args.model,events,multi,args.sim_device)
    if model.hparams['dim']!=len(CORE_MODELS[args.model].parameter_names):p.error('checkpoint parameter dimension does not match model')
    torch.manual_seed(args.seed);truth=prior.sample(args.observations)
    chunks=[sim.simulate(truth[k:k+args.simulation_batch],subset='All',seed=args.seed+1000003+k)
            for k in range(0,args.observations,args.simulation_batch)]
    bank={key:torch.cat([x[key] for x in chunks]) for key in ('poly','total')}
    data=conditioning_data(events,multi,bank,args.model)
    posterior=[]
    for i in range(args.observations):
        torch.manual_seed(args.seed+2000003+i)
        posterior.append(model.sample(args.posterior_draws,data['poly_bank'][i:i+1],data['event_bank'][i:i+1]))
    posterior=torch.stack(posterior)
    ranks=randomized_normalized_ranks(posterior,truth,tie_generator=torch.Generator().manual_seed(args.seed+3000007))
    torch.manual_seed(args.seed+4000037)
    report=diagnostics(ranks,posterior,truth,prior.sample(10000),CORE_MODELS[args.model].parameter_names)
    torch.save(dict(theta_true=truth,posterior=posterior,ranks=ranks,simulation=bank,
                    model_id=args.model,event_ids=[e.event_id for e in events],
                    train_event_ids=[e.event_id for e in events if e.flag=='Train']),
               args.output/'calibration.pt')
    (args.output/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
    plot_rank_ecdfs(ranks,report,args.output/'figures',stem='sbc')
    print(args.output)
if __name__=='__main__':main()
