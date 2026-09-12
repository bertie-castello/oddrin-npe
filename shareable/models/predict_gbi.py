#!/usr/bin/env python3
"""Draw a generalized posterior from the supplied multifidelity cost network."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from oddrin_npe.core.config import UNIFORM_BOUNDS
from oddrin_npe.core.data import load_events_cached,observed_vectors
from oddrin_npe.core.priors import Prior
from oddrin_npe.simulation.mortality import MortalitySimulator
from oddrin_npe.strategies.npe import load_model as load_npe
from oddrin_npe.strategies.ace_multifidelity import (
    load_model,deterministic_mixture_weights,device_prior_log_prob,
)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/gbi/multifidelity_cost.pt'))
    p.add_argument('--npe-checkpoint',type=Path,default=Path('checkpoints/core_models/univariate_gaussian__hierarchical_mortality__n61440__seed0.pt'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidates',type=int,default=65536)
    p.add_argument('--draws',type=int,default=1000)
    p.add_argument('--beta-sum',type=float,default=0.0316,help='Multiplies summed event cost (report beta_mean=113*beta_sum)')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--sim-device',default='cpu')
    args=p.parse_args()
    if args.candidates<20 or args.draws<2 or args.beta_sum<=0:p.error('need candidates>=20, draws>=2 and beta>0')
    torch.set_num_threads(2)
    events=load_events_cached();prior=Prior()
    cost_model,meta=load_model(events,args.checkpoint)
    npe=load_npe(events,path=args.npe_checkpoint)
    total,poly,_,_,train_ev,train_poly=observed_vectors(events)
    px=poly[train_poly][None,:];ex=total[train_ev][None,:]
    torch.manual_seed(args.seed)
    n_q=args.candidates//2
    theta=torch.cat([npe.sample(n_q,px,ex),prior.sample(args.candidates-n_q)])
    component=torch.cat([torch.ones(n_q,dtype=torch.long),torch.zeros(args.candidates-n_q,dtype=torch.long)])
    with torch.no_grad():
        npe_context=npe.embedding(px,ex)
        cost_context=cost_model.context(px,ex)
        log_q=[];log_prior=[];cost=[]
        for start in range(0,len(theta),1024):
            current=theta[start:start+1024]
            log_q.append(npe.flow.log_prob(current,npe_context.expand(len(current),-1)))
            log_prior.append(device_prior_log_prob(current,UNIFORM_BOUNDS))
            cost.append(cost_model.total_member_costs(current,cost_context).mean(dim=1))
    weighted=deterministic_mixture_weights(theta,component,torch.cat(log_q),torch.cat(log_prior),torch.cat(cost),args.beta_sum)
    draw_idx=torch.multinomial(weighted['normalized_weight'],args.draws,replacement=True)
    posterior=theta[draw_idx]
    pred=MortalitySimulator(events,device=args.sim_device).simulate(posterior,subset='All',seed=args.seed+1000003)
    payload=dict(theta=posterior,total_log=pred['total'],polygon_log=pred['poly'],
                 beta_sum=args.beta_sum,beta_mean=args.beta_sum*int(train_ev.sum()),
                 importance_diagnostics=weighted['diagnostics'])
    if not all(torch.isfinite(payload[k]).all() for k in ('theta','total_log','polygon_log')):
        raise RuntimeError('Nonfinite generalized posterior prediction')
    args.output.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,args.output)
    print(json.dumps(weighted['diagnostics'],indent=2));print(args.output)
if __name__=='__main__':main()
