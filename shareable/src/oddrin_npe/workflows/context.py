"""Observation layout and final predictive scoring shared by RNPE workflows."""
import json
import pandas as pd
import torch
from ..core.config import OUTPUT_DIR, PARAM_NAMES, UNIFORM_BOUNDS
from ..core.data import load_events_cached, observed_vectors
from ..core.flows import ParamTransform
from ..core.priors import Prior
from ..core.evaluation import score_mortality_predictions
from ..simulation.mortality import MortalitySimulator
from ..simulation import bank as simbank
from ..core.conditioning import renumber_events


class Setup:
    def __init__(self, variant='base', max_sims=None, load_bank=True):
        if variant != 'base': raise ValueError('RNPE in the report uses the Gaussian mortality simulator')
        self.variant=variant;self.dim=12;self.bounds=UNIFORM_BOUNDS;self.param_names=PARAM_NAMES
        self.events=load_events_cached();self.sim=MortalitySimulator(self.events)
        self.prior=Prior();self.transform=ParamTransform(12,UNIFORM_BOUNDS)
        self.train_ev_mask=torch.tensor([e.flag=='Train' for e in self.events])
        self.poly_is_train,self.ev_idx_tr=renumber_events(self.sim.poly_event_index('All'),self.train_ev_mask)
        self.n_ev=int(self.train_ev_mask.sum())
        self.log_total,self.log_poly,_,_,self.train_ev,self.train_poly=observed_vectors(self.events)
        self.poly_x_o=self.log_poly[self.train_poly][None,:].contiguous()
        self.event_x_o=self.log_total[self.train_ev][None,:].contiguous()
        self.bank=None
        if load_bank:
            self.bank=simbank.load(max_sims);self.n_bank=len(self.bank['theta'])
            self.poly_tr=self.bank['poly'][:,self.poly_is_train].contiguous()
            self.total_tr=self.bank['total'][:,self.train_ev_mask].contiguous()
            self.theta=self.bank['theta']

    def simulate_train_cols(self,theta,seed=None):
        result=self.sim.simulate(theta,subset='All',seed=seed)
        return result['poly'][:,self.poly_is_train],result['total'][:,self.train_ev_mask]


def finalize(name,post,setup,*,header='',extra_lines=(),n_pred=1000,sim=None,
             param_names=None,seed=11,plot_posterior=True,phase=''):
    """Write posterior and predictive arrays plus standard held-out metrics."""
    simulator=sim or setup.sim
    predictive=simulator.simulate(post[:n_pred,:setup.dim],subset='All',seed=seed)
    score=score_mortality_predictions(setup.events,predictive['total'].numpy(),predictive['poly'].numpy())
    metrics={f'{level}_{key}':value for level,source in [('ev','event'),('poly','polygon_nonempty')]
             for key,value in score[source].items() if isinstance(value,(int,float))}
    for label,value in [('posterior',post),('predictive_poly',predictive['poly']),('predictive_total',predictive['total'])]:
        pd.DataFrame({'tensor':value.numpy().tolist()}).to_parquet(OUTPUT_DIR/f'rnpe_{name}_{label}.parquet')
    (OUTPUT_DIR/f'rnpe_{name}_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    return metrics
