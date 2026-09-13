"""Load report checkpoints and generate posterior/predictive samples."""
from pathlib import Path
import torch
from torch.torch_version import TorchVersion
from ..core.data import load_events_cached,load_multi_impacts_cached
from ..core.conditioning import conditioning_data
from ..strategies.npe import load_model
from ..modifications.zero_deflation import load_zero_hurdle_model
from .training import MODEL_IDS,specification


def checkpoint_data(path):
    with torch.serialization.safe_globals([TorchVersion]):
        return torch.load(path,map_location='cpu',weights_only=True)


def infer_model_id(path,checkpoint,requested=None):
    if requested:return requested
    meta=checkpoint.get('meta',{})
    candidate=meta.get('model_id') or meta.get('spec',{}).get('model_id')
    if candidate in MODEL_IDS:return candidate
    for model_id in sorted(MODEL_IDS,key=len,reverse=True):
        if model_id in Path(path).name:return model_id
    dimension=checkpoint.get('hparams',{}).get('dim')
    if dimension in {12,19,20}:return {12:'univariate_gaussian',19:'multivariate_gaussian',20:'multivariate_student_t'}[dimension]
    raise ValueError('Checkpoint does not identify its simulator; provide --model explicitly')


def load_checkpoint(path,model_id=None):
    checkpoint=checkpoint_data(path)
    model_id=infer_model_id(path,checkpoint,model_id)
    events=load_events_cached()
    multi=load_multi_impacts_cached(events) if model_id.startswith('multivariate') else None
    selected=checkpoint.get('meta',{}).get('event_ids')
    if selected is not None:
        if multi is not None:multi=[m for e,m in zip(events,multi) if e.event_id in selected]
        events=[e for e in events if e.event_id in selected]
    training_ids = checkpoint.get('meta', {}).get('train_event_ids')
    if training_ids is not None:
        training_ids = set(training_ids)
        if not training_ids <= {e.event_id for e in events}:
            raise ValueError('Checkpoint training events are absent from the loaded event design')
        for event in events:
            event.flag = 'Train' if event.event_id in training_ids else 'Test'
        if multi is not None:
            # Polygon conditioning reads these flags, while event-total
            # conditioning reads Event.flag. Both must use the saved fold.
            for impact in multi:
                impact.flag = 'Train' if impact.event_id in training_ids else 'Test'
    model=(load_zero_hurdle_model(events,path=path) if model_id=='zero_deflation'
           else load_model(events,path=path,multi=multi))
    return model_id,model,events,multi


def predict_checkpoint(path,*,model_id=None,draws=1000,seed=0,sim_device='cpu'):
    model_id,model,events,multi=load_checkpoint(path,model_id)
    # Reuse the exact training observation selector without creating a simulation bank.
    from ..core.data import multi_observed_vectors,multi_event_totals,observed_vectors
    if model_id.startswith('multivariate'):
        observed=multi_observed_vectors(multi)
        totals,_=multi_event_totals(events,multi)
        bank={'poly':observed['log_obs'][None,:],'total':totals[None,:,:]}
    else:
        total,poly,*_=observed_vectors(events)
        bank={'poly':poly[None,:],'total':total[None,:]}
    data=conditioning_data(events,multi,bank,model_id)
    torch.manual_seed(seed)
    posterior=model.sample(draws,data['poly_observed'],data['event_observed'])
    sim,prior,_,_=specification(model_id,events,multi,sim_device)
    result=sim.simulate(posterior,subset='All',seed=seed+1000003)
    if not torch.isfinite(posterior).all() or not all(torch.isfinite(result[k]).all() for k in ('total','poly')):
        raise RuntimeError('Nonfinite posterior or predictive samples')
    return {'model_id':model_id,'theta':posterior,'total_log':result['total'],
            'polygon_log':result['poly'],'event_ids':[e.event_id for e in events],'seed':seed}
