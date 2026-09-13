"""Small synthetic banks exercise simulation, training, posterior and scoring."""
import json
import numpy as np
import pytest
import torch
from oddrin_npe.core.data import Event, ImpactObs, MultiImpact
from oddrin_npe.models import CORE_MODELS
from oddrin_npe.workflows.training import fit_model


def design():
    events=[];multi=[]
    for i in range(6):
        pop=torch.tensor([200.,500.,900.,1200.,700.,300.])*(1+i*.1)
        idx=[torch.arange(3),torch.arange(3,6)]
        event=Event(i+1,f'synthetic-{i}', 'Train' if i<4 else 'Test',pop,
            torch.zeros(6,5),torch.linspace(6+i*.2,9+i*.2,6)[:,None],
            torch.zeros(1),torch.zeros(1),torch.zeros(1),torch.arange(6),2,3,
            float(i+2),torch.tensor([float(i),2.]),idx,torch.zeros(2,dtype=torch.bool))
        obs=[ImpactObs(ty,f'{ty}-{j}',float((i+1)*(j+1)),None,False,None,cells)
             for ty in ('mortality','displacement','buildDam') for j,cells in enumerate(idx)]
        events.append(event)
        multi.append(MultiImpact(i+1,event.name,event.flag,6,True,True,obs,torch.full((6,),20.)))
    return events,multi


@pytest.mark.parametrize('model_id', list(CORE_MODELS))
def test_core_models_train_sample_and_score(model_id,tmp_path,monkeypatch):
    torch.set_num_threads(2)
    events,multi=design()
    metrics=fit_model(model_id,events,multi,tmp_path,simulations=40,epochs=2,
                      batch_size=16,sim_batch=20,posterior_draws=12,predictive_draws=8,
                      context_dim=16,smoke=True)
    assert metrics['status']=='complete'
    assert metrics['epochs_run']==2
    assert np.isfinite(metrics['mortality_event_crps'])
    assert metrics['mortality_event_crps']>=0
    posterior=torch.load(tmp_path/'posterior.pt',weights_only=True)['theta']
    assert posterior.shape==(12,len(CORE_MODELS[model_id].parameter_names))
    prior=CORE_MODELS[model_id].build_prior()
    assert torch.isfinite(prior.log_prob(posterior)).all()
    predictive=torch.load(tmp_path/'predictive.pt',weights_only=True)
    assert predictive['total_log'].shape[0]==8
    assert torch.isfinite(predictive['polygon_log']).all()
    checkpoint=torch.load(tmp_path/'checkpoint.pt',weights_only=True)
    assert checkpoint['meta']['model_id']==model_id
    assert checkpoint['meta']['train_event_ids'] == [1, 2, 3, 4]
    # Loading a new fold checkpoint must restore its conditioning cohort,
    # rather than silently use the dataset's original Train/Test flags.
    import copy
    from oddrin_npe.workflows import prediction
    different_split = copy.deepcopy(events)
    different_split[0].flag = 'Test'
    different_split[4].flag = 'Train'
    monkeypatch.setattr(prediction, 'load_events_cached', lambda: different_split)
    monkeypatch.setattr(prediction, 'load_multi_impacts_cached', lambda _: multi)
    _, _, restored, _ = prediction.load_checkpoint(tmp_path/'checkpoint.pt', model_id)
    assert [e.event_id for e in restored if e.flag == 'Train'] == [1, 2, 3, 4]
    assert json.loads((tmp_path/'training_history.json').read_text())['best_val']<float('inf')


def test_train_rejects_empty_validation_partition(tmp_path):
    events,multi=design()
    with pytest.raises(ValueError,match='20 simulations'):
        fit_model('univariate_gaussian',events,multi,tmp_path,simulations=3)


def test_forecast_only_run_defers_heldout_evaluation(tmp_path,monkeypatch):
    import oddrin_npe.workflows.training as workflow
    events,multi=design()
    def forbidden(*args,**kwargs):
        raise AssertionError('held-out evaluation called during forecast-only stage')
    monkeypatch.setattr(workflow,'score_mortality_predictions',forbidden)
    result=workflow.fit_model('univariate_gaussian',events,multi,tmp_path,
        simulations=20,epochs=1,batch_size=16,posterior_draws=4,predictive_draws=2,
        context_dim=8,smoke=True,evaluate=False)
    assert result['evaluation_skipped'] is True
    assert 'mortality_event_crps' not in result
    assert (tmp_path/'predictive.pt').is_file()


@pytest.mark.parametrize('model_id', ['univariate_gaussian', 'multivariate_gaussian'])
def test_calibrate_restores_reduced_checkpoint_cohort(model_id,tmp_path,monkeypatch):
    import copy
    import sys
    from models import calibrate
    from oddrin_npe.workflows import prediction

    torch.set_num_threads(2)
    all_events,all_multi=design()
    selected_ids={1,2,4,5,6}
    training_ids={1,2,5}
    events=[copy.deepcopy(e) for e in all_events if e.event_id in selected_ids]
    multi=[copy.deepcopy(m) for m in all_multi if m.event_id in selected_ids]
    for item in [*events,*multi]:
        item.flag='Train' if item.event_id in training_ids else 'Test'
    fit_dir=tmp_path/'fit'
    fit_model(model_id,events,multi,fit_dir,simulations=20,epochs=1,
              batch_size=16,posterior_draws=4,predictive_draws=2,
              context_dim=8,smoke=True)

    # The dataset loader supplies the full, original split. Calibration must
    # reconstruct the saved reduced design and its different training cohort.
    monkeypatch.setattr(prediction,'load_events_cached',lambda:copy.deepcopy(all_events))
    monkeypatch.setattr(prediction,'load_multi_impacts_cached',lambda _:copy.deepcopy(all_multi))
    _,_,restored,restored_multi=prediction.load_checkpoint(fit_dir/'checkpoint.pt',model_id)
    assert [e.event_id for e in restored if e.flag=='Train']==[1,2,5]
    if restored_multi is not None:
        from oddrin_npe.core.data import multi_observed_vectors
        observation=multi_observed_vectors(restored_multi)
        polygon_events=observation['event_index'][observation['train']].unique()
        assert {restored[i].event_id for i in polygon_events.tolist()}==training_ids
    monkeypatch.setattr(calibrate,'plot_rank_ecdfs',lambda *args,**kwargs:None)
    output=tmp_path/'calibration'
    monkeypatch.setattr(sys,'argv',['calibrate',model_id,'--checkpoint',
        str(fit_dir/'checkpoint.pt'),'--output',str(output),
        '--observations','2','--posterior-draws','4'])
    calibrate.main()

    result=torch.load(output/'calibration.pt',weights_only=True)
    assert result['event_ids']==[1,2,4,5,6]
    assert result['train_event_ids']==[1,2,5]
    assert result['simulation']['total'].shape[:2]==(2,5)
    assert result['posterior'].shape==(2,4,len(CORE_MODELS[model_id].parameter_names))
    assert torch.isfinite(result['posterior']).all()
    assert torch.isfinite(result['ranks']).all()
    assert (output/'diagnostics.json').is_file()
