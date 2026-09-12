"""Simulate, fit, sample and score the models used in the report."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import torch

from ..core.conditioning import conditioning_data, flatten_scores
from ..core.config import MULTI_T_UNIFORM_BOUNDS, MULTI_UNIFORM_BOUNDS, UNIFORM_BOUNDS
from ..core.embedding import MultiEmbedding
from ..core.evaluation import score_mortality_predictions, score_multivariate_predictions
from ..core.flows import ParamTransform
from ..models import CORE_MODELS, get_model
from ..modifications.nonlinear_mmi import NonlinearPrior, NonlinearMMIStudentTSimulator, nonlinear_bounds
from ..modifications.nugget import NuggetPrior, nugget_bounds
from ..modifications.spatial_covariance import (
    KmExponentialStudentTSimulator, KmMatern32StudentTSimulator,
    KmMatern32NuggetStudentTSimulator, load_event_midpoint_latitudes,
    SmoothThresholdPrior, smooth_threshold_bounds,
)
from ..modifications.smooth_mmi import SmoothMMIThresholdStudentTSimulatorV2
from ..modifications.two_scale_grf import TwoScaleStudentTSimulator, TWOSCALE_T_BOUNDS
from ..modifications.zero_deflation import (
    ZeroHurdlePrior, ZeroHurdleStudentTSimulator, ZERO_HURDLE_BOUNDS,
    build_zero_hurdle_npe,
)
from ..simulation.robust import ExtraParamPrior, StudentTPrior
from ..strategies.npe import NPEModel, save_model, train_npe

MODEL_IDS = (*CORE_MODELS, 'univariate_local_student_t', 'spatial_exponential_km',
             'spatial_matern32_km', 'spatial_matern32_nugget', 'spatial_range_mixture',
             'smooth_mmi', 'zero_deflation', 'nonlinear_mmi')


def specification(model_id, events, multi=None, device='cpu'):
    """Return simulator, prior, bounds and multivariate flag for a report model."""
    student_bounds = {**UNIFORM_BOUNDS, 12: (2., 30.)}
    if model_id in (*CORE_MODELS, 'univariate_local_student_t'):
        definition = get_model(model_id)
        bounds = (MULTI_T_UNIFORM_BOUNDS if model_id == 'multivariate_student_t' else
                  MULTI_UNIFORM_BOUNDS if model_id == 'multivariate_gaussian' else
                  UNIFORM_BOUNDS if model_id == 'univariate_gaussian' else student_bounds)
        return (definition.build_simulator(events, multi=multi, device=device),
                definition.build_prior(), bounds, definition.requires_multivariate_data)
    if model_id.startswith('spatial_') and model_id != 'spatial_range_mixture':
        latitudes, _ = load_event_midpoint_latitudes(events)
        cls = {'spatial_exponential_km': KmExponentialStudentTSimulator,
               'spatial_matern32_km': KmMatern32StudentTSimulator,
               'spatial_matern32_nugget': KmMatern32NuggetStudentTSimulator}[model_id]
        nugget = model_id == 'spatial_matern32_nugget'
        return (cls(events, latitudes, device=device),
                NuggetPrior() if nugget else StudentTPrior(),
                nugget_bounds() if nugget else student_bounds, False)
    if model_id == 'spatial_range_mixture':
        return (TwoScaleStudentTSimulator(events, device=device),
                ExtraParamPrior('uniform', 0., 1.), TWOSCALE_T_BOUNDS, False)
    if model_id == 'nonlinear_mmi':
        return (NonlinearMMIStudentTSimulator(events, device=device),
                NonlinearPrior(), nonlinear_bounds(), False)
    if model_id == 'smooth_mmi':
        return (SmoothMMIThresholdStudentTSimulatorV2(events, device=device),
                SmoothThresholdPrior(), smooth_threshold_bounds(), False)
    if model_id == 'zero_deflation':
        return (ZeroHurdleStudentTSimulator(events, device=device),
                ZeroHurdlePrior(), ZERO_HURDLE_BOUNDS, False)
    raise ValueError(f'Unknown report model: {model_id}')


def fit_model(model_id, events, multi, output_dir, *, simulations=61440,
              epochs=600, patience=30, batch_size=512, sim_batch=128,
              posterior_draws=2000, predictive_draws=1000, seed=0,
              device='cpu', sim_device='cpu', context_dim=128,
              encoder='pooled_across_impacts', bank=None, smoke=False, evaluate=True):
    """Full training path. An explicit bank may replace generation, never fit/evaluation."""
    if simulations < 20 or epochs < 1 or posterior_draws < predictive_draws or predictive_draws < 2:
        raise ValueError('Need >=20 simulations, >=1 epoch, and posterior >= predictive >=2')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    simulator, prior, bounds, multivariate = specification(model_id, events, multi, sim_device)
    start = time.monotonic()
    torch.manual_seed(seed)
    if bank is None:
        theta = prior.sample(simulations)
        parts = [simulator.simulate(theta[k:k + sim_batch], subset='All', seed=seed + 1000 + k)
                 for k in range(0, simulations, sim_batch)]
        bank = {'theta': theta, **{key: torch.cat([p[key] for p in parts]) for key in ('total', 'poly')}}
        torch.save(bank, output_dir / 'simulation_bank.pt')
    else:
        bank = {key: value[:simulations] for key, value in bank.items() if key in ('theta', 'total', 'poly')}
        if len(bank['theta']) < simulations:
            raise ValueError('Supplied bank is smaller than the requested simulation count')
    data = conditioning_data(events, multi, bank, model_id)
    dim = bank['theta'].shape[1]
    torch.manual_seed(seed + 1)
    embedding = (MultiEmbedding(events, multi, data['available'], subset='Train',
                                pooling=encoder, d_out=context_dim) if multivariate else None)
    if model_id == 'zero_deflation':
        model = build_zero_hurdle_npe(events, explicit_dead_summary=True)
    else:
        model = NPEModel(events, dim=dim, d_ctx=context_dim, embedding=embedding,
                         transform=ParamTransform(dim, bounds),
                         n_layers=2 if smoke else 8, hidden=32 if smoke else 128)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    old_device = os.environ.get('ODDRIN_TRAIN_DEVICE')
    os.environ['ODDRIN_TRAIN_DEVICE'] = device
    try:
        history = train_npe(model, bank['theta'], data['poly_bank'], data['event_bank'],
                            max_epochs=epochs, patience=patience, batch_size=batch_size, seed=seed+2)
    finally:
        if old_device is None: os.environ.pop('ODDRIN_TRAIN_DEVICE', None)
        else: os.environ['ODDRIN_TRAIN_DEVICE'] = old_device
    if not all(torch.isfinite(torch.tensor(history[key])).all() for key in ('train', 'val')):
        raise RuntimeError('Training returned nonfinite losses')
    if not any(not torch.equal(before[name], value.detach()) for name, value in model.named_parameters()):
        raise RuntimeError('Training did not update any model parameters')
    meta = dict(model_id=model_id, simulations=simulations, seed=seed, context_dim=model.hparams["d_ctx"],
                encoder=encoder if multivariate else 'hierarchical_mortality',
                epochs_run=len(history['train']), smoke=smoke, event_ids=[e.event_id for e in events],
                train_event_ids=[e.event_id for e in events if e.flag == 'Train'])
    if model_id == 'zero_deflation':
        meta['embedding']={'type':'hierarchical_plus_dead_event_share'}
    save_model(model, path=output_dir/'checkpoint.pt', meta=meta)
    torch.manual_seed(seed + 3)
    posterior = model.sample(posterior_draws, data['poly_observed'], data['event_observed'])
    if not torch.isfinite(posterior).all(): raise RuntimeError('Nonfinite posterior draws')
    predictive = simulator.simulate(posterior[:predictive_draws], subset='All', seed=seed+4)
    if not all(torch.isfinite(predictive[k]).all() for k in ('total', 'poly')):
        raise RuntimeError('Nonfinite posterior predictive draws')
    scores = {}
    if evaluate:
        score = (score_multivariate_predictions(events, multi, predictive['total'].numpy(), predictive['poly'].numpy())
                 if multivariate else score_mortality_predictions(events, predictive['total'].numpy(), predictive['poly'].numpy()))
        scores = flatten_scores(score, multivariate)
    metrics = {**meta, **scores, 'seconds': time.monotonic()-start,
               'best_validation_loss': history['best_val'], 'status':'complete',
               'evaluation_skipped': not evaluate}
    torch.save({'theta':posterior, 'metadata':meta}, output_dir/'posterior.pt')
    torch.save({'total_log':predictive['total'], 'polygon_log':predictive['poly'], 'metadata':meta}, output_dir/'predictive.pt')
    (output_dir/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
    (output_dir/'training_history.json').write_text(json.dumps(history, indent=2)+'\n')
    return metrics
