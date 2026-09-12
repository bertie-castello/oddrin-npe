"""The nonlinear Appendix comparison must preserve pairing and averaging."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oddrin_npe.core.repeated_splits import (
    aggregate_archived, aggregate_reports, event_scores, load_plan,
)

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'results/model_alterations/nonlinear_repeated_splits'


def test_original_individual_scores_reproduce_nonlinear_report():
    result=aggregate_archived(ARCHIVE)
    assert result['score_cells']==18 and result['n_events']==170
    assert not result['partial']
    metrics=result['paired_event_bootstrap']['metrics']
    np.testing.assert_allclose(
        [metrics['C']['mean_difference'],*metrics['C']['percentile_95_interval']],
        [.004033459001657441,-.004859982428076455,.012830036314766355],atol=1e-14)
    np.testing.assert_allclose(metrics['S']['mean_difference'],.006027091464025849,atol=1e-14)


def test_aggregate_rejects_missing_cells_and_wrong_fold_pairing():
    plan=load_plan(ARCHIVE/'split_assignments.json')
    reports=[json.loads(p.read_text()) for p in sorted((ARCHIVE/'scores').glob('*.json'))]
    with pytest.raises(ValueError,match='every requested'):
        aggregate_reports(reports[:-1],plan,resamples=10)
    wrong=copy.deepcopy(reports)
    wrong[0]['event_score_rows'][0]['global_event_index']=0
    with pytest.raises(ValueError,match='planned event/fold'):
        aggregate_reports(wrong,plan,resamples=10)


def test_score_ignores_empty_polygons_and_only_reads_heldout_values():
    # Exact forecasts yield zero C/S/T/Z. The enormous empty-polygon mismatch
    # must not count. A non-held-out sentinel has invalid outcomes deliberately.
    events=[SimpleNamespace(n_poly=2,poly_empty=torch.tensor([False,True]),
                            total_mort=10.,poly_obs=torch.tensor([10.,100000.])),
            SimpleNamespace(n_poly=1,poly_empty=torch.tensor([False]),
                            total_mort=float('nan'),poly_obs=torch.tensor([float('nan')]))]
    total=np.log(np.array([[10,5],[10,5],[10,5]])+10.)
    poly=np.log(np.array([[10,0,5],[10,0,5],[10,0,5]])+10.)
    scores=event_scores(events,total,poly,[0])
    for metric in ('C','S','T','Z','zero_fraction_crps'):
        np.testing.assert_allclose(scores[metric],0.,atol=1e-12)
