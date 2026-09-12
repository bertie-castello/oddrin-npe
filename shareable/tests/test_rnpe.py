"""The reported summary representations and neural denoising path execute."""
import torch
from oddrin_npe.workflows import rnpe_summaries
from oddrin_npe.strategies.rnpe import MarginalFlow,SpikeSlabDenoiser,train_marginal_flow


def test_report_summary_coordinates(monkeypatch):
    poly=torch.log(torch.tensor([[0.,10.,30.]])+10.)
    total=torch.log(torch.tensor([[10.,30.]])+10.)
    event=torch.tensor([0,0,1])
    monkeypatch.setattr(rnpe_summaries,'SUMMARY_CHANNELS',2)
    two=rnpe_summaries.build_summaries(poly,total,event,2)
    torch.testing.assert_close(two[0,:,1],poly[0,[1,2]])
    monkeypatch.setattr(rnpe_summaries,'SUMMARY_CHANNELS',3)
    three=rnpe_summaries.build_summaries(poly,total,event,2)
    torch.testing.assert_close(three[0,:,1],torch.log(torch.tensor([5.,30.])+10.))
    torch.testing.assert_close(three[0,1],three[0,1,0].expand(3))


def test_marginal_density_training_and_hmc(monkeypatch):
    monkeypatch.setenv('ODDRIN_TRAIN_DEVICE','cpu')
    torch.set_num_threads(2);torch.manual_seed(11)
    flow=MarginalFlow(dim=2,n_layers=2,hidden=16,n_bins=4)
    loss=train_marginal_flow(flow,torch.randn(100,2),epochs=2,batch=32,verbose=False)
    assert torch.isfinite(torch.tensor(loss))
    denoiser=SpikeSlabDenoiser(flow,torch.zeros(2))
    result=denoiser.run_hmc(n_draws=8,warmup=8,chains=2,n_leapfrog=2,n_flip=1,
                           seed=12,device='cpu',verbose=False)
    assert result['s_chains'].shape==(2,8,2)
    assert torch.isfinite(result['s_chains']).all()
    assert ((result['z_prob_chains']>=0)&(result['z_prob_chains']<=1)).all()
