"""The affine/spline capacity sweep used in Chapter 2."""
import torch
from . import rosenbrock_flow as flow_model

SEEDS = (0, 1, 2)
CONFIGS = [
    ("Affine, $L=2$", "affine", 2, True),
    ("Affine, $L=4$", "affine", 4, False),
    ("Affine, $L=8$", "affine", 8, True),
    ("Affine, $L=16$", "affine", 16, False),
    ("RQS, $L=2$", "spline", 2, True),
]


def fit(simulations=50000, epochs=300, seeds=SEEDS):
    torch.manual_seed(1234)
    theta, x = flow_model.simulate(simulations)
    x_m, x_s = x.mean(0), x.std(0)
    x_n = (x - x_m) / x_s
    th_h, x_h = flow_model.simulate(10000)
    x_hn = (x_h - x_m) / x_s
    weights, nll = {}, {}
    for label, coupling, layers, _ in CONFIGS:
        weights[label], nll[label] = [], []
        for seed in seeds:
            torch.manual_seed(seed)
            model = flow_model.Flow(coupling=coupling, n_layers=layers)
            print(f"Training {label}, seed {seed}", flush=True)
            flow_model.train(model, theta, x_n, epochs=epochs)
            with torch.no_grad():
                loss = -model.log_prob(th_h, x_hn).mean().item()
            if not torch.isfinite(torch.tensor(loss)):
                raise RuntimeError(f"Nonfinite validation loss: {label}")
            nll[label].append(loss)
            weights[label].append(model.state_dict())
    return {"weights":weights,"nll":nll,"x_m":x_m,"x_s":x_s,
            "simulations":simulations,"epochs":epochs,"seeds":tuple(seeds)}
