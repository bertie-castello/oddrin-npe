"""Phase 5 (a) -- Renyi-divergence NPE  (after Wang, Zhao & Bonilla, ICML 2025).

Sweeps the Renyi order alpha and trains one NPE per alpha, everything else held
fixed: same bank, same architecture, same seed, same early-stopping protocol.
alpha = 1 IS ordinary NPE, so the sweep contains its own control and any
movement is attributable to the divergence alone.

    alpha < 1  upweights the bank pairs the flow already fits (robust end)
    alpha = 1  ordinary NPE
    alpha > 1  upweights the pairs it fits worst -- the TAIL contexts, which is
               where amortisation was shown to degrade at the real observation

Reported per alpha: validation NLL (comparable across alpha -- the alpha
objective itself is not), the self-normalised weight ESS (a collapsed ESS means
the gradient is being driven by one pair), and the Phase-3 test metrics.

Usage:
    python scripts/phase5_renyi.py --alphas 0.5 0.8 1.0 1.25 1.5 2.0
    python scripts/phase5_renyi.py --variant t --alphas 1.0 1.5   # on npe_student
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from _phase5 import Setup, finalize, heldout_crps, sbc_coverage
from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.npe import NPEModel, save_model
from npe_oddrin.renyi import train_npe_renyi


def tag_for(alpha, variant):
    stem = "npe_renyi" if variant == "base" else f"npe_renyi{variant}"
    return f"{stem}_a{alpha:g}".replace(".", "p")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.5, 0.8, 1.0, 1.25, 1.5, 2.0])
    ap.add_argument("--variant", choices=["base", "t"], default="base")
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=1024,
                    help="ALSO the Renyi averaging group; keep it fixed across "
                         "the sweep or the O(1/B) estimator bias differs by row")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--post-samples", type=int, default=4000)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--sbc-obs", type=int, default=40)
    ap.add_argument("--crps-obs", type=int, default=15)
    ap.add_argument("--crps-draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-sbc", action="store_true")
    args = ap.parse_args()

    s = Setup(variant=args.variant, max_sims=args.max_sims)
    print(f"bank: {s.n_bank} sims (variant={args.variant}, dim={s.dim})",
          flush=True)

    rows = []
    for alpha in args.alphas:
        name = tag_for(alpha, args.variant)
        model = NPEModel(s.events, subset="Train", use_poly=True, dim=s.dim,
                         transform=s.transform)
        t0 = time.time()
        hist = train_npe_renyi(model, s.theta, s.poly_tr, s.total_tr,
                               alpha=alpha, warmup_epochs=args.warmup,
                               batch_size=args.batch, max_epochs=args.epochs,
                               patience=args.patience, seed=args.seed)
        mins = (time.time() - t0) / 60
        save_model(model, name, meta={"n_sims": s.n_bank, "alpha": alpha,
                                      "variant": args.variant,
                                      "seed": args.seed,
                                      "best_val": hist["best_val"],
                                      "best_val_nll": hist["best_val_nll"],
                                      "train_minutes": mins})

        def sample_fn(p, t, n, _m=model):
            return _m.sample(n, p, t)

        c50 = c90 = c95 = float("nan")
        if not args.skip_sbc:
            c50, c90, c95 = sbc_coverage(sample_fn, s, n_obs=args.sbc_obs,
                                         n_draw=300)
        ho = heldout_crps(sample_fn, s, n_obs=args.crps_obs,
                          n_draw=args.crps_draws)

        post = model.sample(args.post_samples, s.poly_x_o, s.event_x_o)
        m = finalize(
            name, post, s,
            header=(f"Renyi NPE, alpha={alpha}, variant={args.variant}, "
                    f"bank {s.n_bank} sims, batch {args.batch}\n"
                    "alpha=1 is ordinary NPE (the control row in this sweep)."),
            extra_lines=[
                f"val NLL (comparable across alpha) {hist['best_val_nll']:.4f}",
                f"alpha-objective best val          {hist['best_val']:.4f}",
                f"mean weight ESS / batch           "
                f"{hist['ess'][-1]:.0f} / {args.batch}",
                f"held-out predictive poly-CRPS     {ho:.4f}",
                f"SBC coverage 50/90/95             {c50:.3f} {c90:.3f} {c95:.3f}",
                f"training minutes                  {mins:.1f}",
            ],
            n_pred=args.n_pred, param_names=s.param_names)
        rows.append({"alpha": alpha, "name": name,
                     "val_nll": hist["best_val_nll"],
                     "ess": hist["ess"][-1], "ho_crps": ho,
                     "sbc_cov50": c50, "sbc_cov90": c90, "sbc_cov95": c95,
                     "train_min": mins, **m})

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / f"phase5_renyi_sweep_{args.variant}.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(df.alpha, df.val_nll, "o-")
    axes[0].set_ylabel("validation NLL"); axes[0].set_xlabel("alpha")
    axes[1].plot(df.alpha, df.poly_crps, "o-", label="test poly CRPS")
    axes[1].plot(df.alpha, df.ho_crps, "s--", label="held-out sim CRPS")
    axes[1].set_xlabel("alpha"); axes[1].legend(fontsize=8)
    if "poly_resid_big" in df:
        axes[2].plot(df.alpha, df.poly_resid_big, "o-", color="tab:red")
        axes[2].axhline(0, ls=":", color="grey")
        axes[2].set_ylabel("test poly resid (y>100)"); axes[2].set_xlabel("alpha")
    for ax in axes:
        ax.axvline(1.0, ls="--", lw=1, color="k")
    fig.suptitle(f"Renyi NPE sweep ({args.variant} bank); dashed line = "
                 "ordinary NPE (alpha=1)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase5_renyi_sweep_{args.variant}.png", dpi=140)
    plt.close(fig)

    print("\n" + df[["alpha", "val_nll", "ess", "ho_crps", "ev_crps",
                     "poly_crps", "poly_cov90", "poly_resid_big"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nsaved phase5_renyi_sweep_{args.variant}.csv")


if __name__ == "__main__":
    main()
