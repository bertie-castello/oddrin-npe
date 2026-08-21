"""Phase 6 (3) -- learned robust summary statistics (npe_robstat).

Huang, Bharti, Souza, Acerbi & Kaski, "Learning Robust Statistics for
Simulation-based Inference under Model Misspecification" (NeurIPS 2023):

    L = L_NPE + lambda * MMD^2( s(simulated) , s(real) )

so summary directions whose real distribution does not match the simulated one
are penalised out of the conditioning set. See `npe_oddrin/robstat.py` for the
adaptation (per-event tokens standing in for the paper's many real datasets)
and for the circularity warning.

Sweep design:
  * lambda = 0 must reproduce ordinary NPE EXACTLY -- same architecture, bank,
    seed and stopping rule -- so the sweep carries its own control.
    `scripts/phase6_checks.py` asserts bit-identity against `npe.train_npe`
    rather than trusting it.
  * Early stopping uses the plain validation NLL for every lambda, so a row is
    not stopped early merely because its penalised objective is larger.
  * Reported per lambda: validation NLL, final MMD^2, held-out predictive CRPS
    on SIMULATED observations (sharpness given correctness), SBC coverage, the
    Phase-3 test metrics, and the direction report.

**Which directions get down-weighted** is the interpretable output: for each
event-token coordinate the report gives the standardised real-vs-simulated gap
and a two-sample KS statistic, plus that coordinate's correlation with named
per-event statistics (the Phase 6 RNPE channels), so a down-weighted direction
can be named rather than just numbered.

**Circularity.** This is the only method in the study that trains against the
real data, so the 57 test events are the only clean evaluation left. They are
protected structurally: the embedding is built with subset="Train" and has no
tokens for a test event at all -- asserted at start-up.

    python scripts/phase6_robstat.py --lams 0 1 10 100
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from _phase5 import Setup, finalize, heldout_crps, sbc_coverage
from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.npe import NPEModel, save_model
from npe_oddrin.rnpe import RICH_CHANNEL_NAMES, rich_summaries
from npe_oddrin.robstat import (direction_report, name_directions,
                                token_mmd, train_npe_robstat)
from phase6_rnpe import summary_inputs


def tag_for(lam):
    return f"npe_robstat_l{lam:g}".replace(".", "p")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 1.0, 10.0, 100.0])
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=1024,
                    help="simulated event tokens per MMD estimate")
    ap.add_argument("--post-samples", type=int, default=4000)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--sbc-obs", type=int, default=40)
    ap.add_argument("--crps-obs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-sbc", action="store_true")
    args = ap.parse_args()

    s = Setup(variant="base", max_sims=args.max_sims)
    n_train = int(s.train_ev_mask.sum())
    print(f"bank: {s.n_bank} sims", flush=True)

    # Structural guarantee, not a promise: the regulariser can only ever see
    # train events, because the embedding has no others.
    probe = NPEModel(s.events, subset="Train", use_poly=True, dim=s.dim,
                     transform=s.transform)
    assert probe.embedding.n_events == n_train, (
        "the embedding sees more than the 113 train events -- the MMD penalty "
        "would then be trained against test-event data")
    assert s.event_x_o.shape[1] == n_train and s.poly_x_o.shape[1] == int(
        s.poly_is_train.sum())
    del probe

    # interpretable per-event statistics, for naming the token directions
    train_ev, poly_is_train, keep_poly, ev_tr, poly_feat = summary_inputs(
        s.events, s.sim)
    n_name = min(512, s.n_bank)
    summ = rich_summaries(s.poly_tr[:n_name][:, keep_poly].contiguous(),
                          s.total_tr[:n_name], ev_tr, n_train, poly_feat,
                          deq_seed=11)

    rows, reports = [], {}
    for lam in args.lams:
        name = tag_for(lam)
        model = NPEModel(s.events, subset="Train", use_poly=True, dim=s.dim,
                         transform=s.transform)
        t0 = time.time()
        hist = train_npe_robstat(
            model, s.theta, s.poly_tr, s.total_tr,
            obs_poly=s.poly_x_o, obs_event=s.event_x_o, lam=lam,
            n_tokens=args.tokens, batch_size=args.batch,
            max_epochs=args.epochs, patience=args.patience, seed=args.seed)
        mins = (time.time() - t0) / 60
        save_model(model, name, meta={"n_sims": s.n_bank, "lam": lam,
                                      "seed": args.seed,
                                      "best_val": hist["best_val"],
                                      "train_minutes": mins})

        with torch.no_grad():
            mmd_final = float(token_mmd(model, s.poly_tr[:args.batch],
                                        s.total_tr[:args.batch], s.poly_x_o,
                                        s.event_x_o, n_tokens=args.tokens))
        rep = direction_report(model, s.poly_tr, s.total_tr, s.poly_x_o,
                               s.event_x_o)
        corr = name_directions(model, s.poly_tr, s.total_tr, summ,
                               n_sims=n_name)
        reports[name] = (rep, corr)

        def sample_fn(p, t, n, _m=model):
            return _m.sample(n, p, t)

        c50 = c90 = c95 = float("nan")
        if not args.skip_sbc:
            c50, c90, c95 = sbc_coverage(sample_fn, s, n_obs=args.sbc_obs,
                                         n_draw=300)
        ho = heldout_crps(sample_fn, s, n_obs=args.crps_obs, n_draw=200)

        post = model.sample(args.post_samples, s.poly_x_o, s.event_x_o)
        top = torch.argsort(rep["ks"], descending=True)[:6]
        lines = [
            f"lambda                            {lam:g}",
            f"validation NLL (comparable)       {hist['best_val']:.4f}",
            f"MMD^2(sim tokens, real tokens)    {mmd_final:.5f}",
            f"mean |gap| across directions      {rep['gap'].abs().mean():.3f} sd",
            f"mean KS across directions         {rep['ks'].mean():.3f}",
            f"held-out predictive poly-CRPS     {ho:.4f}",
            f"SBC coverage 50/90/95             {c50:.3f} {c90:.3f} {c95:.3f}",
            f"training minutes                  {mins:.1f}",
            "",
            "most-discrepant token directions (real vs simulated):",
        ]
        for j in top:
            j = int(j)
            k = int(corr[j].abs().argmax())
            lines.append(
                f"  dir {j:3d}  KS {rep['ks'][j]:.3f}  gap {rep['gap'][j]:+.2f} sd  "
                f"sd {rep['sd'][j]:.3f}  ~ {RICH_CHANNEL_NAMES[k]} "
                f"(r={corr[j, k]:+.2f})")

        m = finalize(name, post, s, phase="6",
                     header=("Learned robust statistics (Huang et al. 2023): "
                             "L = L_NPE + lambda * MMD^2(s(sim), s(real)) over "
                             "per-event tokens.\nlambda = 0 is ordinary NPE, "
                             "the control row. The real TRAIN observation "
                             "enters training, so only the\n57 test events "
                             "remain a clean evaluation."),
                     extra_lines=lines, n_pred=args.n_pred)
        rows.append({"lam": lam, "name": name, "val_nll": hist["best_val"],
                     "mmd2": mmd_final, "mean_ks": float(rep["ks"].mean()),
                     "mean_abs_gap": float(rep["gap"].abs().mean()),
                     "ho_crps": ho, "sbc_cov50": c50, "sbc_cov90": c90,
                     "sbc_cov95": c95, "train_min": mins, **m})
        print(f"[{name}] val {hist['best_val']:.4f}  mmd2 {mmd_final:.5f}  "
              f"meanKS {rep['ks'].mean():.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "phase6_robstat_sweep.csv", index=False)

    # --- which directions were down-weighted --------------------------------
    base = reports[tag_for(args.lams[0])][0]
    order = torch.argsort(base["ks"], descending=True)
    lines = ["direction report: the 12 directions most discrepant at "
             f"lambda = {args.lams[0]:g}\n",
             "dir | " + " | ".join(f"KS(l={l:g})" for l in args.lams)
             + " | sd ratio | nearest statistic"]
    dirtab = []
    for j in order[:12]:
        j = int(j)
        ks = [float(reports[tag_for(l)][0]["ks"][j]) for l in args.lams]
        sds = [float(reports[tag_for(l)][0]["sd"][j]) for l in args.lams]
        corr = reports[tag_for(args.lams[0])][1]
        k = int(corr[j].abs().argmax())
        lines.append(f"{j:3d} | " + " | ".join(f"{v:.3f}" for v in ks)
                     + f" | {sds[-1]/max(sds[0],1e-9):.2f} | "
                     f"{RICH_CHANNEL_NAMES[k]} (r={corr[j,k]:+.2f})")
        dirtab.append({"dir": j, "nearest_stat": RICH_CHANNEL_NAMES[k],
                       "corr": float(corr[j, k]),
                       **{f"ks_l{l:g}": v for l, v in zip(args.lams, ks)},
                       **{f"sd_l{l:g}": v for l, v in zip(args.lams, sds)}})
    lines.append("\nsd ratio < 1 with falling KS = the direction was matched; "
                 "sd ratio ~ 0 = it was collapsed instead (the penalty can "
                 "always reduce a discrepancy by deleting the direction, and "
                 "only this column tells the two apart).")
    (OUTPUT_DIR / "phase6_robstat_directions.txt").write_text("\n".join(lines))
    pd.DataFrame(dirtab).to_csv(
        OUTPUT_DIR / "phase6_robstat_directions.csv", index=False)
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    axes[0].plot(df.lam, df.val_nll, "o-")
    axes[0].set_ylabel("validation NLL"); axes[0].set_xlabel("lambda")
    axes[1].plot(df.lam, df.mmd2, "o-", color="tab:purple")
    axes[1].set_ylabel("MMD^2 (sim vs real tokens)"); axes[1].set_xlabel("lambda")
    axes[2].plot(df.lam, df.poly_crps, "o-", label="test poly CRPS")
    axes[2].plot(df.lam, df.ho_crps, "s--", label="held-out sim CRPS")
    axes[2].set_xlabel("lambda"); axes[2].legend(fontsize=8)
    if "poly_resid_big" in df:
        axes[3].plot(df.lam, df.poly_resid_big, "o-", color="tab:red")
        axes[3].axhline(0, ls=":", color="grey")
        axes[3].set_ylabel("test poly resid (y>100)"); axes[3].set_xlabel("lambda")
    for ax in axes:
        if len(df) > 1 and df.lam.max() > 0:
            ax.set_xscale("symlog", linthresh=1.0)
    fig.suptitle("Learned robust statistics: lambda sweep "
                 "(lambda = 0 is ordinary NPE)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase6_robstat_sweep.png", dpi=140)
    plt.close(fig)

    (OUTPUT_DIR / "phase6_robstat_meta.json").write_text(json.dumps(
        {"lams": list(args.lams), "n_sims": s.n_bank,
         "rows": df.to_dict("records")}, indent=2, default=float))
    print("\n" + df[["lam", "val_nll", "mmd2", "mean_ks", "ho_crps",
                     "poly_crps", "poly_cov90", "poly_resid_big"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
