"""Fit the illustrative affine and spline flows from Chapter 2."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from examples.rosenbrock_study import fit
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulations',type=int,default=50000)
    parser.add_argument('--epochs',type=int,default=300)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--output',type=Path,default=ROOT/'results/runs/rosenbrock/flows.pt')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.simulations<20 or args.epochs<1:
        parser.error('Need at least 20 simulations and 1 epoch')
    torch.set_num_threads(2)
    result=fit(64 if args.smoke else args.simulations,2 if args.smoke else args.epochs,args.seeds)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(result,args.output)
    print(args.output)


if __name__=='__main__':main()
