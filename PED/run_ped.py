#!/usr/bin/env python
import os, sys

os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import numpy as np
import matplotlib

if __name__ == "__main__":
    matplotlib.use('Agg')

import matplotlib.pyplot as plt

import dynesty
import dynesty.plotting as dplt
import emcee

from ped_data import MTSP_dataset
from ped_results import PedResult
import new_ped_models

parser = argparse.ArgumentParser("Digest TPA output data for use by TPA PED code")
parser.add_argument("--rundir", '-r', type=str, default='.', help="Directory for preprocessed data")
parser.add_argument("--outdir", '-o', type=str, default='.', help="Directory for output")
parser.add_argument("--model", "-m", type=str, nargs="+", default="Normal", help="On-pulse model(s) to use (mixture)")
parser.add_argument("--no-nulls", dest="nulls", action="store_false", help="Force nulling fraction to be zero")
parser.add_argument("--no-convolve", dest="convolve", action="store_false", help="Force disable convolving off-pulse")
#parser.add_argument("--emcee", action="store_true", help="run emcee")
parser.add_argument("--pdf", action='store_true', help='save plots as pdf')
parser.add_argument("--png", action='store_true', help='save plots as png')
args = parser.parse_args()

data = MTSP_dataset()
data.cont(os.path.join(args.rundir, "ped_data.npz"))

models = []
for modelname in args.model:
    m = getattr(new_ped_models, "PedModel_{}".format(modelname))
    print(m.name)
    models.append(m)

pedmodel = new_ped_models.PulseEnergyModel(data.onvals,
                                           data.offvals, nulls=args.nulls, onmodels=models, convolve_off=args.convolve)

print("Params:", pedmodel.param_names)
print("Ndata: ", len(data.onvals))

pedmodel.print_priors()

sampler = dynesty.NestedSampler(pedmodel.log_p_noprior, pedmodel.prior_transform, ndim=len(pedmodel.param_names))
sampler.run_nested()
results=sampler.results
try:
    weights = np.exp(results['logwt'] - results['logz'][-1])
except:
    weights = results['weights']
res = PedResult(args, pedmodel, data, results.samples,weights,results.logz[-1],results.logzerr[-1])
res.save()

