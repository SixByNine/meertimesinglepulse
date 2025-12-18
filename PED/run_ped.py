#!/usr/bin/env python
import os, sys

os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import numpy as np
import matplotlib
import os

if __name__ == "__main__":
    matplotlib.use('Agg')


import dynesty
import pymultinest

from ped_data import MTSP_dataset
from ped_results import PedResult,load_PedResult
import new_ped_models

parser = argparse.ArgumentParser("Run the TPA PED code for an input dataset and one given model")
parser.add_argument("--rundir", '-r', type=str, default='.', help="Directory for preprocessed data")
parser.add_argument("--outdir", '-o', type=str, default='.', help="Directory for output")
parser.add_argument("--model", "-m", type=str, nargs="+", default="Normal", help="On-pulse model(s) to use (mixture)")
parser.add_argument("--no-nulls", dest="nulls", action="store_false", help="Force nulling fraction to be zero")
parser.add_argument("--no-convolve", dest="convolve", action="store_false", help="Force disable convolving off-pulse")
#parser.add_argument("--emcee", action="store_true", help="run emcee")
parser.add_argument("--pdf", action='store_true', help='save plots as pdf')
parser.add_argument("--png", action='store_true', help='save plots as png')
parser.add_argument("--efac", action='store_true', help='Fit for an off pulse "efac"')
parser.add_argument("--replot-only","-P", action='store_true', help='Only replot results')
parser.add_argument("--benchmark", action='store_true', help='Run benchmark')
parser.add_argument("--dynesty", action='store_true', help='Run dynesty')
<<<<<<< Updated upstream
parser.add_argument("--flux", type=float, default=None, help="Flux density of the pulsar this observation")
parser.add_argument("--normalise", action='store_true', help="Normalise the on-pulse data to have mean 1")
=======
parser.add_argument("--moments-only",action='store_true')
>>>>>>> Stashed changes
args = parser.parse_args()

data = MTSP_dataset()
data.cont(os.path.join(args.rundir, "ped_data.npz"))

## I think we will have trouble if the off-pulse mean is not zero...

off_mean = np.mean(data.offvals)
data.offvals -= off_mean
data.onvals -= off_mean



models = []
for modelname in args.model:
    m = getattr(new_ped_models, "PedModel_{}".format(modelname))
    print(m.name)
    models.append(m)

pedmodel = new_ped_models.PulseEnergyModel(data.onvals,
                                           data.offvals, nulls=args.nulls, onmodels=models, convolve_off=args.convolve,
                                           use_efac=args.efac)

if args.benchmark:
    import time
    ndim=len(pedmodel.param_names)
    print("BENCHMARK - run 100 random samples from the prior")
    np.random.seed(seed=333333)
    x=0
    for i in range(100):
        p = pedmodel.prior_transform(np.random.random(ndim))
        x+=pedmodel.log_p(p)
    sys.exit(1)



print("Params:", pedmodel.param_names)
print("Ndata: ", len(data.onvals))

if not args.replot_only:

    if args.normalise:
        on_mean = np.mean(data.onvals)
        print("Normalising data by on-pulse mean ", on_mean)
        data.onvals /= on_mean
        data.offvals /= on_mean


    pedmodel.print_priors()

    use_multinest=False if args.dynesty else True
    use_dynesty=True if args.dynesty else False

    if use_multinest:
        prefix = os.path.join(args.outdir, "multinest","ped")
        os.makedirs(os.path.join(args.outdir, "multinest"), exist_ok=True)
        pymultinest.solve(pedmodel.log_p_noprior, pedmodel.prior_transform, n_dims=len(pedmodel.param_names), n_live_points=384,
                          outputfiles_basename=prefix, resume=False, verbose=True)
        a = pymultinest.Analyzer(n_params=len(pedmodel.param_names), outputfiles_basename=prefix)
        s = a.get_stats()
        print('    ln Z = %.1f +- %.1f' % (s['global evidence'], s['global evidence error']))
        samples = a.get_data()
        weights = a.get_data()[:, 0]
        res = PedResult(args, pedmodel, data, samples[:, 2:],weights,s['global evidence'],s['global evidence error'])

    if use_dynesty:
        sampler = dynesty.NestedSampler(pedmodel.log_p_noprior, pedmodel.prior_transform, ndim=len(pedmodel.param_names),nlive=384)
        sampler.run_nested()
        results=sampler.results
        try:
            weights = np.exp(results['logwt'] - results['logz'][-1])
        except:
            weights = results['weights']
        res = PedResult(args, pedmodel, data, results.samples,weights,results.logz[-1],results.logzerr[-1])
else:
    res = load_PedResult(args.outdir,args,data,pedmodel)
if args.moments_only:
    res.get_moments()
else:
    res.save()

