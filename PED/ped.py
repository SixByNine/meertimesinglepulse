#!/usr/bin/env python

import os,sys
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import emcee
import corner
from multiprocessing import Pool

import nestle

from ped_models import PulseEnergyModel
from ped_data import MTSP_dataset


def ped(args):
    parser = argparse.ArgumentParser("Fit for Pulse Energy Distributions")
    parser.add_argument("--data",'-d', type=str, required=True, help="Path to data directory")
    parser.add_argument("--outdir",'-o', type=str, default='.', help="Out data path")
    parser.add_argument("--lognormal","-L", action='store_true', help='fit for log-normal')
    parser.add_argument("--nulls", action='store_true', help='Allow Nulls')
    parser.add_argument("--off", action='store_true', help='Convolve with off-pulse')
    parser.add_argument("--nwalkers", '-W', type=int, default=32, help='emcee number of walkers')
    parser.add_argument("--nthread", '-t', type=int, default=1, help='emcee number of threads')
    parser.add_argument("--nsample", '-N', type=int, default=5000, help='emcee number of samples')
    parser.add_argument("--pdf", action='store_true', help='save plots as pdf')
    parser.add_argument("--png", action='store_true', help='save plots as png')
    parser.add_argument("--cont", action='store_true', help='Continue chain')
    parser.add_argument("--evidence","-z", action='store_true', help='Compute evidence')
    parser.add_argument("--prep","-p", action='store_true', help='Prepare only, no run')
    args=parser.parse_args(args)


    data = MTSP_dataset()

    if args.cont:
        data.cont(os.path.join(args.outdir,"data.npz"))
    else:
        if args.data.endswith(".npz"):
            data.cont(args.data)
        else:
            data.load(args.data)
    if args.prep:
        data.save(os.path.join(args.outdir,"data.npz"))
        sys.exit(0)

    model = PedModel(args)
    result = model(data)
    if args.evidence:
        result = model.evidence(result)
    result.save()


class PedModel:
    def __init__(self, args):
        self.args=args

    def __call__(self, data):
        if self.args.lognormal:
            lognormal=1
            normal=0
        else:
            normal=1
            lognormal=0

        model = PulseEnergyModel(data.onvals,
                data.offvals,
                normal=normal,
                lognormal=lognormal,
                nulls=self.args.nulls,
                withoff=self.args.off)

        moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]

        with Pool(self.args.nthread) as pool:
            backend = emcee.backends.HDFBackend(os.path.join(self.args.outdir,"chain.h5"))
            if self.args.cont:
                print("Continue chain...")
                p0=None
            else:
                p0 = model.sample_priors(self.args.nwalkers)
                backend.reset(self.args.nwalkers,model.nparam)

            sampler=emcee.EnsembleSampler(nwalkers=self.args.nwalkers,
                    ndim=model.nparam,
                    log_prob_fn=model.log_p,
                    pool=pool,
                    moves=moves,
                    backend=backend)
            state = sampler.run_mcmc(initial_state=p0,nsteps=self.args.nsample,progress=True)


        result=PedResult(self.args, model, data, chainfile=os.path.join(self.args.outdir,"chain.h5"))
        self.result=result
        return result


    def evidence(self,result=None):
        if result==None:
            result=self.result
        upper = np.percentile(result.samples,95, axis=0)
        lower = np.percentile(result.samples,5, axis=0)
        ipr = upper-lower
        upper = upper + 5*ipr
        lower = lower - 5*ipr
        for i,p in enumerate(result.model.priors):
            upper[i] = min(p.hi, upper[i])
            lower[i] = max(p.lo, lower[i])
        pscale = upper-lower

        def prior_transform(x):
            return pscale*x + lower
        nresult = nestle.sample(result.model.log_p_noprior,
                prior_transform,
                result.model.nparam,callback=nestle.print_progress)

        result.logz = nresult.logz
        result.logz_err = nresult.logzerr
        print("\nlogz = {} ± {}".format(result.logz,result.logz_err))
        return result



class PedResult:
    def __init__(self,args, model, data, chainfile):
        self.args=args
        self.model=model
        self.data=data
        self.reader = emcee.backends.HDFBackend(chainfile)
        self.tau = self.reader.get_autocorr_time(tol=0)
#        self.burnin = int(20 * np.max(self.tau))
        self.thin = int(0.5 * np.min(self.tau))
        self.burnin = self.reader.iteration // 4
        print("thin={}, burn={}".format(self.thin, self.burnin))
        self.acceptance_fraction = self.reader.accepted/float(self.reader.iteration)

        self.samples = self.reader.get_chain(discard=self.burnin, flat=True, thin=self.thin)
        self.log_prob_samples = self.reader.get_log_prob(discard=self.burnin, flat=True, thin=self.thin)
        self.logz=None


    def save(self):
        os.makedirs(self.args.outdir,exist_ok=True)

        with open(os.path.join(self.args.outdir,"result.txt"),'w') as f:
            f.write("#")
            for p in self.model.param_names:
                f.write("{:>12s} ".format(p))
                f.write("{:>12s} ".format(p+"_e"))
            if self.logz is not None:
                f.write("{:>12s} {:>12s}\n ".format("logZ","logZ_e"))

            for i,p in enumerate(self.model.param_names):
                f.write("{:12g} ".format(np.mean(self.samples[i,:])))
                f.write("{:12g} ".format(np.std(self.samples[i,:])))
            
            if self.logz is not None:
                f.write("{:12g} {:12g}\n".format(self.logz, self.logz_err))



        self.data.save(self.args.outdir)
        print("Nsamples = {}".format(len(self.samples)))
        self.chain_plot()
        self.corner_plot()
        self.hist_plot()

    def corner_plot(self):
        fig = corner.corner(self.samples,labels=self.model.param_names,smooth=True)
        plt.suptitle(self.data.psr)
        self.savefig(fig, "corner")
        plt.close(fig)

    def chain_plot(self):
        fig = plt.figure(figsize=(8,9))
        plt.suptitle(self.data.psr)
        for i in range(self.model.nparam):
            plt.subplot(self.model.nparam,1,i+1)
            plt.plot(self.samples[:,i],'x')
            plt.ylabel(self.model.param_names[i])
        self.savefig(fig,"chain")
        plt.close(fig)

    def hist_plot(self):

        samples = self.samples
        m = self.model

        if self.args.nulls:
            # This part really needs to be elsewhere.
            nullfrac = np.mean(self.samples[:,m.param_names=="NullFrac"])
            nullfrac_sig = np.std(self.samples[:,m.param_names=="NullFrac"])
            if nullfrac - 3*nullfrac_sig < 0:
                nullfrac_limit = np.percentile(samples[:,m.param_names=="NullFrac"],95)
                nulltxt="Nfrac < {:.2g}\n(< {:.1f} pulse)".format(nullfrac_limit,nullfrac_limit*len(self.data.onvals))
            else:
                nulltxt="Nfrac {:.2g} +/- {:.2g}".format(nullfrac,nullfrac_sig)


        fig = plt.figure()
        edges = np.histogram_bin_edges(np.concatenate([self.data.onvals,self.data.offvals]),bins=128)

        dx = edges[1]-edges[0]

        x = np.linspace(edges[0]-1*dx,edges[-1]+1*dx,10000)

        ax1 = plt.subplot(111)

        n,_,_ = ax1.hist(self.data.onvals, color='k', alpha=0.5, density=True, bins=edges,label='On Hist')

        plt.title(self.data.psr)
        plt.ylim(0,np.amax(n)*2)
        plt.ylabel("Density")
        plt.xlabel("Intensity")
        plt.xlabel("Pulse Intensity")
        plt.ylabel("Density")
        ax1.hist(self.data.offvals, color='blue', alpha=0.5, density=True, bins=edges,label="Off Hist")

        if self.args.nulls:
            plt.text(0.02,0.98,nulltxt,transform=ax1.transAxes, verticalalignment='top')
        labels=['Onpulse dist','Pulsar Intensity','Nulls','Offpulse dist']
        maxlike = np.argmax(self.log_prob_samples)

        for sample in samples[np.random.choice(len(samples),32)]:
            onpdf, offpdf = m.pdf(sample,x)

            if self.args.nulls:
                nfrac=sample[m.param_names=="NullFrac"]
            else:
                nfrac=0

            pdf2 = (1.0-nfrac)* m.on_models[0].under_pdf(sample,x)
            pdf3 = m.off_model.pdf(sample,x)*nfrac

            ax1.plot(x,onpdf,color='r',alpha=0.15, label=labels[0])
            ax1.plot(x,pdf2,color='g',alpha=0.15, label=labels[1])
            if self.args.nulls:
                ax1.plot(x,pdf3,color='orange', alpha=0.15, label=labels[2])

            ax1.plot(x,offpdf,color='lightblue', alpha=0.15,label=labels[3])
            labels=[None]*len(labels)

        sample = samples[maxlike]
        onpdf, offpdf = m.pdf(sample,x)
        if self.args.nulls:
            nfrac=sample[m.param_names=="NullFrac"]
        else:
            nfrac=0
        pdf2 = m.on_models[0].under_pdf(sample,x)*(1-nfrac)
        pdf3 = m.off_model.pdf(sample,x)*nfrac    
        ax1.plot(x,onpdf,color='r',alpha=0.9, label=labels[0])
        ax1.plot(x,pdf2,color='g',alpha=0.9, label=labels[1])
        if self.args.nulls:
            ax1.plot(x,pdf3,color='orange', alpha=0.9, label=labels[2])
        ax1.plot(x,offpdf,color='lightblue', alpha=0.9,label=labels[3])

        leg = plt.legend(loc='upper right')
        for l in leg.get_lines():
            l.set_alpha(1)

        self.savefig(fig,"hist")
        plt.close(fig)


    def savefig(self, fig, name):
        if self.args.png:
            fig.savefig(os.path.join(self.args.outdir,"{}.png").format(name))
        if self.args.pdf:
            fig.savefig(os.path.join(self.args.outdir,"{}.pdf").format(name))



if __name__=="__main__":
    ped(sys.argv[1:])
