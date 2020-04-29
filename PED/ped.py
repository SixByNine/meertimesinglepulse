#!/usr/bin/env python

import os, sys

os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import numpy as np
import matplotlib

if __name__ == "__main__":
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import emcee
import corner
from multiprocessing import Pool

import nestle
from uncertainties import ufloat

from ped_models import PulseEnergyModel
from ped_data import MTSP_dataset


def ped(args):
    parser = argparse.ArgumentParser("Fit for Pulse Energy Distributions")
    parser.add_argument("--data", '-d', type=str, required=True, help="Path to data directory")
    parser.add_argument("--outdir", '-o', type=str, default='.', help="Out data path")
    parser.add_argument("--lognormal", "-L", action='store_true', help='fit for log-normal')
    parser.add_argument("--gamma", "-G", action='store_true', help='fit for gamma')
    parser.add_argument("--iG", action='store_true', help='fit for inv-gamma')
    parser.add_argument("--iGN", action='store_true', help='fit for inv-gamma + Normal')
    parser.add_argument("--LL", action='store_true', help='fit for log-normal + log-normal')
    parser.add_argument("--LN", action='store_true', help='fit for normal + log-normal')
    parser.add_argument("--NN", action='store_true', help='fit for normal + normal')
    parser.add_argument("--nulls", action='store_true', help='Allow Nulls')
    parser.add_argument("--off", action='store_true', help='Convolve with off-pulse')
    parser.add_argument("--nwalkers", '-W', type=int, default=32, help='emcee number of walkers')
    parser.add_argument("--nthread", '-t', type=int, default=1, help='emcee number of threads')
    parser.add_argument("--nsample", '-N', type=int, default=5000, help='emcee number of samples')
    parser.add_argument("--pdf", action='store_true', help='save plots as pdf')
    parser.add_argument("--png", action='store_true', help='save plots as png')
    parser.add_argument("--cont", action='store_true', help='Continue chain')
    parser.add_argument("--evidence", "-z", action='store_true', help='Compute evidence')
    parser.add_argument("--goodness", "-g", action='store_true', help='Compute goodness parameters')
    parser.add_argument("--prep", "-p", action='store_true', help='Prepare only, no run')
    parser.add_argument("--tpa", action='store_true', help='Run TPA analysis')
    parser.add_argument("--quiet", '-q', action='store_true', help='Make less output')
    parser.add_argument("--dont-even", action='store_true', help="Don't run emcee")
    args = parser.parse_args(args)

    if args.tpa:
        run_tpa(args)
    else:
        data = MTSP_dataset()

        if args.cont:
            data.cont(os.path.join(args.outdir, "data.npz"))
        else:
            if args.data.endswith(".npz"):
                data.cont(args.data)
            else:
                data.load(args.data)
        if args.prep:
            data.save(os.path.join(args.outdir, "data.npz"))
            sys.exit(0)

        model = PedModel(args)
        result = model(data)
        if args.evidence:
            result = model.evidence(result)

        if args.goodness:
            print(result.goodness_p_val())
        result.save()


def run_tpa(args):
    print("Run TPA analysis")
    data = MTSP_dataset()
    data.load(args.data)
    psr = data.psr
    utc = data.obsn
    npulse = len(data.onvals)
    outroot = args.outdir

    if args.cont:
        data.cont(os.path.join(outroot, psr, utc, "normal", "data.npz"))

    args.nulls = True
    args.off = True
    args.pdf = False
    args.png = True
    args.dont_even = True

    print("Normal")
    args.lognormal = False
    args.iG=False
    args.iGN=False
    args.gamma = False
    args.outdir = os.path.join(outroot, psr, utc, "normal")
    model = PedModel(args)
    result_normal = model.evidence(model(data))
    result_normal.model.print_priors()
    result_normal.goodness_p_val()
    result_normal.save()

    print("LogNormal")
    args.lognormal = True
    args.iG=False
    args.gamma = False
    args.outdir = os.path.join(outroot, psr, utc, "lognormal")
    model = PedModel(args)
    result_lognormal = model.evidence(model(data))
    result_lognormal.model.print_priors()
    result_lognormal.goodness_p_val()
    result_lognormal.save()

    print("invGamma")
    args.lognormal=False
    args.iG = True
    args.gamma = False
    args.outdir = os.path.join(outroot, psr, utc, "iG")
    model = PedModel(args)
    result_invgamma = model.evidence(model(data))
    result_invgamma.model.print_priors()
    result_invgamma.goodness_p_val()
    result_invgamma.save()

    print("LL")
    args.nwalkers *= 2
    args.nsample *= 2
    args.lognormal = False
    args.gamma = False
    args.iG=False
    args.LL = True
    args.LN = False
    args.NN = False

    args.outdir = os.path.join(outroot, psr, utc, "LL")
    model = PedModel(args)
    result_LL = model.evidence(model(data))
    result_LL.model.print_priors()
    result_LL.goodness_p_val()
    result_LL.save()

    print("iGN")
    args.lognormal = False
    args.gamma = False
    args.iG = False
    args.LL = False
    args.iGN = True
    args.LN = False
    args.NN = False

    args.outdir = os.path.join(outroot, psr, utc, "iGN")
    model = PedModel(args)
    result_iGN = model.evidence(model(data))
    result_iGN.model.print_priors()
    result_iGN.goodness_p_val()
    result_iGN.save()

    result_name=np.array(["N","L","iG","LL","iGN"])
    results = np.array([result_normal, result_lognormal, result_invgamma,result_LL,result_iGN])
    ev=np.array([r.logz for r in results])

    odds = ev-np.amax(ev)
    ii = np.argsort(odds)[::-1]
    result_best = results[ii[0]]

    log_odds = odds[ii][1]
    log_odds_e = np.sqrt(results[ii][0].logz_err**2 +results[ii][1].logz_err**2)
    accept = odds[ii] > -2

    pref_model = ",".join(result_name[ii][accept])



    with open(os.path.join(outroot, psr, utc, "res.tex"), 'w') as f:
        f.write("{} & {} & ${}$ &".format(psr.replace("-", "$-$"), utc, len(data.onvals)))
        sys.stdout.write("{:12s} {} {:4d} | ".format(psr, utc, len(data.onvals)))

        f.write("{:5s} & ${:L}$ & ${:.2g}$ & {:.1f}".format(pref_model, ufloat(log_odds, log_odds_e), result_best.pval,
                                                            result_best.rchisq))
        sys.stdout.write(
            "{:5s} {:5P} {:4.2g} {:4.1f}".format(pref_model, ufloat(log_odds, log_odds_e), result_best.pval,
                                                 result_best.rchisq))

        s = result_normal.get_samples_by_name("OnN0_mu")
        N_mu = ufloat(np.mean(s), np.std(s))
        s = np.power(10.0, result_normal.get_samples_by_name("OnN0_lSig"))
        N_sig = ufloat(np.mean(s), np.std(s))

        s = result_normal.get_samples_by_name("NullFrac")
        nullfrac = np.mean(s)
        nullfrac_sig = np.std(s)
        if nullfrac - 3 * nullfrac_sig < 0:
            nullfrac_limit = np.percentile(s, 95)
            nulltxt = "$<{:5.2g}$".format(nullfrac_limit)
            nulltxt2 = "<{:5.2g}     ".format(nullfrac_limit)
        else:
            nulltxt = "${:L}$".format(ufloat(nullfrac, nullfrac_sig))
            nulltxt2 = "{:5P}".format(ufloat(nullfrac, nullfrac_sig))

        f.write("& ${:L}$ & ${:L}$ & {}".format(N_mu, N_sig, nulltxt))
        sys.stdout.write("  |  {:8P} {:8P} {}".format(N_mu, N_sig, nulltxt2))

        s = result_lognormal.get_samples_by_name("OnLN0_mu")
        LN_mu = ufloat(np.mean(s), np.std(s))
        s = result_lognormal.get_samples_by_name("OnLN0_sig")
        LN_sig = ufloat(np.mean(s), np.std(s))

        s = result_lognormal.get_samples_by_name("NullFrac")
        nullfrac = np.mean(s)
        nullfrac_sig = np.std(s)
        if nullfrac - 3 * nullfrac_sig < 0:
            nullfrac_limit = np.percentile(s, 95)
            nulltxt = "$<{:5.2g}$".format(nullfrac_limit)
            nulltxt2 = "<{:5.2g}     ".format(nullfrac_limit)
        else:
            nulltxt = "${:L}$".format(ufloat(nullfrac, nullfrac_sig))
            nulltxt2 = "{:5P}".format(ufloat(nullfrac, nullfrac_sig))

        f.write("& ${:L}$ & ${:L}$ & {}".format(LN_mu, LN_sig, nulltxt))
        sys.stdout.write("  |  {:8P} {:8P} {}".format(LN_mu, LN_sig, nulltxt2))

        f.write("& ${}/{}$ \\\\\n".format(data.zapped, data.orig_npulse))
        sys.stdout.write("  |  {}/{}".format(data.zapped, data.orig_npulse))

        print(" ###")


class PedModel:
    def __init__(self, args):
        self.args = args

    def __call__(self, data):
        lognormal=0
        normal=1
        gamma=0
        invgamma=0
        if self.args.lognormal:
            lognormal = 1
            normal = 0
        elif self.args.gamma:
            lognormal=0
            normal=0
            gamma=1
        elif self.args.iG:
            lognormal = 0
            normal = 0
            invgamma = 1
        elif self.args.iGN:
            lognormal = 0
            normal = 1
            invgamma = 1
        elif self.args.LL:
            lognormal = 2
            normal = 0
        elif self.args.LN:
            lognormal = 1
            normal = 1
        elif self.args.NN:
            lognormal = 0
            normal = 2
        else:
            normal = 1
            lognormal = 0

        model = PulseEnergyModel(data.onvals,
                                 data.offvals,
                                 normal=normal,
                                 lognormal=lognormal,
                                 gamma=gamma,
                                 invgamma=invgamma,
                                 nulls=self.args.nulls,
                                 withoff=self.args.off)

        os.makedirs(self.args.outdir, exist_ok=True)
        if self.args.dont_even:
            result = PedResult(self.args, model, data, chainfile=None)
            self.result = result
            return result

        moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]

        with Pool(self.args.nthread) as pool:
            backend = emcee.backends.HDFBackend(os.path.join(self.args.outdir, "chain.h5"))
            if self.args.cont:
                print("Continue chain...")
                p0 = None
            else:
                p0 = model.sample_priors(self.args.nwalkers)
                backend.reset(self.args.nwalkers, model.nparam)

            sampler = emcee.EnsembleSampler(nwalkers=self.args.nwalkers,
                                            ndim=model.nparam,
                                            log_prob_fn=model.log_p,
                                            pool=pool,
                                            moves=moves,
                                            backend=backend)

            print("Run EMCEE")
            if not self.args.cont:
                # Do a bit of burn
                state = sampler.run_mcmc(initial_state=p0, nsteps=100, progress=False)
                p0 = state.coords
            progress = True
            if self.args.quiet:
                progress = False

            for state in sampler.sample(initial_state=p0, iterations=self.args.nsample, progress=progress):
                if sampler.iteration % 10:
                    continue
                i = np.argmin(sampler.acceptance_fraction)
                # state.log_prob[i] -= 1e99
                if sampler.iteration % 100:
                    continue
                print("Acceptance rate @ {}: {:.2f} {:.2f} {}".format(sampler.iteration,
                                                                      np.mean(sampler.acceptance_fraction),
                                                                      np.amin(sampler.acceptance_fraction), i),
                      flush=True)

            print("Done")

        result = PedResult(self.args, model, data, chainfile=os.path.join(self.args.outdir, "chain.h5"))
        self.result = result
        return result

    def evidence(self, result=None,use_vanilla_priors=False, overwrite_samples=False):
        if result == None:
            result = self.result

        if result.samples is None:
            use_vanilla_priors=True
            overwrite_samples=True
        upper=np.zeros(result.model.nparam)
        lower=np.zeros(result.model.nparam)
        if use_vanilla_priors:
            for i, p in enumerate(result.model.priors):
                upper[i] = p.hi
                lower[i] = p.lo
            pscale = upper - lower
        else:
            upper = np.percentile(result.samples, 95, axis=0)
            lower = np.percentile(result.samples, 5, axis=0)
            ipr = upper - lower
            upper = upper + 5 * ipr
            lower = lower - 5 * ipr
            for i, p in enumerate(result.model.priors):
                upper[i] = min(p.hi, upper[i])
                lower[i] = max(p.lo, lower[i])
            pscale = upper - lower

        def prior_transform(x):
            return pscale * x + lower

        callback = nestle.print_progress
        if self.args.quiet:
            callback = None

        print("Run Nested Sampler", flush=True)
        nresult = nestle.sample(result.model.log_p_noprior,
                                prior_transform,
                                result.model.nparam, callback=callback,
                                method='multi',
                                npoints=300)
        print("Done")

        result.logz = nresult.logz
        result.logz_err = nresult.logzerr
        print("\nlogz = {} ± {}".format(result.logz, result.logz_err))


        samp_like = np.concatenate((nresult.samples,nresult.logl.reshape(-1,1)),axis=1)
        samp_like = nestle.resample_equal(samp_like, nresult.weights)
        samples = samp_like[:,:-1]
        loglike = samp_like[:,-1]

        if overwrite_samples:
            result.samples = samples
            result.log_prob_samples = loglike

        fig = corner.corner(samples, labels=result.model.param_names, smooth=True)

        plt.suptitle(result.data.psr)
        result.savefig(fig, "nest")
        plt.close(fig)
        return result


class PedResult:
    def __init__(self, args, model, data, chainfile):
        self.args = args
        self.model = model
        self.data = data

        if chainfile is not None:
            self.reader = emcee.backends.HDFBackend(chainfile)
            self.tau = self.reader.get_autocorr_time(tol=0)
            #        self.burnin = int(20 * np.max(self.tau))
            self.thin = int(0.5 * np.min(self.tau))
            self.burnin = self.reader.iteration // 4
            print("thin={}, burn={}".format(self.thin, self.burnin))
            self.acceptance_fraction = self.reader.accepted / float(self.reader.iteration)

            self.samples = self.reader.get_chain(discard=self.burnin, flat=True, thin=self.thin)
            self.log_prob_samples = self.reader.get_log_prob(discard=self.burnin, flat=True, thin=self.thin)
        else:
            self.samples=None
            self.reader=None
        self.logz = None
        self.pval = None
        self.param_names = self.model.param_names

        self.on_edges, self.off_edges = self.compute_edges()

    def get_samples_by_name(self, pname):
        return self.samples[:, self.param_names == pname]

    def save(self):
        os.makedirs(self.args.outdir, exist_ok=True)

        with open(os.path.join(self.args.outdir, "result.txt"), 'w') as f:
            f.write("#")
            for p in self.model.param_names:
                f.write("{:>12s} ".format(p))
                f.write("{:>12s} ".format(p + "_e"))
            if self.pval is not None:
                f.write("{:>6s} {:>6s} {:>6s} ".format("p-val_T", "p-val_L", "rchisq"))
            if self.args.nulls:
                f.write("{:>6s} {:>6s} ".format("Null95", "Null5"))

            if self.logz is not None:
                f.write("{:>12s} {:>12s}".format("logZ", "logZ_e"))
            f.write("\n")

            for i, p in enumerate(self.model.param_names):
                f.write("{:12g} ".format(np.mean(self.samples[:, i])))
                f.write("{:12g} ".format(np.std(self.samples[:, i])))
            if self.pval is not None:
                f.write("{:6.2g} {:6.2g} {:6.3g} ".format(self.pval, self.pval2, self.rchisq))
            if self.args.nulls:
                n5 = np.percentile(self.samples[:, self.model.param_names == "NullFrac"], 5)
                n95 = np.percentile(self.samples[:, self.model.param_names == "NullFrac"], 95)
                f.write("{:6.3g} {:6.3g} ".format(n95, n5))
            if self.logz is not None:
                f.write("{:12g} {:12g}".format(self.logz, self.logz_err))

            f.write("\n")

        self.data.save(self.args.outdir)
        print("Nsamples = {}".format(len(self.samples)))
        self.chain_plot()
        self.corner_plot()
        self.hist_plot()
        self.data_plot()
        self.prof_plot()

    def compute_edges(self):
        initial_edges = np.histogram_bin_edges(np.concatenate([self.data.onvals, self.data.offvals]), bins=100)
        count = 0
        edges = [initial_edges[0]]
        h, _ = np.histogram(self.data.onvals, bins=initial_edges)
        for i, v in enumerate(h):
            count += v
            if count > 10:
                edges.append(initial_edges[i + 1])
                count = 0
        if count > 0:
            edges.append(initial_edges[-1])
        on_edges = np.array(edges)
        off_edges = np.histogram_bin_edges(self.data.offvals, bins='auto')
        return on_edges, off_edges

    def prof_plot(self):
        fig = plt.figure(figsize=(6, 6))
        x = np.arange(len(self.data.avgpulse))
        plt.plot(x, self.data.avgpulse)
        plt.plot(x[self.data.onmask], self.data.avgpulse[self.data.onmask], label='ON')
        plt.plot(x[self.data.offmask], self.data.avgpulse[self.data.offmask], label='OFF')
        plt.legend()
        self.savefig(fig, "prof")
        plt.close(fig)

    def data_plot(self):
        fig = plt.figure(figsize=(12, 8))
        plt.subplot(211)
        plt.plot(self.data.onvals)
        plt.ylabel("OnData")
        plt.subplot(212)
        plt.plot(self.data.offvals)
        plt.ylabel("OffData")
        self.savefig(fig, "data")
        plt.close(fig)

    def corner_plot(self):
        fig = corner.corner(self.samples, labels=self.model.param_names, smooth=True)
        plt.suptitle(self.data.psr)
        self.savefig(fig, "corner")
        plt.close(fig)

    def chain_plot(self):
        fig = plt.figure(figsize=(8, 9))
        plt.suptitle(self.data.psr)
        for i in range(self.model.nparam):
            plt.subplot(self.model.nparam, 1, i + 1)
            plt.plot(self.samples[:, i], 'x')
            plt.ylabel(self.model.param_names[i])
        self.savefig(fig, "chain")
        plt.close(fig)

    def hist_plot(self):

        samples = self.samples
        m = self.model

        if self.args.nulls:
            # This part really needs to be elsewhere.
            nullfrac = np.mean(self.samples[:, m.param_names == "NullFrac"])
            nullfrac_sig = np.std(self.samples[:, m.param_names == "NullFrac"])
            if nullfrac - 3 * nullfrac_sig < 0:
                nullfrac_limit = np.percentile(samples[:, m.param_names == "NullFrac"], 95)
                nulltxt = "Nfrac < {:.2g}\n(< {:.1f} pulse)".format(nullfrac_limit,
                                                                    nullfrac_limit * len(self.data.onvals))
            else:
                nulltxt = "Nfrac {:.2g} +/- {:.2g}".format(nullfrac, nullfrac_sig)

        fig = plt.figure()

        x = np.linspace(min(self.on_edges[0], self.off_edges[0]), max(self.on_edges[-1], self.on_edges[-1]), 1000)

        ax1 = plt.subplot(111)

        print(self.on_edges)

        n, _, _ = ax1.hist(self.data.onvals, color='gray', alpha=0.7, histtype='bar', edgecolor='k', density=True,
                           bins=self.on_edges, label='Data on-pulse')

        plt.title(self.data.psr)
        plt.ylim(0, np.amax(n) * 2)
        plt.ylabel("Density")
        plt.xlabel("Intensity")
        plt.xlabel("Pulse Intensity")
        plt.ylabel("Density")
        ax1.hist(self.data.offvals, color='cyan', histtype='bar', edgecolor='lightblue', alpha=0.7, density=True, bins=self.off_edges,
                 label="Data off-pulse")

        if self.args.nulls:
            plt.text(0.02, 0.98, nulltxt, transform=ax1.transAxes, verticalalignment='top')
        labels = ['Model on-pulse', 'Intrinsic dist', 'Nulls', 'Model off-pulse']

        maxlike = np.argmax(self.log_prob_samples)
        dualon = len(m.on_models) > 1

        for sample in samples[np.random.choice(len(samples), 32)]:
            onpdf, offpdf = m.pdf(sample, x)

            if self.args.nulls:
                nfrac = sample[m.param_names == "NullFrac"]
            else:
                nfrac = 0

            if dualon:
                afrac = sample[m.param_model == "Frac"]
                pdf2 = (1.0 - nfrac) * afrac * m.on_models[0].under_pdf(sample, x)
                pdf2 += (1.0 - nfrac) * (1 - afrac) * m.on_models[1].under_pdf(sample, x)
            else:
                pdf2 = (1.0 - nfrac) * m.on_models[0].under_pdf(sample, x)

            pdf3 = m.off_model.pdf(sample, x) * nfrac

            ax1.plot(x, onpdf, color='r', alpha=0.2, label=labels[0],zorder=3)
            ax1.plot(x, pdf2, color='g', alpha=0.2, label=labels[1],zorder=2)
            if self.args.nulls:
                ax1.plot(x, pdf3, color='orange', alpha=0.2, label=labels[2],zorder=2)

            ax1.plot(x, offpdf, color='cornflowerblue', alpha=0.2, label=labels[3],zorder=2)
            labels = [None] * len(labels)

        sample = samples[maxlike]
        onpdf, offpdf = m.pdf(sample, x)
        if self.args.nulls:
            nfrac = sample[m.param_names == "NullFrac"]
        else:
            nfrac = 0

        if dualon:
            afrac = sample[m.param_model == "Frac"]
            pdf2 = (1.0 - nfrac) * afrac * m.on_models[0].under_pdf(sample, x)
            pdf2 += (1.0 - nfrac) * (1 - afrac) * m.on_models[1].under_pdf(sample, x)
        else:
            pdf2 = m.on_models[0].under_pdf(sample, x) * (1 - nfrac)
        pdf3 = m.off_model.pdf(sample, x) * nfrac
        ax1.plot(x, onpdf, color='r', alpha=0.2, label=labels[0],zorder=5)
        ax1.plot(x, pdf2, color='g', alpha=0.2, label=labels[1],zorder=4)
        if self.args.nulls:
            ax1.plot(x, pdf3, color='orange', alpha=0.2, label=labels[2],zorder=4)
        ax1.plot(x, offpdf, color='cornflowerblue', alpha=0.2, label=labels[3],zorder=4)

        leg = plt.legend(loc='upper right')
        for l in leg.get_lines():
            l.set_alpha(1)

        self.savefig(fig, "hist")
        plt.close(fig)

    def savefig(self, fig, name):
        if self.args.png:
            fig.savefig(os.path.join(self.args.outdir, "{}.png").format(name))
        if self.args.pdf:
            fig.savefig(os.path.join(self.args.outdir, "{}.pdf").format(name))

    def goodness_p_val(self, npostdraw=128, nsampdraw=16):

        samples = self.samples
        imaxlike = np.argmax(self.log_prob_samples)
        Ty = []  # T statistic
        Ly = []  # L statistic

        edges = self.on_edges

        bw = len(self.data.onvals) * (edges[1:] - edges[:-1])

        # Use this to stop errors going to zero, just in case.
        def qsum(a, b):
            return np.sqrt(np.power(a, 2) + np.power(b, 2))

        N = 1e-6

        h_d, _ = np.histogram(self.data.onvals, bins=edges, density=True)
        nbin = len(h_d)

        xpos = np.linspace(edges[0], edges[-1], 1000)

        pdf = self.model.pdf_on(samples[imaxlike], xpos)
        m = np.zeros(nbin)

        for i in range(nbin):
            mask = np.logical_and(edges[i] < xpos, xpos < edges[i + 1])
            m[i] += np.mean(pdf[mask])

        err = np.sqrt(m / bw)
        Td = np.sum((np.power(h_d - m, 2) / qsum(err ** 2, N)))

        hvals = np.zeros((npostdraw * nsampdraw, nbin))

        j = 0
        for sample in samples[np.random.choice(len(samples), npostdraw)]:
            yon = self.model.draw_on(sample, nsampdraw)

            pdf = self.model.pdf_on(sample, xpos)
            m = np.zeros(nbin)
            for i in range(len(edges) - 1):
                mask = np.logical_and(edges[i] < xpos, xpos < edges[i + 1])
                m[i] += np.mean(pdf[mask])

            err = np.sqrt(m / bw)

            for i in range(nsampdraw):
                new_model = self.model.copy(yon[i], self.data.offvals)
                Ly.append(new_model.log_p(sample))

                h, _ = np.histogram(yon[i], bins=edges, density=True)

                Ty.append(np.sum((np.power(h - m, 2) / qsum(err ** 2, N))))

                hvals[j] = h
                j += 1

        Ld = self.log_prob_samples[imaxlike]
        for i, L in enumerate(sorted(Ly)):
            if Ld < L:
                break

        p = i / float(nsampdraw * npostdraw)
        self.pval2 = p

        for i, T in enumerate(sorted(Ty)):
            if Td < T:
                break
        p = 1.0 - i / float(nsampdraw * npostdraw)
        self.pval = p

        err = qsum(np.std(hvals, axis=0), N)
        mean = np.mean(hvals, axis=0)

        bc = (edges[1:] + edges[:-1]) / 2

        bw = (edges[1:] - edges[:-1])

        chisq = np.sum(np.power(h_d - mean, 2) / err ** 2)
        self.rchisq = chisq / nbin

        fig = plt.figure(figsize=(14,5))
        ax1 = plt.subplot(121)
        plt.step(edges, np.concatenate(([0], h_d)))
        plt.errorbar(bc, mean, yerr=err, xerr=bw / 2, marker='.', ls='none')
        plt.text(0.02, 0.98, "Chisq = {:.2g} / {:.2g}\np ~ {:.2g}".format(chisq, self.rchisq, self.pval),
                 transform=ax1.transAxes, verticalalignment='top')

        ax1 = plt.subplot(122)
        plt.ylabel("Normalised deviation")
        plt.errorbar(bc, (h_d - mean)/err, yerr=1, xerr=bw / 2, marker='.', ls='none')
        plt.text(0.02, 0.98, "Chisq = {:.2g} / {:.2g}\np ~ {:.2g}".format(chisq, self.rchisq, self.pval),
                 transform=ax1.transAxes, verticalalignment='top')

        self.savefig(fig, "chisq")
        plt.close(fig)

        return self.pval, self.rchisq


if __name__ == "__main__":
    ped(sys.argv[1:])
