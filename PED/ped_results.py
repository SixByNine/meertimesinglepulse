import sys, os
import numpy as np
import matplotlib.pyplot as plt
import dynesty
import dynesty.plotting as dplt
import new_ped_models


def load_PedResult(loaddir,args,data,model):
    d = np.load(os.path.join(loaddir, "results.npz"))
    samples=d['samples']
    weights=d['weights']
    logz,logz_err = d['logz']
    return PedResult(args,model,data,samples,weights,logz,logz_err)

class PedResult:
    def __init__(self, args, model, data, samples, weights, logz, logz_err):
        self.args = args
        self.model = model
        self.data = data
        self.samples = samples
        self.weights = weights
        self.logz = logz
        self.logz_err = logz_err
        self.pval = None

        self.on_edges, self.off_edges = self.compute_edges()

    def get_samples_by_name(self, pname):
        return self.samples[:, self.param_names == pname]


    def save(self):
        os.makedirs(self.args.outdir, exist_ok=True)
        self.snr_tests()
        self.goodness_p_val()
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
            f.write(" {:>6s}".format("nzap"))
            f.write(" {:>6s}".format("ngood"))
            f.write(" {:>6s}".format("ngtoff"))
            f.write(" {:>6s}".format("int3s"))
            f.write(" {:>6s}".format("act3s"))
            f.write("\n")

            mu, cov = dynesty.utils.mean_and_cov(self.samples, self.weights)
            sig = np.sqrt(np.diag(cov))
            for i, p in enumerate(self.model.param_names):
                f.write("{:12g} ".format(mu[i]))
                f.write("{:12g} ".format(sig[i]))
            if self.pval is not None:
                f.write("{:6.2g} {:6.2g} {:6.3g} ".format(self.pval, 0.0, self.rchisq))
            if self.args.nulls:
                m = self.model.on_model.param_mask
                n5 = dynesty.utils.quantile(self.samples[:, m][:, 0], 0.05, weights=self.weights)[0]
                n95 = dynesty.utils.quantile(self.samples[:, m][:, 0], 0.95, weights=self.weights)[0]
                f.write("{:6.3g} {:6.3g} ".format(n95, n5))
            if self.logz is not None:
                f.write("{:12g} {:12g}".format(self.logz, self.logz_err))
            f.write(" {:6d}".format(self.data.zapped))
            f.write(" {:6d}".format(len(self.data.onvals)))
            f.write(" {:6d}".format(np.sum(self.data.onvals > np.percentile(self.data.offvals, 99))))
            f.write(" {:6.4f}".format(self.intrinsic_frac_gt_3sig))
            f.write(" {:6.4f}".format(self.actual_frac_gt_3sig))
            f.write("\n")

        self.data.save(self.args.outdir)
        np.savez_compressed(os.path.join(self.args.outdir, "results.npz"), samples=self.samples, weights=self.weights,
                            logz=[self.logz, self.logz_err])
        print("Nsamples = {}".format(len(self.samples)))
        # self.chain_plot()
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
        plt.plot(self.data.offvals)
        plt.ylabel("OnData")
        plt.subplot(212)
        plt.plot(self.data.offvals)
        plt.ylabel("OffData")
        self.savefig(fig, "data")
        plt.close(fig)

    def corner_plot(self):
        res = {'samples': self.samples, 'weights': self.weights}
        fig,ax = dplt.cornerplot(res, labels=self.model.param_names)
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

        samples = dynesty.utils.resample_equal(self.samples, self.weights)
        m = self.model
        nulltxt = ""
        if self.args.nulls:
            # This part really needs to be elsewhere.

            mu, cov = dynesty.utils.mean_and_cov(self.samples, self.weights)
            sig = np.sqrt(np.diag(cov))

            nullfrac = mu[m.on_model.param_mask][0]
            nullfrac_sig = sig[m.on_model.param_mask][0]
            if nullfrac - 3 * nullfrac_sig < 0:
                nullfrac_limit = dynesty.utils.quantile(self.samples[:, m.on_model.param_mask][:, 0], 0.95,
                                                        weights=self.weights)[0]
                nulltxt = "Nfrac < {:.2g}\n(< {:.1f} pulse)".format(nullfrac_limit,
                                                                    nullfrac_limit * len(self.data.onvals))
            else:
                nulltxt = "Nfrac {:.2g} +/- {:.2g}".format(nullfrac, nullfrac_sig)

        fig = plt.figure()

        x = np.linspace(min(self.on_edges[0], self.off_edges[0]), max(self.on_edges[-1], self.on_edges[-1]), 1000)

        ax1 = plt.subplot(111)

        print(self.on_edges)

        n, _, _ = ax1.hist(self.data.onvals, color='gray', alpha=0.7, histtype='bar', edgecolor='k', density=True,
                           bins=self.on_edges, label='Data on-pulse',zorder=2)

        plt.title(self.data.psr)
        plt.ylim(0, np.amax(n) * 2)
        plt.ylabel("Density")
        plt.xlabel("Intensity")
        plt.xlabel("Pulse Intensity")
        plt.ylabel("Density")
        ax1.hist(self.data.offvals, color='cyan', histtype='bar', edgecolor='lightblue', alpha=0.7, density=True,
                 bins=self.off_edges,
                 label="Data off-pulse",zorder=1)

        if self.args.nulls:
            plt.text(0.02, 0.98, nulltxt, transform=ax1.transAxes, verticalalignment='top')

        def underpdf(model, sample, x):
            if isinstance(model, new_ped_models.PedModel_ConvolveOffPulse):
                return model.underModel.pdf(sample, x)
            else:
                return model.pdf(sample, x)

        def plotsample(sample, a, z, labels):
            onpdf, offpdf = m.pdf(sample, x)

            ## Offpulse
            ax1.plot(x, offpdf, color='cornflowerblue', alpha=a, label=labels[3], zorder=2 + z)

            next_model = m.on_model
            if self.args.nulls:
                nfrac = sample[next_model.param_mask][0]
                next_model = next_model.modelB
            else:
                nfrac = 0
            if isinstance(next_model,new_ped_models.PedModel_ConvolveOffPulse):
                next_model = next_model.underModel

            if isinstance(next_model, new_ped_models.PedModel_Mix2):
                ## we have two onpulse models
                afrac = sample[next_model.param_mask][0]

                if isinstance(next_model.modelA, new_ped_models.PedModel_Mix2):
                    cfrac = sample[next_model.modelA.param_mask][0]
                    ## three models
                    pdf2 = (1.0 - nfrac) * afrac * cfrac * underpdf(next_model.modelA.modelA, sample, x)
                    ax1.plot(x, pdf2, color='darkgreen', alpha=a, label=labels[1], zorder=2 + z)

                    pdf2 = (1.0 - nfrac) * afrac * (1.0-cfrac) * underpdf(next_model.modelA.modelB, sample, x)
                    ax1.plot(x, pdf2, color='g', alpha=a, label=labels[1], zorder=2 + z)

                    pdf2 = (1.0 - nfrac) * (1 - afrac) * underpdf(next_model.modelB, sample, x)
                    ax1.plot(x, pdf2, color='lightgreen', alpha=a, label=None, zorder=2 + z)
                else:
                    pdf2 = (1.0 - nfrac) * afrac * underpdf(next_model.modelA, sample, x)
                    ax1.plot(x, pdf2, color='g', alpha=a, label=labels[1], zorder=2 + z)
                    pdf2 = (1.0 - nfrac) * (1 - afrac) * underpdf(next_model.modelB, sample, x)
                    ax1.plot(x, pdf2, color='lightgreen', alpha=a, label=None, zorder=2 + z)
            else:
                pdf2 = (1.0 - nfrac) * underpdf(next_model, sample, x)
                ax1.plot(x, pdf2, color='g', alpha=a, label=labels[1], zorder=2 + z)
            pdf3 = m.off_model.pdf(sample, x) * nfrac

            ax1.plot(x, onpdf, color='r', alpha=a, label=labels[0], zorder=3 + z)
            if self.args.nulls:
                ax1.plot(x, pdf3, color='orange', alpha=a, label=labels[2], zorder=2 + z)

        # dualon = len(m.on_models) > 1
        labels = ['Model on-pulse', 'Intrinsic dist', 'Nulls', 'Model off-pulse']
        for sample in samples[np.random.choice(len(samples), 32)]:
            plotsample(sample, 0.2, 1, labels)
            labels = [None] * len(labels)

        sample = samples[-1]
        plotsample(sample, 0.2, 3, labels)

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

    def snr_tests(self):
        def underpdf(model, sample, x):
            if isinstance(model, new_ped_models.PedModel_ConvolveOffPulse):
                return model.underModel.pdf(sample, x)
            else:
                return model.pdf(sample, x)
        m=self.model
        x = np.linspace(min(self.on_edges[0], self.off_edges[0])*3, max(self.on_edges[-1], self.on_edges[-1])*3, 16364)
        dx=x[1]-x[0]
        samples = dynesty.utils.resample_equal(self.samples, self.weights)
        v=[]
        on = m.on_model
        if self.args.nulls:
            on = on.modelB ## get the non-nulling distribution...
        for sample in samples[np.random.choice(len(samples), 32)]:
            off_cdf = np.cumsum(m.off_model.pdf(sample,x))*dx
            i3sig = np.argmin(np.abs(off_cdf-0.99865))

            on_intrinsic_cdf =np.cumsum(underpdf(on,sample,x))*dx
            print(i3sig,off_cdf[-1],on_intrinsic_cdf[-1],on_intrinsic_cdf[i3sig])
            v.append(1.0-on_intrinsic_cdf[i3sig])
        self.intrinsic_frac_gt_3sig = np.mean(v)
        self.actual_frac_gt_3sig = np.sum(self.data.onvals>x[i3sig])






    def goodness_p_val(self, npostdraw=128, nsampdraw=16):
        last_sample = self.samples[-1]
        samples = dynesty.utils.resample_equal(self.samples, self.weights)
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

        pdf = self.model.pdf_on(last_sample, xpos)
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
                h, _ = np.histogram(yon[i], bins=edges, density=True)

                Ty.append(np.sum((np.power(h - m, 2) / qsum(err ** 2, N))))

                hvals[j] = h
                j += 1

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

        fig = plt.figure(figsize=(14, 5))
        ax1 = plt.subplot(121)
        plt.step(edges, np.concatenate(([0], h_d)))
        plt.errorbar(bc, mean, yerr=err, xerr=bw / 2, marker='.', ls='none')
        plt.text(0.02, 0.98, "Chisq = {:.2g} / {:.2g}\np ~ {:.2g}".format(chisq, self.rchisq, self.pval),
                 transform=ax1.transAxes, verticalalignment='top')

        ax1 = plt.subplot(122)
        plt.ylabel("Normalised deviation")
        plt.errorbar(bc, (h_d - mean) / err, yerr=1, xerr=bw / 2, marker='.', ls='none')
        plt.text(0.02, 0.98, "Chisq = {:.2g} / {:.2g}\np ~ {:.2g}".format(chisq, self.rchisq, self.pval),
                 transform=ax1.transAxes, verticalalignment='top')

        self.savefig(fig, "chisq")
        plt.close(fig)

        return self.pval, self.rchisq


