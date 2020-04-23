from scipy import stats, interpolate
import sys
import numpy as np


class Prior:

    def log_p(self, p):
        pass

    def sample(self):
        pass

    def __call__(self, p):
        self.log_p(p)


class UniformPrior(Prior):
    def __init__(self, lo, hi):
        self.lo = lo
        self.hi = hi
        self.val = -np.log(hi - lo)

    def log_p(self, p):
        if self.lo < p < self.hi:
            return self.val
        else:
            return -np.inf

    def sample(self, shape=None):
        return np.random.uniform(self.lo, self.hi, shape)

    def __str__(self):
        return "{}->{}".format(self.lo, self.hi)

    def __repr__(self):
        return self.__str__()


class model_invgamma_withoff:
    def __init__(self, data, param_mask, off_mean, off_sigma):
        self.data = data
        self.param_mask = param_mask
        self.off_mean = off_mean
        self.off_sigma = off_sigma

        xx = np.amax(data) + 10 * off_sigma
        self.x = np.linspace(-xx, xx, 1000)

        norm = 1.0 / (np.sqrt(2 * np.pi) * off_sigma)
        self.dx = self.x[1] - self.x[0]
        self.off_pdf = norm * np.exp(-0.5 * np.power((self.x - off_mean) / off_sigma, 2)) * self.dx

    def set_priors(self, priors):
        mean = np.mean(self.data)
        std = np.std(self.data)
        rough_logshape = np.log10(mean**2 / std**2 + 2)
        rough_logscale = np.log10(mean*(std ** 2 / std**2 + 1))
        log_scale_prior = UniformPrior(rough_logscale-2, rough_logscale+1)
        log_shape_prior = UniformPrior(rough_logshape-1, rough_logshape+1)

        priors[self.param_mask] = [log_scale_prior, log_shape_prior]

    def log_p(self, p):
        with np.errstate(divide='ignore'):
            log_p = np.log(self.pdf(p, self.data))
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def under_pdf(self, p, x):
        scale, shape = np.power(10.,p[self.param_mask])
        return stats.invgamma.pdf(x, a=shape, scale=scale)

    def pdf(self, p, x):
        y = np.convolve(self.under_pdf(p, self.x), self.off_pdf, mode='same')
        y /= np.trapz(y, dx=self.dx)

        pdf = interpolate.interp1d(self.x, y, bounds_error=False, fill_value=0)

        return pdf(x)

    def draw(self, p, size):
        scale, shape = np.power(10.,p[self.param_mask])
        return stats.invgamma.rvs(a=shape, scale=scale, size=size) + np.random.normal(self.off_mean, self.off_sigma,
                                                                                       size=size)


class model_gamma_withoff:
    def __init__(self, data, param_mask, off_mean, off_sigma):
        self.data = data
        self.param_mask = param_mask
        self.off_mean = off_mean
        self.off_sigma = off_sigma

        xx = np.amax(data) + 10 * off_sigma
        self.x = np.linspace(-xx, xx, 1000)

        norm = 1.0 / (np.sqrt(2 * np.pi) * off_sigma)
        self.dx = self.x[1] - self.x[0]
        self.off_pdf = norm * np.exp(-0.5 * np.power((self.x - off_mean) / off_sigma, 2)) * self.dx

    def set_priors(self, priors):
        mean = np.mean(self.data)
        std = np.std(self.data)
        rough_logshape = np.log10(mean ** 2 / std ** 2)
        rough_logscale = np.log10(std ** 2 / mean)
        log_scale_prior = UniformPrior(rough_logscale-2, rough_logscale+1)
        log_shape_prior = UniformPrior(rough_logshape-1,rough_logshape+1)

        priors[self.param_mask] = [log_scale_prior, log_shape_prior]
        print(priors[self.param_mask])

    def log_p(self, p):
        with np.errstate(divide='ignore'):
            log_p = np.log(self.pdf(p, self.data))
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def under_pdf(self, p, x):
        scale, shape = np.power(10.,p[self.param_mask])
        return stats.gamma.pdf(x, a=shape, scale=scale)

    def pdf(self, p, x):
        y = np.convolve(self.under_pdf(p, self.x), self.off_pdf, mode='same')
        y /= np.trapz(y, dx=self.dx)

        pdf = interpolate.interp1d(self.x, y, bounds_error=False, fill_value=0)

        return pdf(x)

    def draw(self, p, size):
        scale, shape = np.power(10.,p[self.param_mask])
        return np.random.gamma(shape=shape, scale=scale, size=size) + np.random.normal(self.off_mean, self.off_sigma,
                                                                                       size=size)


class model_normal_withoff:
    def __init__(self, data, param_mask, off_mean, off_sigma):
        self.data = data
        self.param_mask = param_mask
        self.off_mean = off_mean
        self.off_sigma = off_sigma

        xx = np.amax(data) + 10 * off_sigma
        self.x = np.linspace(-xx, xx, 1000)

        norm = 1.0 / (np.sqrt(2 * np.pi) * off_sigma)
        self.dx = self.x[1] - self.x[0]
        self.off_pdf = norm * np.exp(-0.5 * np.power((self.x - off_mean) / off_sigma, 2)) * self.dx

    def set_priors(self, priors):
        mean = np.mean(self.data)
        std = np.std(self.data)
        mean_prior = UniformPrior(max(0, mean - std * 3), mean + std * 3)
        logsigma_prior = UniformPrior(np.log10(std) - 1, np.log10(std) + 1)

        priors[self.param_mask] = [mean_prior, logsigma_prior]

    def log_p(self, p):
        with np.errstate(divide='ignore'):
            log_p = np.log(self.pdf(p, self.data))
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def under_pdf(self, p, x):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        return norm * np.exp(-0.5 * np.power((x - mean) / sigma, 2))

    def pdf(self, p, x):
        y = np.convolve(self.under_pdf(p, self.x), self.off_pdf, mode='same')
        y /= np.trapz(y, dx=self.dx)

        pdf = interpolate.interp1d(self.x, y, bounds_error=False, fill_value=0)

        return pdf(x)

    def draw(self, p, size):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        return np.random.normal(mean, sigma, size=size) + np.random.normal(self.off_mean, self.off_sigma, size=size)


class model_normal:
    def __init__(self, data, param_mask):
        self.data = data
        self.param_mask = param_mask

    def set_priors(self, priors):
        mean = np.mean(self.data)
        std = np.std(self.data)
        mean_prior = UniformPrior(mean - std * 3, mean + std * 3)
        logsigma_prior = UniformPrior(np.log10(std) - 1, np.log10(std) + 1)

        priors[self.param_mask] = [mean_prior, logsigma_prior]

    def log_p(self, p):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        log_p = -0.5 * np.power((self.data - mean) / sigma, 2)
        log_p += -0.5 * np.log(2 * np.pi * sigma ** 2)
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def pdf(self, p, x):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        return norm * np.exp(-0.5 * np.power((x - mean) / sigma, 2))

    def draw(self, p, size):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        return np.random.normal(mean, sigma, size)


class model_lognormal_withoff:
    def __init__(self, data, param_mask, off_mean, off_sigma):
        self.data = data
        self.param_mask = param_mask
        self.off_mean = off_mean
        self.off_sigma = off_sigma

        xx = np.amax(data) + 10 * off_sigma
        self.x = np.linspace(-xx, xx, 1000)

        norm = 1.0 / (np.sqrt(2 * np.pi) * off_sigma)
        self.dx = self.x[1] - self.x[0]
        self.off_pdf = norm * np.exp(-0.5 * np.power((self.x - off_mean) / off_sigma, 2)) * self.dx

    def set_priors(self, priors):
        u = np.percentile(np.log(self.data[self.data > 0]), 84)
        med = np.percentile(np.log(self.data[self.data > 0]), 50)
        sig = u - med
        mean_prior = UniformPrior(med - sig, med + sig)
        sigma_prior = UniformPrior(max(1e-3, sig - 3), sig + 3)

        priors[self.param_mask] = [mean_prior, sigma_prior]

    def log_p(self, p):
        with np.errstate(divide='ignore'):
            log_p = np.log(self.pdf(p, self.data))
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def under_pdf(self, p, x):
        mean, sigma = p[self.param_mask]
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        pdf = norm * np.exp(-0.5 * np.power((np.log(x) - mean) / sigma, 2)) / x
        pdf[x <= 0] = 0
        pdf[np.isnan(pdf)] = 0
        return pdf

    def pdf(self, p, x):
        y = np.convolve(self.under_pdf(p, self.x), self.off_pdf, mode='same')
        y /= np.trapz(y, dx=self.dx)

        pdf = interpolate.interp1d(self.x, y, bounds_error=False, fill_value=0)

        return pdf(x)

    def draw(self, p, size):
        mean, sigma = p[self.param_mask]
        return np.random.lognormal(mean, sigma, size=size) + np.random.normal(self.off_mean, self.off_sigma,
                                                                              size=size)


class model_lognormal:
    def __init__(self, data, param_mask):
        self.data = data
        self.param_mask = param_mask

    def set_priors(self, priors):
        u = np.percentile(np.log(self.data[self.data > 0]), 84)
        med = np.percentile(np.log(self.data[self.data > 0]), 50)
        sig = u - med
        mean_prior = UniformPrior(med - sig, med + sig)
        sigma_prior = UniformPrior(max(1e-3, sig - 3), sig + 3)

        priors[self.param_mask] = [mean_prior, sigma_prior]

    def log_p(self, p):
        mean, sigma = p[self.param_mask]
        log_p = -0.5 * np.power((np.log(self.data) - mean) / sigma, 2) - np.log(self.data)
        log_p += -0.5 * np.log(2 * np.pi * sigma ** 2)
        log_p[np.isnan(log_p)] = -np.inf

        return log_p

    def pdf(self, p, x):
        mean, sigma = p[self.param_mask]
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        pdf = norm * np.exp(-0.5 * np.power((np.log(x) - mean) / sigma, 2)) / x
        pdf[x <= 0] = 0
        return pdf

    def draw(self, p, size):
        mean, sigma = p[self.param_mask]
        return np.random.lognormal(mean, sigma, size=size)


class model_mix2:
    def __init__(self, data, modelA, modelB, param_mask):
        self.modelA = modelA
        self.modelB = modelB
        self.param_mask = param_mask
        self.data = data

    def set_priors(self, priors):
        self.modelA.set_priors(priors)
        self.modelB.set_priors(priors)
        priors[self.param_mask] = UniformPrior(0, 1)

    def log_p(self, params):
        fracA = params[self.param_mask][0]
        log_p_A = self.modelA.log_p(params) + np.log(fracA)
        log_p_B = self.modelB.log_p(params) + np.log(1.0 - fracA)

        if np.any(np.isnan(log_p_A)):
            print("NAN log_p_A", params, np.log(fracA))
        if np.any(np.isnan(log_p_B)):
            print("NAN log_p_B", params)

        log_p_A[np.logical_not(np.isfinite(log_p_A))] = -np.inf
        log_p_B[np.logical_not(np.isfinite(log_p_B))] = -np.inf
        log_p = np.logaddexp(log_p_A, log_p_B)
        return log_p

    def pdf(self, p, x):
        fracA = p[self.param_mask][0]
        return fracA * self.modelA.pdf(p, x) + (1.0 - fracA) * self.modelB.pdf(p, x)

    def draw(self, p, size):
        fracA = p[self.param_mask][0]
        sampA = np.array(self.modelA.draw(p, size))
        sampB = np.array(self.modelB.draw(p, size))

        m = np.random.uniform(size=size) <= fracA
        ret = np.concatenate((sampA[m], sampB[np.logical_not(m)]))
        np.random.shuffle(ret)

        return ret


class PulseEnergyModel:
    def __init__(self, ondata, offdata, nulls=True, normal=1, lognormal=0, gamma=0, invgamma=0, withoff=False):
        self.init_args = [nulls, normal, lognormal,gamma, invgamma, withoff]
        self.param_names = []
        self.param_model = []
        self.param_names.append("OffN_mu")
        self.param_model.append("OffN")
        self.param_names.append("OffN_lSig")
        self.param_model.append("OffN")
        self.on_models = []
        self.on_model_names = []
        self.ondata = ondata
        self.offdata = offdata

        if nulls:
            self.param_names.append("NullFrac")
            self.param_model.append("Null")

        imodel = 0
        for i in range(normal):
            if imodel > 0:
                self.param_names.append("OnN{}_frac".format(i))
                self.param_model.append("Frac")

            self.param_names.append("OnN{}_mu".format(i))
            self.param_names.append("OnN{}_lSig".format(i))
            self.param_model.append("OnN{}".format(i))
            self.param_model.append("OnN{}".format(i))
            self.on_model_names.append("OnN{}".format(i))
            imodel += 1

        for i in range(lognormal):
            if imodel > 0:
                self.param_names.append("OnLN{}_frac".format(i))
                self.param_model.append("Frac")
            self.param_names.append("OnLN{}_mu".format(i))
            self.param_names.append("OnLN{}_sig".format(i))
            self.param_model.append("OnLN{}".format(i))
            self.param_model.append("OnLN{}".format(i))
            self.on_model_names.append("OnLN{}".format(i))
            imodel += 1

        for i in range(gamma):
            if imodel > 0:
                self.param_names.append("OnG{}_frac".format(i))
                self.param_model.append("Frac")
            self.param_names.append("OnG{}_lScl".format(i))
            self.param_names.append("OnG{}_lShp".format(i))
            self.param_model.append("OnG{}".format(i))
            self.param_model.append("OnG{}".format(i))
            self.on_model_names.append("OnG{}".format(i))
            imodel += 1
        for i in range(invgamma):
            if imodel > 0:
                self.param_names.append("OniG{}_frac".format(i))
                self.param_model.append("Frac")
            self.param_names.append("OniG{}_lScl".format(i))
            self.param_names.append("OniG{}_lShp".format(i))
            self.param_model.append("OniG{}".format(i))
            self.param_model.append("OniG{}".format(i))
            self.on_model_names.append("OniG{}".format(i))
            imodel += 1

        self.param_model = np.array(self.param_model)
        self.param_names = np.array(self.param_names)
        self.off_model = model_normal(offdata, self.param_model == "OffN")

        for i, m in enumerate(self.on_model_names):
            if m.startswith("OnLN"):
                if withoff:
                    self.on_models.append(model_lognormal_withoff(
                        ondata, self.param_model == m, off_mean=np.mean(self.offdata), off_sigma=np.std(self.offdata)))
                else:
                    self.on_models.append(model_lognormal(ondata, self.param_model == m))
            elif m.startswith("OnN"):
                if withoff:
                    self.on_models.append(model_normal_withoff(
                        ondata, self.param_model == m, off_mean=np.mean(self.offdata), off_sigma=np.std(self.offdata)))
                else:
                    self.on_models.append(model_normal(ondata, self.param_model == m))
            elif m.startswith("OnG"):
                if withoff:
                    self.on_models.append(model_gamma_withoff(
                        ondata, self.param_model == m, off_mean=np.mean(self.offdata),
                        off_sigma=np.std(self.offdata)))
                else:
                    raise ValueError("Can't do gamma without off at the moment")
            elif m.startswith("OniG"):
                if withoff:
                    self.on_models.append(model_invgamma_withoff(
                        ondata, self.param_model == m, off_mean=np.mean(self.offdata),
                        off_sigma=np.std(self.offdata)))
                else:
                    raise ValueError("Can't do invgamma without off at the moment")

        n_on = len(self.on_models)

        if n_on == 1:
            self.on_model = self.on_models[0]
        elif n_on == 2:
            self.on_model = model_mix2(ondata, self.on_models[0], self.on_models[1], self.param_model == "Frac")
        else:
            raise ValueError("Can only have 1 or 2 on pulse models right now (tried to make{})".format(n_on))
        if nulls:
            self.on_model = model_mix2(ondata, model_normal(ondata, self.param_model == "OffN"), self.on_model,
                                       self.param_model == "Null")

        self.nparam = len(self.param_names)

        self.set_priors()

        if lognormal == 2 or normal == 2:
            # we want to avoid the two being able to cross, so set the prior to max out at 0.5
            for i, n in enumerate(self.param_model):
                if n == "Frac":
                    self.priors[i] = UniformPrior(0, 0.5)

    def set_priors(self):
        self.priors = np.empty(self.nparam, dtype=Prior)
        self.on_model.set_priors(self.priors)
        self.off_model.set_priors(self.priors)

    def log_prior(self, params):
        return np.sum([p.log_p(params[i]) for i, p in enumerate(self.priors)])

    def log_p_noprior(self, params):
        return np.sum(self.off_model.log_p(params)) + np.sum(self.on_model.log_p(params))

    def log_p(self, params):
        log_prior = self.log_prior(params)
        if np.isfinite(log_prior):
            return self.log_p_noprior(params) + log_prior
        else:
            return -np.inf

    def sample_priors(self, nsamples):
        p0 = np.zeros((self.nparam, nsamples))
        for i, prior in enumerate(self.priors):
            p0[i] = (prior.sample(nsamples))
        return p0.T

    def BIC(self, p):
        return np.log(2 * len(self.ondata)) * self.nparam - 2 * np.log(self.log_p(p))

    def pdf(self, p, x):
        return self.pdf_on(p, x), self.pdf_off(p, x)

    def pdf_on(self, p, x):
        return self.on_model.pdf(p, x)

    def pdf_off(self, p, x):
        return self.off_model.pdf(p, x)

    def draw_off(self, p, size):
        ndat = len(self.ondata)
        return self.off_model.draw(p, size * ndat).reshape((size, ndat))

    def draw_on(self, p, size):
        ndat = len(self.ondata)
        return self.on_model.draw(p, size * ndat).reshape((size, ndat))

    def copy(self, ondata=None, offdata=None):
        if ondata is None:
            ondata = self.ondata

        if offdata is None:
            offdata = self.offdata
        m = PulseEnergyModel(ondata, offdata, *self.init_args)
        m.priors = self.priors
        return m

    def print_priors(self, f=sys.stdout):
        for i, p in enumerate(self.param_names):
            print("{} {:>12s} {}".format(i, p, self.priors[i]), file=f)
