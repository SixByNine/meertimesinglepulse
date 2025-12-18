from scipy import stats,integrate
import sys
import numpy as np

import matplotlib.pyplot as plt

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

class PedModel_TrNormal:
    #### I Think this doesn't work!!
    params=["Mu","LogSigma"]
    name="tNm"
    def __init__(self, data, param_mask,cutoff=0):
        self.data = data
        self.param_mask = param_mask
        self.cutoff=cutoff

    def set_priors(self, priors):
        mean = np.mean(self.data)
        std = np.std(self.data)
        mean_prior = UniformPrior(max(self.cutoff, mean - std * 3), mean + std * 3)
        logsigma_prior = UniformPrior(np.log10(std) - 1, np.log10(std) + 1)

        priors[self.param_mask] = [mean_prior, logsigma_prior]

    def log_p(self, p):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        log_p = np.log(self.pdf(p, self.data))
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def pdf(self, p, x):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        ss = stats.truncnorm(a=(self.cutoff - mean) / sigma,b=np.inf,loc=mean,scale=sigma)
        return ss.pdf(x)

    def draw(self, p, size):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        ss = stats.truncnorm(a=(self.cutoff - mean) / sigma,b=np.inf,loc=mean,scale=sigma)
        return ss.rvs(size=size)

    def pmax(self,p):
        mean, log10_sigma = p[self.param_mask]
        return mean

class PedModel_Normal:
    params=["MuFac","LogSigma"]
    name="pNm"
    def __init__(self, data, param_mask):
        self.data = data
        self.param_mask = param_mask

    def set_priors(self, priors):
        mean = np.mean(self.data)
        std = np.std(self.data)
        mean_prior = UniformPrior(2.5,max(mean/std+2.5,10))
        logsigma_prior = UniformPrior(np.log10(std) - 1, np.log10(std) + 1)

        priors[self.param_mask] = [mean_prior, logsigma_prior]

    def log_p(self, p):
        mf, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        mean = sigma*mf
        log_p = -0.5 * np.power((self.data - mean) / sigma, 2)
        log_p += -0.5 * np.log(2 * np.pi * sigma ** 2)
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def pdf(self, p, x):
        mf, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        mean = mf*sigma
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        return norm * np.exp(-0.5 * np.power((x - mean) / sigma, 2))

    def draw(self, p, size):
        mf, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        mean = mf*sigma
        return np.random.normal(mean, sigma, size)

    def pmax(self,p):
        mf, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        mean = mf*sigma
        return mean
    
    def scale_params(self, p, scale):
        mf, log10_sigma = p[self.param_mask]
        log10_sigma += np.log10(scale)
        p[self.param_mask] = [mf, log10_sigma]
        return p


class PedModel_OffNormal:
    params=["Mu","LogSigma"]
    name="Nm"
    def __init__(self, data, param_mask,efac_mask=None,is_clone=False):
        self.data = data
        self.param_mask = param_mask
        self.efac_mask = efac_mask
        self.is_clone = is_clone
        if not efac_mask is None and np.sum(efac_mask) == 0:
            self.efac_mask = None

    def set_priors(self, priors):
        mean = np.mean(self.data)
        std = np.std(self.data)
        mean_prior = UniformPrior(mean - std * 3, mean + std * 3)
        logsigma_prior = UniformPrior(np.log10(std) - 1, np.log10(std) + 1)

        priors[self.param_mask] = [mean_prior, logsigma_prior]
        if not self.efac_mask is None:
            priors[self.efac_mask] = UniformPrior(0.3,1.5)

    def log_p(self, p):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        if not self.efac_mask is None:
            sigma *= p[self.efac_mask]
        log_p = -0.5 * np.power((self.data - mean) / sigma, 2)
        log_p += -0.5 * np.log(2 * np.pi * sigma ** 2)
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def pdf(self, p, x, disable_efac= False):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        if not (self.efac_mask is None or disable_efac):
            sigma *= p[self.efac_mask]
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        return norm * np.exp(-0.5 * np.power((x - mean) / sigma, 2))

    def draw(self, p, size):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        if not self.efac_mask is None:
            sigma *= p[self.efac_mask]
        return np.random.normal(mean, sigma, size)

    def pmax(self,p):
        mean, log10_sigma = p[self.param_mask]
        return mean

    def scale_params(self, p, scale):
        if not self.is_clone:
            print("** SCALING OFF PULSE PARAMS **")
            mean, log10_sigma = p[self.param_mask]
            mean *= scale
            log10_sigma += np.log10(scale)
            p[self.param_mask] = [mean, log10_sigma]
        return p




class PedModel_LogNormal:
    params=["Mu","Sigma"]
    name="LN"
    def __init__(self, data, param_mask):
        self.data = data
        self.param_mask = param_mask

    def set_priors(self, priors):
        u = np.percentile(np.log(self.data[self.data > 0]), 84)
        med = np.percentile(np.log(self.data[self.data > 0]), 50)
        sig = u - med
        mean_prior = UniformPrior(med - 3*sig, med + sig) ## we might need very small numbers for super-weak pulsars
        sigma_prior = UniformPrior(max(1e-3, sig - 3), sig + 3)

        priors[self.param_mask] = [mean_prior, sigma_prior]

    def log_p(self, p):
        mean, sigma = p[self.param_mask]
        with np.errstate(invalid='ignore'):
            log_p = -0.5 * np.power((np.log(self.data) - mean) / sigma, 2) - np.log(self.data)
            log_p += -0.5 * np.log(2 * np.pi * sigma ** 2)
            log_p[np.isnan(log_p)] = -np.inf

        return log_p

    def pdf(self, p, x):
        with np.errstate(invalid='ignore'):
            mean, sigma = p[self.param_mask]
            norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
            pdf = norm * np.exp(-0.5 * np.power((np.log(x) - mean) / sigma, 2)) / x
        pdf[x <= 0] = 0
        pdf[np.isnan(pdf)]=0
        return pdf

    def draw(self, p, size):
        mean, sigma = p[self.param_mask]
        return np.random.lognormal(mean, sigma, size=size)

    def pmax(self,p):
        mean, sigma = p[self.param_mask]
        return np.exp(mean-sigma**2)

    def scale_params(self, p, scale):
        mean, sigma = p[self.param_mask]
        mean += np.log(scale)
        p[self.param_mask] = [mean, sigma]
        return p


class PedModel_Gamma:
    params=["Scale","Shape"]
    name="Gm"
    def __init__(self, data, param_mask):
        self.data = data
        self.param_mask = param_mask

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

    def pdf(self, p, x):
        scale, shape = np.power(10.,p[self.param_mask])
        return stats.gamma.pdf(x, a=shape, scale=scale)

    def draw(self, p, size):
        scale, shape = np.power(10.,p[self.param_mask])
        return np.random.gamma(shape=shape, scale=scale, size=size)




class PedModel_InvGamma:
    params=["Scale","Shape"]
    name="iG"
    def __init__(self, data, param_mask):
        self.data = data
        self.param_mask = param_mask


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

    def pdf(self, p, x):
        scale, shape = np.power(10.,p[self.param_mask])
        return stats.invgamma.pdf(x, a=shape, scale=scale)

    def draw(self, p, size):
        scale, shape = np.power(10.,p[self.param_mask])
        return stats.invgamma.rvs(a=shape, scale=scale, size=size)



class PedModel_PowerLaw:
    params=["Idx","Cut"]
    name="PL"
    def __init__(self, data, param_mask):
        self.data = data
        self.param_mask = param_mask

    def set_priors(self, priors):
        index_prior = UniformPrior(1.1, 4)
        u = np.percentile(self.data, 95)
        l = np.percentile(self.data, 5)
        cutoff_prior = UniformPrior(max(l,1e-3), u)

        priors[self.param_mask] = [index_prior, cutoff_prior]

    def log_p(self, p):
        index, cutoff = p[self.param_mask]
        gamma = index - 1

        lognorm = np.log(gamma) + (gamma) * np.log(cutoff)

        log_p = lognorm - index * np.log(self.data)
        log_p[self.data < cutoff] = -np.inf
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def pdf(self, p, x):
        index, cutoff = p[self.param_mask]
        pdf = np.zeros_like(x)

        with np.errstate(invalid='ignore'):
            pdf[x >= cutoff] = (index - 1) * cutoff ** (index - 1) * np.power(x[x >= cutoff], -index)
            pdf[x < cutoff] = 0
        return pdf

    def draw(self, p, size):
        index, cutoff = p[self.param_mask]
        gamma = -index + 1
        return ((cutoff ** gamma) * (1 - np.random.random(size=size))) ** (1 / gamma)

    def pmax(self,p):
        index, cutoff = p[self.param_mask]
        return cutoff

    def scale_params(self, p, scale):
        index, cutoff = p[self.param_mask]
        cutoff *= scale
        p[self.param_mask] = [index, cutoff]
        return p


class PedModel_Mix2:
    def __init__(self, data, modelA, modelB, param_mask):
        self.modelA = modelA
        self.modelB = modelB
        self.param_mask = param_mask
        self.data = data

    @property
    def name(self):
        return self.modelA.name+"+"+self.modelB.name

    def set_priors(self, priors):
        self.modelA.set_priors(priors)
        self.modelB.set_priors(priors)
        if self.modelA.name==self.modelB.name:
            priors[self.param_mask] = UniformPrior(0, 0.5) ## no point having them swap sides
        else:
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

    def scale_params(self, p, scale):
        p = self.modelA.scale_params(p, scale)
        p = self.modelB.scale_params(p, scale)
        return p

class PedModel_ConvolveOffPulse:
    def __init__(self, data,underModel, param_mask,offdata):
        self.underModel = underModel
        self.param_mask=param_mask
        self.data=data
        self.offmean=np.mean(offdata)
        self.offsigma=np.std(offdata)
        self.res=2048


    @property
    def name(self):
        return self.underModel.name+"xOff"

    def set_priors(self, priors):
        self.underModel.set_priors(priors)

    def log_p(self, p):
        with np.errstate(divide='ignore'):
            log_p = np.log(self.pdf(p, self.data))
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def goodpdf(self, p, x):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        def fff(x, mean,sigma, x1):
            return np.exp(-0.5 * np.power((x - mean) / sigma, 2)) * self.underModel.pdf(p, x1 - x) ## convolution of normal
        pdf = np.zeros_like(x)
        for i, ix in enumerate(x):
            pdf[i], _ = integrate.quad(fff, -np.inf, np.inf, args=(mean,sigma, ix),epsrel=1e-3)
        return pdf*norm ## we saved computation by not scaling the normal until the end.

    def quickpdf(self, p, x):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        def fff(x, mean,sigma, x1):
            return np.exp(-0.5 * np.power((x - mean) / sigma, 2)) * self.underModel.pdf(p, x1 - x)
        pdf = np.zeros_like(x)
        for i, ix in enumerate(x):
            pdf[i], _ = integrate.quad(fff,
                                       mean-sigma*6, mean+sigma*6,
                                       args=(mean,sigma, ix), epsrel=1e-2)
        return pdf*norm

    def interppdf(self, p, x):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        def fff(x, mean, sigma, x1):
            return np.exp(-0.5 * np.power((x - mean) / sigma, 2)) * self.underModel.pdf(p, x1 - x)
        tt = np.logspace(np.log(np.amin(x)), np.log(np.amax(x)), 100)
        pp = np.zeros_like(tt)
        for i, ix in enumerate(tt):
            pp[i], _ = integrate.quad(fff,
                                      -np.inf, np.inf,
                                      args=(mean,sigma, ix), epsrel=1e-2)
        pdf = np.exp(np.interp(np.log(x), np.log(tt), np.log(pp)))

        return pdf* norm

    def pdf(self, p, x,res=2048):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        #mean = self.offmean
        #sigma=self.offsigma
        mx = max(np.amax(x), mean) + 10 * sigma
        mn = min(np.amin(x), mean) - 10 * sigma
        mn = min(-mx,mn)
        xx = np.linspace(mn, mx, res)
        mid = np.mean(xx)
        p1 = self.underModel.pdf(p, xx)
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        p2 = norm * np.exp(-0.5 * np.power((xx - mean - mid) / sigma, 2))
        dx = xx[1] - xx[0]
        pp = np.convolve(p1, p2, mode='same') * dx

        ## normalise pp... not sure, but I think this fixes some edge cases
        N = np.trapz(pp, dx=dx)
        if np.sum(p1)*dx < 0.5 or N == 0:
            if res > 32000:
                return np.zeros_like(x)
            res *=2
            #print("ERROR in PDF when normalising N={}, min={} max={} p1={} p2={}, doubling resolution to {}".format(N,mn,mx,np.sum(p1)*dx,np.sum(p2)*dx,res),p,file=sys.stderr)
            return self.pdf(p,x,res=res) ## recursively call
        else:
            pp /= N
            pdf = np.interp(x, xx, pp,left=0,right=0)
            return pdf

    def draw(self, p, size):
        mean, log10_sigma = p[self.param_mask]
        sigma = np.power(10.0, log10_sigma)
        #mean = self.offmean
        #sigma=self.offsigma
        return np.random.normal(mean, sigma, size=size) + self.underModel.draw(p, size)


    def scale_params(self, p, scale):
        p = self.underModel.scale_params(p, scale)
        self.offmean *= scale
        self.offsigma *= scale
        return p

class PedModel_ConvolvedDelta:
    params=["Mu"]
    name="Dl"
    def __init__(self, data, param_mask,off_param_mask):
        self.data = data
        self.param_mask = param_mask
        self.off_param_mask=off_param_mask

    def set_priors(self, priors):
        mean = np.mean(self.data)
        std = np.std(self.data)
        mean_prior = UniformPrior(mean - std * 3, mean + std * 3)
        priors[self.param_mask] = [mean_prior]

    def log_p(self, p):
        mean, = p[self.param_mask]
        _,log10_sigma = p[self.off_param_mask]
        sigma = np.power(10.0, log10_sigma)
        log_p = -0.5 * np.power((self.data - mean) / sigma, 2)
        log_p += -0.5 * np.log(2 * np.pi * sigma ** 2)
        log_p[np.isnan(log_p)] = -np.inf
        return log_p

    def pdf(self, p, x):
        mean, = p[self.param_mask]
        _,log10_sigma, = p[self.off_param_mask]
        sigma = np.power(10.0, log10_sigma)
        norm = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        return norm * np.exp(-0.5 * np.power((x - mean) / sigma, 2))

    def draw(self, p, size):
        mean, = p[self.param_mask]
        _,log10_sigma, = p[self.off_param_mask]
        sigma = np.power(10.0, log10_sigma)
        return np.random.normal(mean, sigma, size)

    def draw_delta(self, p, size):
        mean, = p[self.param_mask]
        return np.full(size, mean)

    def pmax(self,p):
        mean, = p[self.param_mask]
        return mean

    def scale_params(self, p, scale):
        mean, = p[self.param_mask]
        mean *= scale
        p[self.param_mask] = [mean]
        return p

class PulseEnergyModel:
    def __init__(self, ondata, offdata, nulls=True,onmodels=[PedModel_Normal],convolve_off=True, use_efac=False):
        self.init_args = [nulls,onmodels,convolve_off]
        ### Off pulse model
        param_idx = []
        off_params = []
        off_params.extend(PedModel_OffNormal.params)
        for i,v in enumerate(off_params):
            off_params[i] = "OFF_"+v
            param_idx.append(0)

        on_params=[]
        first=True
        char='A'
        imodel=1 ## we already have the off-pulse
        for model in onmodels:
            if not first:
                for i, v in enumerate(on_params):
                    on_params[i] = "{}_{}".format(char,v)
                nextchar = chr(ord(char)+1)
            on_params.extend(model.params)
            for i in range(len(model.params)):
                param_idx.append(imodel)
            imodel+=1
            if not first:
                for i in range(len(model.params)):
                    on_params[-i-1]="{}_{}".format(nextchar,on_params[-i-1])
                on_params.append("Mix{}{}".format(char,nextchar))
                param_idx.append(imodel)
                imodel += 1
                char=chr(ord(nextchar)+1)
            first=False

        for i, v in enumerate(on_params):
            on_params[i] = "ON_{}".format(v)

        if nulls:
            on_params.append("NullFr")
            param_idx.append(imodel)
            imodel+=1

        if use_efac and (nulls or convolve_off or PedModel_ConvolvedDelta in onmodels):
            on_params.append("efac")
            param_idx.append(-1) ## this kind of doens't belong anywhere.

        param_idx=np.array(param_idx,dtype=int)

        all_params=off_params+on_params
        off_param_mask = param_idx==0
        pedmodel_offpulse=PedModel_OffNormal(offdata,off_param_mask, efac_mask = param_idx==-1)

        first=True
        imodel=1 ## we already have the off-pulse

        if PedModel_ConvolvedDelta in onmodels:
            if len(onmodels) > 1:
                raise Exception("Can't have ConvovledDelta with multiple models!")

            pedmodel_onpulse = PedModel_ConvolvedDelta(ondata, param_idx == imodel, off_param_mask=off_param_mask)
            imodel += 1

        else:
            for model in onmodels:
                newmodel = model(ondata, param_idx == imodel)
                imodel += 1
                if first:
                    pedmodel_onpulse = newmodel
                    first=False
                else:
                    pedmodel_onpulse = PedModel_Mix2(ondata,pedmodel_onpulse,newmodel, param_idx==imodel)
                    imodel+=1

            if convolve_off:
                pedmodel_onpulse = PedModel_ConvolveOffPulse(ondata, pedmodel_onpulse, off_param_mask, offdata)

        if nulls:
            pedmodel_null = PedModel_OffNormal(ondata, off_param_mask,is_clone=True)
            pedmodel_onpulse = PedModel_Mix2(ondata,pedmodel_null,pedmodel_onpulse,param_idx==imodel)

        self.nparam = len(all_params)
        self.param_names = all_params
        self.on_model = pedmodel_onpulse
        self.off_model = pedmodel_offpulse
        self.ondata=ondata
        self.offdata=offdata
        self.on_models = onmodels
        self.set_priors()

    def set_priors(self):
        self.priors = np.empty(self.nparam, dtype=Prior)
        self.on_model.set_priors(self.priors)
        self.off_model.set_priors(self.priors)
        ## set up for the prior transform. We only have uniform priors :)
        upper = np.zeros(self.nparam)
        lower = np.zeros(self.nparam)
        for i, p in enumerate(self.priors):
            upper[i] = p.hi
            lower[i] = p.lo
        self.scale = upper - lower
        self.lower = lower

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

    def pdf(self, p, x, disable_efac=False):
        return self.pdf_on(p, x), self.pdf_off(p, x, disable_efac)

    def pdf_on(self, p, x):
        return self.on_model.pdf(p, x)

    def pdf_off(self, p, x, disable_efac=False):
        return self.off_model.pdf(p, x,disable_efac)

    def draw_off(self, p, size):
        ndat = len(self.ondata)
        return self.off_model.draw(p, size * ndat).reshape((size, ndat))

    def draw_on(self, p, size):
        ndat = len(self.ondata)
        return self.on_model.draw(p, size * ndat).reshape((size, ndat))

    def draw_intrinsic(self, p, samps,reshape=False):
        model=self.on_model
        if self.init_args[0]:
            # has nulls
            model = model.modelB
        if isinstance(model,PedModel_ConvolveOffPulse):
            model = model.underModel
        if reshape:
            ndat=len(self.ondata)
            return model.draw(p, samps*ndat).reshape(samps,ndat)
        else:
            return model.draw(p,samps)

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



    def prior_transform(self,x):
        return self.scale * x + self.lower

    def scale_params(self, p, scale):
        print(p.shape)
        p = self.on_model.scale_params(p, scale)
        p = self.off_model.scale_params(p, scale)
        return p