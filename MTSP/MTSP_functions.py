import os
import subprocess

import numpy as np
import scipy.interpolate as interp
import scipy.stats as stats
import scipy.optimize as opt
import psrchive

import sklearn.gaussian_process as gp
from sklearn.preprocessing import StandardScaler

from decimal import Decimal

import astropy.io.fits as fits



def print_args(args):
    margs=[]
    for arg in args:
        if " " in arg:
            arg="'{}'".format(arg)
        margs.append(arg)
    return " ".join(margs)

def install_ephemeris(eph, psr):
    with open(eph) as f:
        for line in f:
            e = line.split()
            if len(e) > 0:
                if e[0] == "RM":
                    psr['info']['rm'] = float(e[1])
                if e[0] == "DM":
                    psr['info']['dm'] = float(e[1])

def apply_pol_cal(archive,cal=None):
    """
    Apply pac -XP correction of front and backend
    Apply pac -Q correctiion (if profided)
    """
    # Note that order of operations matters here.
    # This order is copied from pac
    corr = psrchive.BackendCorrection()
    corr(archive)
    if not cal is None:
        cal.calibrate(archive)
    corr = psrchive.FrontendCorrection()
    corr.calibrate(archive)


def offset_ephemeris_phase(parfile, delay=None):
    par=[]
    tzrmjd=Decimal('58000.0')
    if delay is None:
        delay_mjd = Decimal('0')
    else:
        delay_mjd = Decimal(delay)/Decimal('86400.0')
    with open(parfile) as f:
        for line in f:
            e=line.split()
            if len(e) > 0 and e[0].startswith("TZRMJD"):
                tzrmjd=Decimal(e[1]) + delay_mjd
            else:
                par.append(line)
    par.append("TZRMJD {}      # OVERRIDE\n".format(tzrmjd))
    with open(parfile,'w') as f:
        f.write("".join(par))



def override_dm(parfile, dm):
    par=[]
    with open(parfile) as f:
        for line in f:
            e=line.split()
            if len(e) > 0 and e[0].startswith("DM"):
                pass
            else:
                par.append(line)
    par.append("DM {}      # OVERRIDE\n".format(dm))
    with open(parfile,'w') as f:
        f.write("".join(par))




def get_snr(archive,std):
    psf = psrchive.ProfileShiftFit()
    _archive = psrchive.Archive_new_Archive('psrfits')
    _archive.copy(archive)
    _archive.fscrunch()
    _archive.tscrunch()
    _archive.pscrunch()
    psf.set_standard(std.get_Integration(0).get_Profile(0,0))
    psf.set_Profile(_archive.get_Integration(0).get_Profile(0,0))
    snr = psf.get_snr()
    if np.isnan(snr):
        snr=0
    return snr

def clean_firststage(archive,std,logger):
    """
    Clean the archive using a standard template. Look for deviations from the standard in each channel.
    """
    psf = psrchive.ProfileShiftFit()
    psf.set_standard(std.get_Integration(0).get_Profile(0,0))
    mse=np.zeros(archive.get_nchan())
    snr=np.zeros(archive.get_nchan())
    pre_weights = archive.get_weights()[0]
    pre_mask = pre_weights>0
    for i in range(archive.get_nchan()):
        psf.set_Profile(archive.get_Integration(0).get_Profile(0,i))
        psf.compute()
        mse[i] = psf.get_mse()
        snr[i] = psf.get_snr()
        if np.isnan(snr[i]):
            snr[i]=1
            mse[i]=0
    stat=mse/snr
    # Compute statistics after masking pre-determined bad channels.
    stat -= np.median(stat[pre_mask])
    q25, q75 = np.percentile(stat[pre_mask], 25), np.percentile(stat[pre_mask], 75)

    iqr = q75 - q25
    cut_off = iqr * 1.5
    lower, upper = q25 - cut_off, q75 + cut_off

    zap = np.logical_or(stat > upper, stat < lower)
    zap = np.logical_or(mse==0, zap)
    zap = np.logical_or(zap, np.logical_not(pre_mask))
    return zap


def mask_to_windows(on,off):
    off_regions = []
    on_regions = []

    t_nbin=len(on)
    t_onoff= np.zeros(t_nbin)
    t_onoff[on] = 1
    t_onoff[off] = -1

    current_start=0
    current_state=0
    for i in range(t_nbin):
        if t_onoff[i] == current_state:
            continue
        else:
            if current_state > 0:
                on_regions.append([current_start,i-1])
            elif current_state < 0:
                off_regions.append([current_start,i-1])
            current_start=i
            current_state=t_onoff[i]

# Deal with running up to the end of the template...
# We might add a new region, or otherwise modify one if it starts at bin zero
    if current_state > 0:
        state_done = False
        for i in range(len(on_regions)):
            if on_regions[i][0] == 0:
                on_regions[i][0] = current_start - t_nbin
                state_done=True
                break
        if not state_done:
            on_regions.append([current_start,t_nbin-1])
    elif current_state < 0:
        state_done = False
        for i in range(len(off_regions)):
            if off_regions[i][0] == 0:
                off_regions[i][0] = current_start - t_nbin
                state_done=True
                break
        if not state_done:
            off_regions.append([current_start,t_nbin-1])

    # expand by half a bin to make sure we don't have isues with rounding
    for iregion,r in enumerate(on_regions):
        on_regions[iregion] = [r[0]-0.5,r[1]+0.5]

    for iregion,r in enumerate(off_regions):
        off_regions[iregion] = [r[0]-0.5,r[1]+0.5]


    on_regions = np.array(on_regions,dtype=np.float64) / float(t_nbin)
    off_regions = np.array(off_regions,dtype=np.float64) / float(t_nbin)

    return on_regions,off_regions


def windows_to_mask(window,phases):
    window = np.array(window)
    window = window%1.0
    if window[0] <= window[1]:
        mask = np.logical_and(phases > window[0], phases <= window[1])
    else:
        mask = np.logical_or(phases > window[0], phases <= window[1])
    return mask


def get_avg_power(ar,windows):
    ar = ar.clone()
    ar.remove_baseline() # do we really need to remove baseline?
    phases = np.linspace(0,1.0,ar.get_nbin(),endpoint=False)
    wt = ar.get_weights()[0]
    dat = ar.get_data()
    power=[]
    for window in windows:
        m=windows_to_mask(window,phases)
        power.append(np.mean(dat[:,:,:,m],axis=(0,3))*wt)
    return np.array(power)


def align_template(ar,std):
    scr = ar.clone()
    scr.fscrunch()
    scr.tscrunch()
    sprof = scr.get_Integration(0).get_Profile(0,0)
    stdprof = std.get_Integration(0).get_Profile(0,0)
    psf = psrchive.ProfileShiftFit()
    psf.set_standard(stdprof)
    psf.set_Profile(sprof)
    shift = psf.get_shift()[0]
    std.rotate_phase(-shift)

def get_onoff(clean,std):
    scr = clean.clone()
    scr.fscrunch()
    scr.dedisperse() # Need to dedisperse to inf. freq, otherwise things move.
    std = std.clone()
    sprof = scr.get_Integration(0).get_Profile(0,0)
    stdprof = std.get_Integration(0).get_Profile(0,0)
    psf = psrchive.ProfileShiftFit()
    psf.set_standard(stdprof)
    psf.set_Profile(sprof)
    shift = psf.get_shift()[0]
    std.rotate_phase(-shift)


    tmpl = std.get_data()[0,0,0,:]
    tmpl -= np.amin(tmpl)
    tmpl /= np.amax(tmpl)
    offpulse = tmpl < 0.01
    onpulse  = tmpl > 0.03

    return onpulse,offpulse


def apply_channel_mask(archive,channel_mask):
    for i in channel_mask:
        archive.get_Integration(0).set_weight(int(i),0.0)


def clean_secondstage(archive,offpulse):
    archive = archive.clone()
    archive.dedisperse() # Needs to be dedispersed to make the windows make sense.

    pre_weights = archive.get_weights()[0]
    pre_mask = pre_weights>0

    data = archive.get_data()[0,0,:,:]

    stat = np.std(data[:,offpulse],axis=1)

    stat -= np.median(stat[pre_mask])
    q25, q75 = np.percentile(stat[pre_mask], 25), np.percentile(stat[pre_mask], 75)
    iqr = q75 - q25
    cut_off = iqr * 1.5
    lower, upper = q25 - cut_off, q75 + cut_off
    zap = np.logical_or(stat > upper, stat < lower)

    zap = np.logical_or(zap, np.logical_not(pre_mask)) # should already be zapped, but just in case...

    return zap


def combine_freq(ars):
    fappend = psrchive.FrequencyAppend()
    outar = ars[0]
    fappend.init(outar)
    for ar in ars[1:]:
        fappend.append(outar,ar)
    return outar


def combine_time(ars):
    tappend = psrchive.TimeAppend()
    outar = ars[0]
    tappend.init(outar)
    for ar in ars[1:]:
        tappend.append(outar,ar)
    return outar


def get_wrap_phase(off_regions):
    big_region=off_regions[0]
    for region in off_regions:
        if (region[1]-region[0]) > (big_region[1]-big_region[0]):
            big_region=region
    wrap_phase = (big_region[1]+big_region[0])/2.0
    return wrap_phase


def is_full_period(ar):
    p0=ar.get_Integration(0).get_folding_period()
    length = ar.integration_length()
    return length > 0.99*p0


def make_new_predictor(ar,work_dir,logger):
    start = ar.start_time().in_days() - 0.1
    end = ar.end_time().in_days() + 0.1

    cf=ar.get_centre_frequency()
    bw=ar.get_bandwidth()

    fstart=min(cf+0.5*bw,cf-0.5*bw)
    fend=max(cf+0.5*bw,cf-0.5*bw)

    eph=os.path.join(work_dir,"tmp.eph")
    ar.get_ephemeris().unload(eph)
    site=ar.get_telescope()

    cmd=["tempo2","-f",eph,"-pred"]
    cmd.append("{} {:.2f} {:.2f} {} {} 12 2 3600".format(site,start,end,fstart,fend))
    logger.info("Run tempo2 to make predictor")
    logger.info("run '{}'".format(print_args(cmd)))
    proc=subprocess.Popen(cmd,cwd=work_dir, stderr=subprocess.PIPE, stdout=subprocess.PIPE)
    stdout, stderr = proc.communicate()
    logger.info(stdout.decode("UTF-8"))
    logger.info(stderr.decode("UTF-8"))

    logger.debug("Load predictor")
    pred = ar.get_model()
    pred.load_file(os.path.join(work_dir,"t2pred.dat"))
    logger.debug("Clean up tempo2 files")
    #os.unlink(os.path.join(work_dir,"t2pred.dat")) # We need this file later for multiprocessing
    os.unlink(os.path.join(work_dir,"pred.tim"))
    os.unlink(os.path.join(work_dir,"tmp.eph"))

    return pred



def debaseline(dat, mask,logger):
    nsub, nband, npol, nbin = dat.shape
    for iband in range(nband):
        for ipol in range(npol):
            logger.debug("{} {}".format(iband,ipol))
            dat[:,iband,ipol,:] = gp_smooth(dat[:,iband,ipol,:],mask,logger)
            #dat[:,iband,ipol,:] = spline_smooth(dat[:,iband,ipol,:],mask)

def demean(dat):
    def cdf(x, mu, sigma, F):
        return stats.norm.cdf(x, loc=mu, scale=sigma) * F

    def otsu(indata):
        offset = np.amin(indata)
        gray = indata - offset
        scale = 256 / np.amax(gray)
        gray *= scale
        pixel_number = len(gray)
        mean_weight = 1.0 / pixel_number
        his, bins = np.histogram(gray, np.array(range(0, 257)))
        final_thresh = -1
        final_value = -1
        intensity_arr = np.arange(256)
        for t in bins[1:-1]:
            pcb = np.sum(his[:t])
            pcf = np.sum(his[t:])
            Wb = pcb * mean_weight
            Wf = pcf * mean_weight
            mub = np.sum(intensity_arr[:t] * his[:t]) / float(pcb)
            muf = np.sum(intensity_arr[t:] * his[t:]) / float(pcf)

            value = Wb * Wf * (mub - muf) ** 2
            if value > final_value:
                final_thresh = t
                final_value = value
        return final_thresh / scale + offset

    nsub, nband, npol, nbin = dat.shape
    for iband in range(nband):
        ipol=0 ## assume the mean in I noise is the same as mean in other pol??
        vals = dat[:,iband,ipol,:].flatten().copy()
        ndat=len(vals)
        vals.sort() ## sorted copy of the data
        cd = np.arange(ndat) / ndat
        thresh = otsu(vals)
        Fin = np.sum(vals < thresh) / ndat
        popt, pcov = opt.curve_fit(cdf, vals[vals < thresh], cd[vals < thresh],
                                   p0=[np.mean(vals), np.std(vals), Fin])
        mu, sig, F = popt

        for ipol in range(npol):
            dat[:,iband,ipol,:] -= mu## remove the mean from this band/pol

def gp_smooth(dat,mask,logger):
    nsub,nbin=dat.shape
    logger.debug("gp_smooth {}".format(dat.shape))

    flat = np.reshape(dat,(-1))
    x    = np.linspace(0,nsub,nbin*nsub,endpoint=False)
    xx   = x.reshape(nsub,nbin)


    ox = xx[:,mask].flatten()
    oy = dat[:,mask].flatten()

    nn = np.sum(mask)
    if nn < 4:
        off_x = ox
        off_y = oy
    else:
        ii = np.sort(np.random.choice(len(ox), size=nsub * 4, replace=False))
        off_x = ox[ii]
        off_y = oy[ii]

        off_x = np.concatenate((off_x, ox[::nn], ox[nn // 4::nn]))
        off_y = np.concatenate((off_y, oy[::nn], oy[nn // 4::nn]))

        ii = np.argsort(off_x)
        off_x = off_x[ii]
        off_y = off_y[ii]

    scl = StandardScaler()
    off_y = scl.fit_transform(off_y.reshape(-1, 1)).flatten()

    k=1.0*gp.kernels.RBF(length_scale=1.0, length_scale_bounds=(1.0,256.0))  + gp.kernels.WhiteKernel(noise_level=1.0)
    r = gp.GaussianProcessRegressor(kernel=k,copy_X_train=False)
    r.fit(np.array(off_x).reshape((-1,1)),off_y)

    clean = np.zeros_like(dat)
    logger.debug("form clean {}".format(clean.shape))
    isub=0
    for x_onepulse in xx:
        pred = r.predict(x_onepulse.reshape(-1,1))
        model = scl.inverse_transform(pred.reshape(-1,1)).flatten()
        clean[isub] += dat[isub]-model
        isub += 1

    del r

    logger.debug("done form clean {}".format(clean.shape))

    clean = (clean.T - np.mean(clean[:,mask],axis=1).T).T
    return clean


def spline_smooth(dat, mask):
    nsub,nbin=dat.shape
    flat = np.reshape(dat,(-1))
    x = np.linspace(0,nsub,nbin*nsub,endpoint=False)
    fullmask = np.tile(mask,nsub)
    nspline=nsub*1
    spline_width = nsub/nspline/2.0
    xy = []
    wy = []
    y = []
    for i in range(nspline+1):
        ctr=nsub*i/nspline
        reg=np.logical_and(x>ctr-spline_width, x<ctr+spline_width)
        mmm = np.logical_and(fullmask,reg)
        if np.sum(mmm) > nbin*spline_width/2.0:
            y.append(np.mean(flat[mmm]))
            xy.append(np.mean(x[mmm]))
            wy.append(np.sqrt(np.sum(mmm))/np.std(flat[mmm]))
            print(xy[-1],y[-1])

    spline=interp.UnivariateSpline(xy,y,w=wy)
    return np.reshape(flat-spline(x),(nsub,nbin))



def get_total_length(sf_files):
    length=0
    for sf in sf_files:
        with fits.open(sf) as hdul:
            length += hdul['SUBINT'].header['NSTOT']*hdul['SUBINT'].header['TBIN']

    return length
