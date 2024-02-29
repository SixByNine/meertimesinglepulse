import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.signal as sig
import os
from PIL import Image


def wrap(phase):
    phase = phase%1.0
    return phase

def inwindow(phase,ws,we):
    if ws < we:
        return phase >= ws and phase < we
    else:
        return phase >= ws or phase < we

def make_plot_windows(on_regions,logger):
    plot_windows = []
    for region in on_regions:
        width = max(region[1] - region[0],0.05)


        if width < 0.5:
            w_start = region[0] - 0.5 * width
            w_end = region[1] + 0.5 * width
        else:
            w_start = 0
            w_end = 1


        found = False
        for w in plot_windows:
            if inwindow(wrap(w_start), wrap(w[0]), wrap(w[1])) and inwindow(wrap(w_end), wrap(w[0]), wrap(w[1])):
                # This window is entirely contained within an existing window, so do nothing
                found=True
                break

            # Maybe the start or end is in an existing window?
            if inwindow(wrap(w_start), wrap(w[0]), wrap(w[1])):
                # The window start is in the other window
                found = True
                # extend the old window rather than make a new one.
                w[1] = w_end

            if inwindow(wrap(w_end), wrap(w[0]), wrap(w[1])):
                # The window start is in the other window
                found = True
                # extend the old window rather than make a new one.
                w[0] = w_start

            # Test other way around
            if inwindow(wrap(w[0]), wrap(w_start), wrap(w_end)):
                found = True
                w[0] = w_start

            if inwindow(wrap(w[1]), wrap(w_start), wrap(w_end)):
                found = True
                w[1] = w_end

        if not found:
            plot_windows.append([w_start, w_end])

    # plot_windows.append([-0.1,0.1])
    plot_windows = np.array(plot_windows, dtype=np.float64)

    for w in plot_windows:
        while w[1] < w[0]:
            w[1] += 1.0

        while np.amin(w) > 1.0:
            w -= 1.0
        while np.amin(w) < -0.5:
            w += 1.0



    return plot_windows

def plot_folded_archive(data, template, flo,fhi, zap_chans, ipol, plotname,psrname, plot_windows=None):
    npol,nchan,nbin = data.shape

    badm = np.zeros(nchan,dtype=np.bool)
    for i in zap_chans:
        badm[i] = True
    goodm = np.logical_not(badm)

    fdat = data[ipol,:,:]
    totalI=np.mean(data[0,goodm,:],axis=0)
    totalQ=np.mean(data[1,goodm,:],axis=0)
    totalU=np.mean(data[2,goodm,:],axis=0)
    totalV=np.mean(data[3,goodm,:],axis=0)

    padded = np.pad(fdat, pad_width=((0, 0), (nbin, nbin)), mode='wrap')
    totalI = np.pad(totalI, pad_width=(nbin,nbin), mode='wrap')
    totalQ = np.pad(totalQ, pad_width=(nbin,nbin), mode='wrap')
    totalU = np.pad(totalU, pad_width=(nbin,nbin), mode='wrap')
    totalV = np.pad(totalV, pad_width=(nbin,nbin), mode='wrap')

    tnbin=len(template)
    templateI = np.pad(template, pad_width=(tnbin,tnbin), mode='wrap')
    templateI -= np.amin(templateI)
    templateI /= np.amax(templateI)


    rng =  (np.amax(totalI) - np.amin(totalI))
    templateI *= rng
    templateI += np.amin(totalI) + 0.2*rng

    if ipol == 0:
        cmap=plt.get_cmap("plasma")
        gcmap=plt.get_cmap("gray")
    else:
        cmap=plt.get_cmap("coolwarm")
        gcmap=plt.get_cmap("binary")

    cc = cmap(padded)

    vmax = np.amax(padded[goodm])
    vmin = np.amin(padded[goodm])
    if ipol > 0:
        vmax = max(vmax,-vmin)
        vmin = min(-vmax, vmin)
        padded[badm] = (np.abs(padded[badm])-vmax)/2.0
    cc[goodm] = cmap((padded[goodm]-vmin)/(vmax-vmin))

#    vmax = np.amax(padded[badm])
#    vmin = np.amin(padded[badm])
#    if ipol > 0:
#        vmax = max(vmax,-vmin)
#        vmin = min(-vmax, vmin)
    cc[badm] = gcmap((padded[badm]-vmin)/(vmax-vmin))


    x = np.linspace(-1, 2, 3 * nbin, endpoint=False)
    tx = np.linspace(-1, 2, 3 * tnbin, endpoint=False)

    def f(a0,a1):
        a0.imshow(cc, interpolation='nearest', aspect='auto', origin='lower', extent=[-1, 2, flo,fhi])
        a1.plot(x, totalV, color='blue', alpha=0.7)
        a1.plot(x, totalQ, color='purple',alpha=0.7)
        a1.plot(x, totalU, color='orange', alpha=0.7)
        a1.plot(x, totalI, color='k', alpha=0.7)
        a1.plot(tx, templateI, color='gray')

    fig,a0,a1 = do_plot(f,plot_windows=plot_windows,figsize=(6,12))

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname,transparent=False)
    plt.close(fig)






def do_plot(plot_fn, plot_windows=None, figsize=(6,7.68),*args, **kwargs):
    if plot_windows is None:
        f, (a0, a1) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]}, sharex=True,figsize=figsize)
        f.tight_layout()
        f.subplots_adjust(hspace=0, top=0.9)
        a0.set_xlim(0,1)
        a1.tick_params(labelleft=False)
        plot_fn(a0,a1,*args, **kwargs)
    else:
        nwindow = len(plot_windows)
        f, axs = plt.subplots(2, nwindow, gridspec_kw={'height_ratios': [3, 1]},figsize=figsize)
        f.tight_layout()
        f.subplots_adjust(hspace=0, wspace=0.1, top=0.9)
        iw = 0
        for w in plot_windows:
            if nwindow > 1:
                a0 = axs[0][iw]
                a1 = axs[1][iw]
            else:
                a0 = axs[0]
                a1 = axs[1]

            a0.tick_params(labelbottom=False)

            a1.tick_params(labelleft=False)

            if iw > 0:
                a0.tick_params(labelleft=False)

            plot_fn(a0,a1, *args, **kwargs)

            a0.set_xlim(w[0], w[1])
            a1.set_xlim(w[0], w[1])

            iw += 1
    return f,a0,a1

def plot_position_angle(x,y0, pa, lin, lin_rms, totalprof, totallin, totalcirc, plotname, psrname, plot_windows=None):

    pa = pa.copy()
    lin = lin.copy()
    nsub,nbin = pa.shape
    pac = np.zeros((pa.shape[0], pa.shape[1], 3))
    pa -= -90.0
    pa /= 180.0


    pac = matplotlib.cm.hsv(pa)

    lin -= lin_rms
    lin /= 5*lin_rms
    lin[lin<0]=0.0
    lin[lin>1]=1.0
    pac[:, :, 3] = lin

    def f(a0,a1):
        a0.imshow(pac, interpolation='nearest', aspect='auto', origin='lower', extent=[-1, 2, y0 + 0, y0 + nsub])
        a1.plot(x, totallin, color='red')
        a1.plot(x, totalcirc, color='blue', alpha=0.7)
        a1.plot(x, totalprof[0], color='k', alpha=0.7)

    fig,a0,a1 = do_plot(f,plot_windows)

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)

def plot_lin_frac(x,y0, data, lin, totalprof, totallin, lin_rms, plotname, psrname, plot_windows=None):
    nsub,npol,nbin = data.shape
    lin_f=lin/data[:,0,:]
    linc=matplotlib.cm.plasma(lin_f)
    linc[np.abs(lin_f) < 3*np.abs(lin_rms/data[:,0,:]),3]=0
    totalfrac = totallin/totalprof[0]

    # we averaged nsub pulses, so error comes down
    total_lin_rms = lin_rms/np.sqrt(float(nsub))/totalprof[0]
    totalfrac[totalfrac < 3*np.abs(lin_rms)] = 0
    def f(a0,a1):
        a0.imshow(linc, interpolation='nearest', aspect='auto', origin='lower', extent=[-1, 2, y0 + 0, y0 + nsub])
        a1.plot(x,totalfrac,color='darkred',ls='None',marker='.')
        a1.plot(x,totallin/np.amax(totalprof[0]),color='red',alpha=0.4)
        a1.plot(x,totalprof[0]/np.amax(totalprof[0]),color='k',alpha=0.4)
        a1.set_ylim(0.002,1)

    fig,a0,a1 = do_plot(f,plot_windows)

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)

def plot_cir_frac(x,y0, data, cir_rms, totalprof, plotname, psrname, plot_windows=None):
    nsub,npol,nbin = data.shape
    cir = np.abs(data[:,3,:])
    totalcir = np.abs(totalprof[3])
    cir_f=cir/data[:,0,:]
    circ=matplotlib.cm.plasma(cir_f)
    circ[np.abs(cir_f) < 3*np.abs(cir_rms/data[:,0,:]),3]=0

    total_cir_rms = cir_rms/np.sqrt(nsub)/totalprof[0]

    totalfrac = totalcir/totalprof[0]

    totalfrac[np.abs(totalfrac) < 3*np.abs(total_cir_rms)] = 0
    def f(a0,a1):
        a0.imshow(circ, interpolation='nearest',aspect='auto', origin='lower', extent=[-1, 2, y0 + 0, y0 + nsub])
        a1.plot(x,totalfrac,color='darkblue',ls='None',marker='.')
        a1.plot(x,totalcir/np.amax(totalprof[0]),color='blue',alpha=0.4)
        a1.plot(x,totalprof[0]/np.amax(totalprof[0]),color='k',alpha=0.4)
        a1.set_ylim(0.002,1)

    fig,a0,a1 = do_plot(f,plot_windows)

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)


def plot_single_pol(x, y0, data, totalprof, plotname, psrname, ipol=0, plot_windows=None):
    nsub,npol,nbin = data.shape
    if ipol==0:
        cmap=plt.get_cmap('magma')
        vmin = np.amin(data[:,ipol,:])
        vmax = np.amax(data[:,ipol,:])
    else:
        cmap=plt.get_cmap('coolwarm')
        vmax = max(np.amax(data[:,ipol,:]), -np.amin(data[:,ipol,:]))
        vmin = -vmax

    def f(a0,a1):
        a0.imshow(data[:, ipol, :], interpolation='nearest',aspect='auto', origin='lower', cmap=cmap, extent=[-1, 2, y0 + 0, y0 + nsub],vmax=vmax, vmin=vmin)
        color='k'
        if ipol==1:
            color='purple'
        if ipol==2:
            color='orange'
        if ipol==3:
            color='blue'
        a1.plot(x, totalprof[ipol],color=color)
        if not ipol == 0:
            a1.plot(x, totalprof[0],color='k')

    fig,a0,a1 = do_plot(f,plot_windows)

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)


def plot_2dfs(dat,plotname,psrname, plot_windows):
    nsub, npol, nbin = dat.shape

    cmap=plt.get_cmap("BuGn")

    I = np.array(dat[:,0,:])
    I -= np.mean(I,axis=0)

    nfft = max(1,int(np.round(nsub / 256.0)))

    fftlen = int(np.floor(nsub / nfft))

    I = I[:nfft*fftlen]

    I = np.reshape(I, (nfft,fftlen,nbin))

    phases=np.linspace(0,1,nbin,endpoint=False)

    figsize=(6,6)

    # Here we have to do some copy-paste rather than call do-plot as we want to FFT each part of the plot separately
    # And the plot window definitions are kind of confusing. Possibly it can be dealt with using do_plot in future
    nwindow = len(plot_windows)
    fig, axs = plt.subplots(2, nwindow, gridspec_kw={'height_ratios': [3, 1]}, figsize=figsize)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0, wspace=0.1, top=0.9)
    iw = 0
    for w in plot_windows:
        if nwindow > 1:
            a0 = axs[0][iw]
            a1 = axs[1][iw]
        else:
            a0 = axs[0]
            a1 = axs[1]

        a0.tick_params(labelbottom=False)

        a1.tick_params(labelleft=False)

        if iw > 0:
            a0.tick_params(labelleft=False)

        mask = np.logical_and(phases > w[0], phases < w[1])
        ndat = np.sum(mask)

        CC = np.power(np.abs(np.fft.fft2(I[:,:,mask])), 2)
        CC = np.sum(CC, axis=0)

        CC = np.fft.fftshift(CC)

        freq_X = np.fft.fftfreq(ndat, d=1.0 / nbin)

        freq_Y = np.fft.fftfreq(fftlen)

        freq_X = np.fft.fftshift(freq_X)
        freq_Y = np.fft.fftshift(freq_Y)


        a0.imshow(np.sqrt(CC[fftlen//2+1:,::-1]), interpolation='nearest',aspect='auto', origin='lower', cmap=cmap, extent=[freq_X[0],freq_X[-1],freq_Y[fftlen//2+1],freq_Y[-1]])
        a1.plot(freq_X, np.sum(CC,axis=0), color='k')
        a0.set_xlim(freq_X[0],freq_X[-1])
        a1.set_xlim(freq_X[0],freq_X[-1])

        iw += 1


    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)





def plot_ped(dat,plotname,psrname, onmask, offmask):
    nsub, npol, nbin = dat.shape

    offmask = offmask.copy()
    onmask = onmask.copy()

    i = np.arange(len(offmask))
    while np.sum(onmask) < np.sum(offmask):
        d = np.sum(offmask) - np.sum(onmask)
        j = np.random.choice(i[offmask])
        offmask[j] = False



    onvals = np.mean(dat[:,0,onmask],axis=1)
    offvals = np.mean(dat[:,0,offmask],axis=1)

    fig = plt.figure(figsize=(6,6))

    edges = np.histogram_bin_edges(np.concatenate([onvals,offvals]),bins='auto')

    n,_,_ = plt.hist(onvals, color='k', alpha=0.7, density=True, bins=edges)
    plt.hist(offvals, color='blue', alpha=0.7, density=True, bins=edges)
    plt.xlabel("Pulse Intensity")
    plt.ylabel("Density")
    plt.ylim(0,np.amax(n)*2.0)

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)



def plot_lrf_spec(dat,plotname,psrname,plot_windows=None):
    nsub, npol, nbin = dat.shape

    totalprof = np.mean(dat[:,0,:],axis=0)
    total_sigma = np.std(dat[:,0,:],axis=0)

    cmap=plt.get_cmap("OrRd")

    I = np.array(dat[:,0,:])
    I -= np.mean(I,axis=0)

    nfft = max(1,int(np.round(nsub / 256.0)))

    fftlen = int(np.floor(nsub / nfft))

    I = I[:nfft*fftlen]

    I = np.reshape(I, (nfft,fftlen,nbin))

    CC = np.power(np.abs(np.fft.rfft(I,axis=1)),2)
    CC = np.mean(CC,axis=0)

    freq=np.fft.rfftfreq(fftlen)

    mod_index = total_sigma/totalprof

    padded = np.pad(CC, pad_width=((0, 0), (nbin, nbin)), mode='wrap')
    totalprof = np.pad(totalprof, pad_width=(nbin,nbin), mode='wrap')
    mod_index = np.pad(mod_index, pad_width=(nbin,nbin), mode='wrap')

    mod_mask = np.logical_and(mod_index < 3.0, mod_index > 0)

    x = np.linspace(-1, 2, 3 * nbin, endpoint=False)

    totalprof /= np.amax(totalprof) # Normalise for plotting against modulation index
    mod_index /= 3.

    def f(a0, a1):
        a0.imshow(np.sqrt(padded[1:,:]), interpolation='nearest', aspect='auto', origin='lower', cmap=cmap, extent=[-1, 2, freq[1], freq[-1]])
        a1.plot(x, totalprof, color='k')
        a1.plot(x[mod_mask], mod_index[mod_mask], color='gray',marker='.',ls='None')

    fig, a0, a1 = do_plot(f, plot_windows,figsize=(6,6))

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)



def plot_autocorr(dat,plotname,psrname,plot_windows=None):
    nsub, npol, nbin = dat.shape
    totalprof = np.mean(dat,axis=0)

    cmap=plt.get_cmap("PuRd")

    I = np.array(dat[:,0,:])
    I -= np.mean(I,axis=0)
    CC = np.zeros_like(I)
    for i in range(nbin):
        CC[:, i] = sig.correlate(I[:, i], I[:, i], mode='same')

    CC /= CC[nsub//2]

    CC = CC[nsub//2+1:]

    nlag = CC.shape[0]
    if nlag > 100:
        nlag=100
        CC = CC[:nlag]

    padded = np.pad(CC, pad_width=((0, 0), (nbin, nbin)), mode='wrap')
    totalprof = np.pad(totalprof, pad_width=(nbin,nbin), mode='wrap')

    x = np.linspace(-1, 2, 3 * nbin, endpoint=False)

    def f(a0, a1):
        a0.imshow(padded, interpolation='nearest', aspect='auto', origin='lower', cmap=cmap, extent=[-1, 2, 0, nlag])
        a1.plot(x, totalprof[0], color='k')

    fig, a0, a1 = do_plot(f, plot_windows,figsize=(6,6))

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)


def plot_pulse_intensity_hist(dat,plotname,psrname,plot_windows=None):
    npulse, npol, nbin = dat.shape

    totalprof = np.mean(dat,axis=0)

    cmap=plt.get_cmap("pink")

    nhist = int(npulse / 5.0)
    if nhist < 10:
        nhist = 10
    if nhist > 100:
        nhist = 100

    hist_bins = np.linspace(0, np.amax(dat), nhist+1,endpoint=True)
    intensity_histogram = np.zeros((nbin, nhist))
    for ibin in range(nbin):
        intensity_histogram[ibin] = np.histogram(dat[:, 0, ibin], bins=hist_bins)[0]
        intensity_histogram[ibin] /= np.amax(intensity_histogram[ibin])

    padded = np.pad(intensity_histogram.T, pad_width=((0, 0), (nbin, nbin)), mode='wrap')


    totalprof = np.pad(totalprof, pad_width=(nbin,nbin), mode='wrap')
    # The X-axis of the plot in phase
    x = np.linspace(-1, 2, 3 * nbin, endpoint=False)

    def f(a0,a1):
        a0.imshow(np.sqrt(padded), interpolation='nearest', aspect='auto', origin='lower', cmap=cmap, extent=[-1, 2, 0, np.amax(dat)])
        a1.plot(x, totalprof[0], color='k')

    fig,a0,a1 = do_plot(f,plot_windows,figsize=(6,6))

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)


def plot_pulse_pa_hist(dat,plotname,psrname,plot_windows=None):
    npulse, npol, nbin = dat.shape

    totalprof = np.mean(dat,axis=0)

    cmap=plt.get_cmap("viridis")

    nhist = int(npulse / 5.0)
    if nhist < 10:
        nhist = 10
    if nhist > 100:
        nhist = 100

    pa = 0.5 * np.rad2deg(np.arctan2(dat[:, 2, :], dat[:, 1, :]))

    hist_bins = np.linspace(-90, 90, nhist+1,endpoint=True)
    pa_histogram = np.zeros((nbin, nhist))
    for ibin in range(nbin):
        pa_histogram[ibin] = np.histogram(pa[:, ibin], bins=hist_bins)[0]

    padded = np.pad(pa_histogram.T, pad_width=((0, 0), (nbin, nbin)), mode='wrap')
    totalprof = np.pad(totalprof, pad_width=(nbin,nbin), mode='wrap')
    # The X-axis of the plot in phase
    x = np.linspace(-1, 2, 3 * nbin, endpoint=False)

    def f(a0,a1):
        a0.imshow(padded, aspect='auto', origin='lower', cmap=cmap, extent=[-1, 2, -90,90])
        a1.plot(x, totalprof[0], color='k')
        a1.plot(x, totalprof[1], color='purple')
        a1.plot(x, totalprof[2], color='orange')
        a1.plot(x, totalprof[3], color='b')

    fig,a0,a1 = do_plot(f,plot_windows,figsize=(6,6))

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname)
    plt.close(fig)


def squash_images(work_dir,imglist):
    for filename in imglist:
        img = Image.open(os.path.join(work_dir,filename))
        im2 = img.convert('RGB').convert('P', palette=Image.ADAPTIVE)
        im2.save(os.path.join(work_dir,filename), format='PNG')


def plot_lrfs2(dat, plotname, psrname, plot_window=None, offmask=None, start=0, length=256):
    nsub, npol, nbin = dat.shape
    if nsub < start+length:
        length = nsub-start
    pw = plot_window

    totalprof = np.mean(dat[start:length,0,:],axis=0)
    total_sigma = np.std(dat[start:length,0,:],axis=0)

    cmap=plt.get_cmap("OrRd")

    I = np.array(dat[start:length,0,:])
    I -= np.mean(I, axis=0)

    fft = np.fft.rfft(I, axis=0)
    CC = np.abs(fft)

    freq = np.fft.rfftfreq(length)

    mod_index = total_sigma/totalprof
    padded = np.pad(CC, pad_width=((0, 0), (nbin, nbin)), mode='wrap')
    totalprof = np.pad(totalprof, pad_width=(nbin,nbin), mode='wrap')
    mod_index = np.pad(mod_index, pad_width=(nbin,nbin), mode='wrap')

    # on-window only
    if (offmask is None) or not (False in offmask):  # sometimes offmask is all True?!
        inten = np.sum(padded, axis=1)
    else:
        offmask= np.pad(offmask, pad_width=(nbin,nbin), mode='wrap')  # padding
        inten = np.zeros(len(padded))
        for i in range(len(padded)):
            for j in range(len(padded[i])):
                if offmask[j] == False:
                    inten[i] = inten[i] + padded[i][j]

    mx = np.amax(inten)
    ind = np.where(inten==mx)[0][0]
    ffph_ = np.degrees(np.angle(fft[ind]))
    xph = np.linspace(pw[0], pw[1], len(ffph_), endpoint=True)
    p3 = 1. / freq[ind]

    mod_mask = np.logical_and(mod_index < 3.0, mod_index > 0)

    x = np.linspace(-1, 2, 3 * nbin, endpoint=False)

    totalprof /= np.amax(totalprof) # Normalise for plotting against modulation index
    mod_index /= 3.

    # PLOT

    matplotlib.rc("font", size=6.)
    matplotlib.rc("axes", linewidth=0.5)
    matplotlib.rc("lines", linewidth=0.5)
    #matplotlib.rc('text', usetex=True) # does not work

    fig = plt.figure(figsize=(3.14961, 4.33071))  # 8cm x 11cm
    plt.subplots_adjust(left=0.13, bottom=0.08, right=0.90, top=0.87, wspace=0., hspace=0.)

    ax = plt.subplot2grid((5, 3), (0, 1), colspan=2)
    plt.minorticks_on()
    plt.scatter(xph, ffph_, marker=".", c="grey", s=3.)
    ax.xaxis.set_label_position("top")
    ax.xaxis.set_ticks_position("top")
    plt.xlim(pw[0],pw[1])
    plt.xlabel("phase")
    plt.ylabel("FFT phase")
    plt.tick_params(labeltop=True, labelbottom=False, which="both", bottom=False, top=True)

    plt.subplot2grid((5, 3), (1, 0), rowspan=3)
    plt.minorticks_on()
    plt.plot(inten, freq, c="grey")
    plt.axhline(y=freq[ind], c="red")
    plt.ylim(freq[0], freq[-1])
    plt.xlabel("intensity")
    plt.ylabel("frequency")

    plt.subplot2grid((5, 3), (1, 1), rowspan=3, colspan=2)
    plt.imshow(padded[1:,:], interpolation='nearest', aspect='auto', origin='lower', cmap=cmap, extent=[-1, 2, freq[1], freq[-1]])
    plt.xlim(pw[0],pw[1])
    plt.tick_params(labelleft=False, labelbottom=False)

    ax2 = plt.subplot2grid((5, 3), (4, 1), colspan=2)
    plt.minorticks_on()
    ax2.yaxis.set_label_position("right")
    ax2.yaxis.set_ticks_position("right")
    plt.plot(x, totalprof, color='k')
    plt.scatter(x[mod_mask], mod_index[mod_mask], color='gray', marker='.', s=1.5)
    plt.xlim(pw[0], pw[1])
    plt.xlabel("phase")

    plt.suptitle("{} (P_3={} P)".format(psrname, p3))
    plt.savefig(plotname, dpi=300)
    #plt.savefig(plotname.replace(".png", ".pdf"))
    plt.close(fig)


def plot_p3evolution(dat, plotname, psrname, offmask=None, start=0, length=256, step=1):
    nsub, npol, nbin = dat.shape
    if nsub < start+length:
        length = nsub-start

    cmap = plt.get_cmap("OrRd")

    p3_ = []
    startno_ = []
    freqs_ = []

    for i in range(start, nsub-length, step):
        I = np.array(dat[i:i+length, 0, :])
        I -= np.mean(I, axis=0)

        fft = np.fft.rfft(I, axis=0)
        CC = np.abs(fft)
        freq = np.fft.rfftfreq(length)

        # on-window only
        if offmask is None or not (False in offmask):  # sometimes offmask is all True?
            inten = np.sum(CC, axis=1)
        else:
            inten = np.zeros(len(CC))
            for ii in range(len(CC)):
                for j in range(len(CC[ii])):
                    if offmask[j] == False:
                        inten[ii] = inten[ii] + CC[ii][j]

        freqs_.append(inten)
        mx = np.amax(inten)
        ind = np.where(inten==mx)[0][0]
        p3 = 1. / freq[ind]
        p3_.append(p3)
        startno_.append(i)

    if len(freqs_) == 0:
        wrn = "# WARNING: No P3 evolution plot (check data size)."
        print(wrn)
        fig = plt.figure(figsize=(3.14961, 4.33071))  # 8cm x 11cm
        plt.title("{}".format(psrname))
        plt.suptitle("{}".format(wrn))
        plt.savefig(plotname, dpi=300)
        plt.close(fig)
        return

    fre = np.sum(freqs_, axis=0)
    x = np.linspace(0., 0.5, len(fre), endpoint=True)

    # PLOT

    matplotlib.rc("font", size=6.)
    matplotlib.rc("axes", linewidth=0.5)
    matplotlib.rc("lines", linewidth=0.5)
    #matplotlib.rc('text', usetex=True) # does not work

    fig = plt.figure(figsize=(3.14961, 4.33071))  # 8cm x 11cm
    plt.subplots_adjust(left=0.13, bottom=0.08, right=0.90, top=0.87, wspace=0., hspace=0.)

    plt.subplot2grid((5, 3), (0, 0), rowspan=4)
    plt.minorticks_on()
    plt.scatter(p3_, startno_, marker=".", c="grey", s=2.)
    plt.ylim(startno_[0], startno_[-1])
    plt.xlabel("P_3")
    plt.ylabel("start period no.")

    plt.subplot2grid((5, 3), (0, 1), rowspan=4, colspan=2)
    plt.imshow(freqs_, origin="lower", cmap=cmap, interpolation='none', aspect='auto', extent=[0, 0.5, 0, startno_[-1]])
    plt.xlim(0., 0.5)
    plt.tick_params(labelleft=False, labelbottom=False)

    ax = plt.subplot2grid((5, 3), (4, 1), colspan=2)
    ax.yaxis.set_label_position("right")
    ax.yaxis.set_ticks_position("right")
    plt.minorticks_on()
    plt.plot(x, fre, color='k')
    plt.xlim(0, 0.5)
    plt.xlabel("frequency")

    plt.suptitle("{}".format(psrname))
    plt.savefig(plotname, dpi=300)
    #plt.savefig(plotname.replace(".png", ".pdf"))
    plt.close(fig)
