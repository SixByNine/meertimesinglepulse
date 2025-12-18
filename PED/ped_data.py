import os,sys
import pathlib
mtsp=os.path.join(pathlib.Path(__file__).parent.absolute().parent,"MTSP")
sys.path.append(mtsp)
from MTSP_functions import windows_to_mask, debaseline
import numpy as np
import json

import scipy.stats as stats
import scipy.interpolate as interp

class MTSP_dataset:
    def __init__(self):
        pass

    def save(self,outpath):
        np.savez_compressed(os.path.join(outpath, "ped_data.npz"),
                onvals=self.onvals,
                offvals=self.offvals,
                psr=self.psr,
                obsn=self.obsn,
                zapped=self.zapped,
                orig_npulse=self.orig_npulse,
                            avgpulse=self.avgpulse, onmask=self.onmask, offmask=self.offmask,
                            orig_onvals=self.orig_onvals, orig_offvals=self.orig_offvals,
                            bad=self.bad,flags=self.flags)


    def cont(self,path):
        ld = np.load(path)
        self.onvals=ld['onvals']
        self.offvals=ld['offvals']
        self.psr=ld['psr']
        self.obsn=ld['obsn']

        self.zapped=ld['zapped']
        self.orig_npulse=ld['orig_npulse']
        self.avgpulse=ld['avgpulse']
        self.onmask=ld['onmask']
        self.offmask=ld['offmask']
        self.orig_onvals=ld['orig_onvals']
        self.orig_offvals = ld['orig_offvals']
        self.bad = ld['bad']
        self.flags=ld['flags']

    def load(self,path):
        with open(os.path.join(path,"pipeline_info.json")) as f:
            pl_nfo = json.load(f)
            onwindows = np.array(pl_nfo['windows']['on'],dtype=float)
            offwindows = np.array(pl_nfo['windows']['off'],dtype=float)
            print("on",onwindows)
            self.flags = []
            print("off",offwindows)
            dat = np.load(os.path.join(path,pl_nfo['output_data']['plots']['dat'][0]))
            dat= dat['dat']
            dat = dat[:,0,:]

            self.psr  = pl_nfo['psr']['name']
            self.obsn = pl_nfo['input_data']['utc']

            npulse,nbin = dat.shape

            phases=np.linspace(0, 1, nbin, endpoint=False)
            off = windows_to_mask(offwindows[0],phases)
            for off_region in offwindows:
                off = np.logical_or(off,windows_to_mask(off_region,phases))

            on = windows_to_mask(onwindows[0],phases)
            for on_region in onwindows:
                on = np.logical_or(on,windows_to_mask(on_region,phases))

            offmask = off.copy()
            onmask = on.copy()


            self.onvals = np.mean(dat[:,onmask],axis=1)
            self.offvals=None


            if np.sum(onmask) > 0.8*np.sum(offmask):
                ### OK - we have an issue
                self.flags.append("SUPERWIDE")
                print("THIS IS A SUPER WIDE PULSAR. ALL BETS ARE OFF.")
                print("Lets see if we have an estimate of the off-pulse  RMS from elsewhere so we can fake it.")
                ## can we estimate the noise RMS from the profile? (risky, but what else can we do?)
                try:
                   with open("superwide_rms") as swf:
                       for line in swf:
                           e=line.split()
                           if e[0] == self.psr+"/"+self.obsn:
                               superwide_rms = float(e[1]) ## this is the RMS averaged over whole band
                               scaled_rms = superwide_rms/np.sqrt(np.sum(onmask))
                               self.flags.append("SWRMS {}".format(scaled_rms))
                               self.offvals = np.random.normal(0,scale=scaled_rms,size=len(self.onvals))
                except Exception as e:
                    print("ERROR with swrms")
                if self.offvals is None:
                    self.flags.append("SUPERWIDE_ERROR")

            if self.offvals is None:
                THIRD_STAGE_BASELINE_SMOOTH=False
                with open("extra_clean") as f:
                    for line in f:
                        e = line.split()
                        if e[0] == self.psr + "/" + self.obsn:
                            THIRD_STAGE_BASELINE_SMOOTH=True
                            self.flags.append("3BL_CLN")
                            print("Extra clean")
                ### Run a third stage RFI cleaning... (might need to update hte pipeline?)
                if THIRD_STAGE_BASELINE_SMOOTH:

                    window_width = np.sum(onmask)*2
                    window_step = window_width * 2
                    npls, nbin = dat.shape
                    nwindow = npls * nbin // window_step

                    med_y = np.zeros(nwindow)
                    med_x = np.zeros(nwindow)

                    flat_data = dat[:, :].flatten()
                    flat_offmask = np.tile(offmask, npls)
                    x = np.arange(len(flat_data))

                    off_x = x[flat_offmask]
                    off_y = flat_data[flat_offmask]
                    for iwindow in range(nwindow):
                        window_start = iwindow * window_step
                        window_end = window_start + window_width

                        mm = np.logical_and(off_x > window_start, off_x < window_end)
                        med_x[iwindow] = np.median(off_x[mm])
                        med_y[iwindow] = np.median(off_y[mm])
                    smooth_model = interp.interp1d(med_x, med_y, fill_value='extrapolate', kind='cubic')

                    flat_data -= smooth_model(x)
                    dat = flat_data.reshape(dat.shape)

                for i in np.roll(np.arange(len(offmask)),len(offmask)//2):
                    if offmask[i] and np.sum(offmask) > np.sum(onmask):
                        offmask[i] = False

                ALTERNATE_OFFVALS=False
                if ALTERNATE_OFFVALS:
                    i=np.argmax(offmask)
                    n=np.sum(offmask)
                    offmask=np.zeros_like(offmask)
                    offmask[i]=True
                    self.offvals = np.mean(dat[:, offmask], axis=1)/np.sqrt(n)
                else:
                    self.offvals = np.mean(dat[:,offmask],axis=1)


            self.orig_onvals=self.onvals
            self.orig_offvals=self.offvals
            self.orig_npulse=len(self.onvals)

        chop_first=0
        try:
            with open("chop_first_pulses") as chopf:
                for line in chopf:
                    e = line.split()
                    if e[0] == self.psr + "/" + self.obsn:
                        chop_first = int(e[1])  ## number of pulses to chop at start
        except:
            pass
        chop_last = 0
        try:
            with open("chop_last_pulses") as chopf:
                for line in chopf:
                    e = line.split()
                    if e[0] == self.psr + "/" + self.obsn:
                        chop_last = int(e[1])  ## number of pulses to chop at end (for e.g. 0737)
        except:
            pass



        self.bad=np.zeros(self.orig_npulse,dtype=bool)
        if chop_first > 0:
            print("CHOP FIRST {}".format(chop_first))
            self.flags.append("CHOP_FIRST {}".format(chop_first))
            self.bad[:chop_first]=True
        if chop_last > 0:
            print("CHOP LAST {}".format(chop_last))
            self.flags.append("CHOP_LAST {}".format(chop_last))
            self.bad[-chop_last:] = True

        try:
            with open("zap_list") as chopf:
                for line in chopf:
                    e = line.split()
                    if e[0] == self.psr + "/" + self.obsn:
                        self.flags.append("MAN_ZAP {}".format(len(e)-1))
                        print("Manual Zap: {}".format(len(e)-1))
                        for c in e[1:]:
                            self.bad[int(c)] = True
        except:
            pass

        if np.sum(onmask) == np.sum(offmask):
            ## this cleaning doesn't work for SUPERWIDE pulsars
            self.clean(np.std(dat[:,off],axis=1))
        self.clean(self.orig_offvals)

        self.avgpulse = np.mean(dat[np.logical_not(self.bad), :], axis=0)
        self.onmask = onmask
        self.offmask = offmask

        shapiro,shapiro_p = stats.shapiro(self.offvals) ## test off pulse for Gaussianity
        if shapiro_p < 0.05:
            self.flags.append("NORMOFF_ERR_SHAPIRO")

        anderson_stat,critval,sig_level = stats.anderson(self.offvals,dist='norm')
        if anderson_stat > critval[np.argmin(abs(sig_level-5.0))]:
            self.flags.append("NORMOFF_ERR_ANDERSON")
        print(self.flags)


    def clean(self,stat):
        u=np.percentile(stat,75)
        l=np.percentile(stat,25)
        iqr=u-l

        u += 1.5*iqr
        l -= 1.5*iqr

        self.bad = np.logical_or(np.logical_or(stat < l, stat > u),self.bad)
        self.onvals = self.orig_onvals[np.logical_not(self.bad)]
        self.offvals = self.orig_offvals[np.logical_not(self.bad)]
        print("Zapped {} pulses".format(np.sum(self.bad)))
        self.zapped=np.sum(self.bad)

