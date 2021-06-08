import os,sys
import pathlib
mtsp=os.path.join(pathlib.Path(__file__).parent.absolute().parent,"MTSP")
sys.path.append(mtsp)
from MTSP_functions import windows_to_mask, debaseline
import numpy as np
import json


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

            for i, v in enumerate(offmask):
                if v and np.sum(offmask) > np.sum(onmask):
                    offmask[i] = False

            self.onvals = np.mean(dat[:,onmask],axis=1)

            if np.sum(onmask) > np.sum(offmask):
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
                    self.flags.append("SUPERWIDE_ERROR")
                    self.offvals = np.mean(dat[:, offmask], axis=1) # this is junk, but what can we do...
            else:
                ## all is well :)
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

        self.bad=np.zeros(self.orig_npulse,dtype=bool)
        if chop_first > 0:
            print("CHOP FIRST {}".format(chop_first))
            self.flags.append("CHOP_FIRST {}".format(chop_first))
            self.bad[:chop_first]=True
        if np.sum(onmask) == np.sum(offmask):
            ## this cleaning doesn't work for SUPERWIDE pulsars
            self.clean(np.std(dat[:,off],axis=1))
        self.clean(self.orig_offvals)

        self.avgpulse = np.mean(dat[np.logical_not(self.bad), :], axis=0)
        self.onmask = onmask
        self.offmask = offmask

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

