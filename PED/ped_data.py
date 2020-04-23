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
        np.savez_compressed(os.path.join(outpath, "data.npz"),
                onvals=self.onvals,
                offvals=self.offvals,
                psr=self.psr,
                obsn=self.obsn,
                zapped=self.zapped,
                orig_npulse=self.orig_npulse,
                            avgpulse=self.avgpulse, onmask=self.onmask, offmask=self.offmask)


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

    def load(self,path):
        with open(os.path.join(path,"pipeline_info.json")) as f:
            pl_nfo = json.load(f)
            onwindows = np.array(pl_nfo['windows']['on'],dtype=float)
            offwindows = np.array(pl_nfo['windows']['off'],dtype=float)
            print("on",onwindows)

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

            while np.sum(onmask) > np.sum(offmask):
                onmask[np.random.choice(len(onmask))] = False



            self.onvals = np.mean(dat[:,onmask],axis=1)
            self.offvals = np.mean(dat[:,offmask],axis=1)
            self.orig_onvals=self.onvals
            self.orig_offvals=self.offvals
            self.orig_npulse=len(self.onvals)



        self.bad=np.zeros(self.orig_npulse,dtype=bool)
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

