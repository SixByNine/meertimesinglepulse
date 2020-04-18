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
                obsn=self.obsn)


    def cont(self,path):
        ld = np.load(path)
        self.onvals=ld['onvals']
        self.offvals=ld['offvals']
        self.psr=ld['psr']
        self.obsn=ld['obsn']

    def load(self,path):
        with open(os.path.join(path,"pipeline_info.json")) as f:
            pl_nfo = json.load(f)
            onwindows = np.array(pl_nfo['windows']['on'],dtype=float)
            offwindows = np.array(pl_nfo['windows']['off'],dtype=float)
            dat = np.load(os.path.join(path,pl_nfo['output_data']['plots']['dat'][0]))
            dat= dat['dat']
            dat = dat[:,0,:]

            self.psr  = pl_nfo['psr']['name'].replace("-","−")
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


            if False:
                i = np.arange(len(offmask))
                while np.sum(onmask) < np.sum(offmask):
                    d = np.sum(offmask) - np.sum(onmask)
                    j = np.random.choice(i[offmask])
                    offmask[j] = False
                self.offvals = np.mean(dat[:,offmask],axis=1)
            else:
                choose = np.sum(onmask)
                npulse=dat.shape[0]
                offdat = np.zeros((npulse,choose))
                for i in range(npulse):
                    offdat[i] = np.random.choice(dat[i,offmask],choose)
                self.offvals = np.mean(offdat,axis=1)

            self.onvals = np.mean(dat[:,onmask],axis=1)
