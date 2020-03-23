import os, sys
import numpy as np
from astropy import time


def make_jones_index(path):
    idx = []
    for jf in os.scandir(path):
        if jf.name.endswith(".jones"):
            refant="*"
            with open(jf) as f:
                for line in f:
                    if line.startswith("#"):
                        line=line.strip()
                        line = line.strip("# ")
                        e = line.split(":")
                        if len(e) > 1:
                            if e[0]=='reference antenna name':
                                refant=e[1].strip()
                    else:
                        continue
            mjd,freq = np.loadtxt(jf.path,usecols=(0,1),unpack=True)
            freq_lo = np.amin(freq)
            freq_hi = np.amax(freq)
            at = time.Time(float(mjd[0]),format='mjd')
            idx.append([jf.path, at.unix, mjd[0], freq_lo, freq_hi,refant])
        elif jf.is_dir():
            #idx.extend(make_jones_index(jf.path))
            pass
    return idx

if __name__ == "__main__":
    idx = make_jones_index(sys.argv[1])
    for e in idx:
        print("{:<80s} {:20.2f} {:20.8f} {:20.1f} {:20.1f} {:4s}".format(e[0],e[1],e[2],e[3],e[4],e[5]))
