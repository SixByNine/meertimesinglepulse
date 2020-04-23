#!/usr/bin/env python

import numpy as np
import json
import psrchive
import os
import argparse


parser = argparse.ArgumentParser(description="Make a MTSP zap file from a cleaned archive")
parser.add_argument("ar",help="archive file")
parser.add_argument("--no-default", "-d", dest="defaults", action='store_false', help="Disable default zaps")
parser.add_argument("--no-auto", "-a", dest="auto_zap", action='store_false', help="Disable auto zapping")
parser.add_argument("--utc", "-u", type=str, help="Overwrite UTC (def=from filename)")

args=parser.parse_args()


infile = args.ar
if args.utc:
    utc=args.utc
else:
    utc=os.path.basename(infile).split(".")[0]

ar = psrchive.Archive_load(infile)

w = ar.get_weights()
w = np.product(w,axis=0)

nchan=len(w)
cx=np.arange(nchan)

zap = w==0
zap_info = {'use_defaults': args.defaults, 'auto_zap': args.auto_zap, 'chan_list': [int(x) for x in cx[zap]], 'nchan': nchan,
            'valid_bands': ['1284', '1124', '1444']}
print(zap_info)
with open('{}.zap'.format(utc),'w') as f:
    json.dump(zap_info, f)
