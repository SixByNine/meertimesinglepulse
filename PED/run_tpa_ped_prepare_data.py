#!/usr/bin/env python
import os

os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from ped_data import MTSP_dataset

parser = argparse.ArgumentParser("Digest TPA output data for use by TPA PED code")
parser.add_argument("--data", '-d', type=str, required=True, help="Path to data directory")
parser.add_argument("--rundir", '-o', type=str, default='.', help="Output preprocessed data here")
args = parser.parse_args()

data = MTSP_dataset()
data.load(args.data)
data.save(args.rundir)


