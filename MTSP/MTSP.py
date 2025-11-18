#!/usr/bin/env python
from __future__ import print_function, division

import numpy as np

import os, sys
import logging
import datetime
import json
import argparse

from MTSP_defaults import MTSP_settings
from MTSP_processing import MTSP


def run_MTSP():
    parser = argparse.ArgumentParser(description="Run Single pulse MeerPipe")
    parser.add_argument("-W", "--workdir", default=MTSP_settings['wrkdir'], help="Scratch directory for working")
    parser.add_argument("-O", "--outdir", default=MTSP_settings['outdir'], help="Output root directory")
    parser.add_argument("-p", "--psr", default="J", help="filter by pulsar name")
    parser.add_argument("-L", "--psrlist", default=None, help="filter by pulsar name using a list")
    parser.add_argument("-u", "--utc", default="2", help="filter by observation UTC")
    parser.add_argument("--filelist", default=None, help="File containing specific pulsar/UTC pairs")
    parser.add_argument("-T", "--stddir", default=MTSP_settings['stddir'], help="Template directory")
    parser.add_argument("-E", "--ephdir", default=MTSP_settings['ephdir'], help="Ephemeris directory")
    parser.add_argument("-J", "--jonesidx", default=MTSP_settings['jones_index'], help="Jones calibration files index")
    parser.add_argument("-i", "--psrinfo", default=MTSP_settings['psrinfo'], help="Pulsar info file")
    parser.add_argument("-z", "--zaplist", default=MTSP_settings['zaplist'], help="list of channels to always zap")
    parser.add_argument("-Z", "--zapdir", default=MTSP_settings['zapdir'], help="directory to look for obs-specific zap files")
    parser.add_argument("--dm-override", default=MTSP_settings['dm_override'], help="Pulsar DM override file")
    parser.add_argument("--rm-override", default=MTSP_settings['rm_override'], help="Pulsar RM override file")
    parser.add_argument("-I", "--input-root", default=MTSP_settings['inputroot'], help="Input data root file")
    parser.add_argument("-t", "--threads", type=int, default=MTSP_settings['threads'], help="Number of threads")
    parser.add_argument("-N", "--pulse-bundle-size", type=int, default=MTSP_settings['pulse_bundle_size'], help="Number of pulses per bundle")
    parser.add_argument("--batdir", default=MTSP_settings['batdir'], help="directory for batch file creation")
    parser.add_argument("--exec-all", action='store_true', help="execute the pipeline on all")
    parser.add_argument("--exec-id", help="execute only on specific observation ID")
    parser.add_argument("--skip-fold", action='store_true', help="Skip stage 1 of pipeline")
    parser.add_argument("--skip-single", action='store_true', help="Skip stage 2 of pipeline")
    parser.add_argument("--skip-plot", action='store_true', help="Skip stage 3 of pipeline")
    parser.add_argument("--min-sf", type=int,default=MTSP_settings['min_sf'], help="Min .sf files to be a valid obs")
    parser.add_argument("--no-calibrate", action='store_true', help="Process even if no calibration can be done")
    parser.add_argument("--cal-valid-after", type=float, default=MTSP_settings['cal_valid_after'], help="Hours a calibrator remains valid after the epoch")
    parser.add_argument("-w", "--wait", action='store_true', help="Add some time delays if launching many jobs")
    parser.add_argument("--wait-num", default=100, type=int, help="number of jobs to run initially when waiting")
    parser.add_argument("-v", "--verbose", action='store_true', help="Verbose mode")
    parser.add_argument("--done-since", type=float, help="Don't reprocess files processed with this version or later")
    parser.add_argument("--only-reproc", action='store_true', help="Only reprocess files, don't do any new ones")
    parser.add_argument("--walltime-factor", type=float, default=1.0, help="scale walltime by a factor")
    parser.add_argument("--bad-versions", type=float, nargs='*', default=[], help="List of bad versions to reprocess even if newer done")
    parser.add_argument("inputfile", nargs='?', help='observations json file to load')

    args = parser.parse_args()
    mtsp_script = os.path.abspath(sys.argv[0])

    logging.basicConfig(format='%(asctime)s %(levelname)s:%(message)s', level=logging.INFO, datefmt='%Y%m%d-%H:%M:%S')
    logger = logging.getLogger()
    if args.verbose:
        logger.setLevel(logging.DEBUG)
        logger.debug("Debug level logging enabled")

    proc = MTSP(workdir=args.workdir, \
                outdir=args.outdir, \
                logger=logger, \
                threads=args.threads,\
                pulse_bundle_size=args.pulse_bundle_size,\
                dspsr_extra_options=MTSP_settings['dspsr_options'])

    logger.info("MTSP version {} date {}".format(proc.version, proc.updated))

    if args.inputfile is None:
        psrinfo = read_psr_info(args.psrinfo)
        read_psr_override(args.dm_override, psrinfo, key='dm')
        read_psr_override(args.rm_override, psrinfo, key='rm')
        dat = MTSP_settings['datasetclass'](logger)

        if args.filelist:
            logger.info("Using list of specific files {}".format(args.filelist))
            with open(args.filelist) as f:
                for line in f:
                    e=line.split()
                    psr=e[0]
                    utc=e[1]
                    dat.scan_directory(args.input_root, psrmask=psr, utcmask=utc, min_n_sf=args.min_sf)
        else:
            if args.psrlist is None:
                dat.scan_directory(args.input_root, psrmask=args.psr, utcmask=args.utc, min_n_sf=args.min_sf)
            else:
                logger.info("Scanning for list of pulsars {}".format(args.psrlist))
                psrlist=[]
                with open(args.psrlist) as f:
                    for line in f:
                        e=line.split()
                        psrlist.append(e[0])
                logger.info("Found {} pulsars in list".format(len(psrlist)))
                for psr in psrlist:
                    dat.scan_directory(args.input_root, psrmask=psr, utcmask=args.utc, min_n_sf=args.min_sf)
        dat.fill_psr_dict(template_dir=args.stddir, \
                          psrinfo=psrinfo, \
                          ephemeris_dir=args.ephdir)

        dat.check_already_done(args.done_since,args.outdir,only_reproc=args.only_reproc,bad_versions=args.bad_versions)

        dat.fill_cal_info(args.jonesidx, args.no_calibrate,args.cal_valid_after)

        dat.fill_zap_info(args.zaplist, args.zapdir)

        logger.info("Found {} observations to process".format(len(dat.observations)))
        obslist = dat.observations
    else:
        with open(args.inputfile) as f:
            obslist = json.load(f)

    if len(obslist) < 1:
        logger.error("No files to process!")
        sys.exit(1)

    exe = False
    if args.exec_all or not (args.exec_id is None):
        exe = True
    if exe:
        do_fold = True
        do_single = True
        do_plot = True
        if args.skip_fold:
            do_fold = False
        if args.skip_single:
            do_single = False
        if args.skip_plot:
            do_plot = False

        obsn = obslist
        if not args.exec_id is None:
            obsn = []
            for obs in obslist:
                if obs['uid'] == args.exec_id:
                    obsn = [obs]

        if do_fold:
            nfos = proc.process_fold(obsn)
        else:
            nfos = proc.get_nfos(obsn, stage='fold')

        if do_single:
            nfos = proc.process_single(nfos)
        else:
            nfos = proc.get_nfos(obsn,stage='single')

        if do_plot:
            proc.process_plots(nfos)

    else:
        # WE will create batch scripts
        opts = []
        opts.extend(["--outdir", args.outdir])
        opts.extend(["-N", "{}".format(args.pulse_bundle_size)])
        opts.extend(["--workdir", "${JOBFS}"])
        if (args.skip_fold):
            opts.extend(["--skip-fold"])
        if (args.skip_single):
            opts.extend(["--skip-single"])

        batdir = os.path.join(args.batdir, datetime.datetime.utcnow().strftime("%Y%m%d-%H%M%S"))
        os.makedirs(batdir)
        jsonfile = os.path.join(batdir, "obslist.json")
        with open(jsonfile, "w") as f:
            json.dump(obslist, f)

        launchfile = os.path.join(batdir, "launch.sh")
        with open(launchfile, "w") as launch:
            ijob=0
            wait_cmd = ""
            for obs in obslist:
                if args.wait and ijob > args.wait_num:
                    wait_cmd="--begin=now+{}".format(int(1800*(ijob/args.wait_num)))
                our_opts=list(opts)
                jobid = "mtsp_{}".format(obs['uid'])
                n_sf = len(obs['bands'][0]['sf_files'])
                job_file_name = os.path.join(batdir, "{}.bash".format(jobid))

                sf_file_length = obs['sf_file_len']

                pulses_per_sf_file = sf_file_length / obs['psr']['info']['period']

                #for nthread in [1, 2, 4, 6, 8, 12, 16]:


                for nthread in [1, 2, 4]:
                    thread_factor = np.power(nthread, -0.9)
                    walltime = args.walltime_factor * max(2 * n_sf * pulses_per_sf_file * thread_factor + 1800.0 + 3600 * n_sf * sf_file_length / 400.0, 2000.0)
                    hours_walltime = int(walltime / 3600.0)
                    mins_walltime = int((walltime - hours_walltime * 3600.0) / 60.0)
                    if nthread >= args.threads and hours_walltime < 12:
                        break
                if args.skip_fold and args.skip_single:
                    # we are just remaking plots...
                    nthread = 1
                    walltime *= 0.3 ## hope this is reasonable!
                    hours_walltime = int(walltime / 3600.0)
                    mins_walltime = int((walltime - hours_walltime * 3600.0) / 60.0)
                logger.debug("n_sf = {}, sf_length = {}, pulses_per_sf = {:.3f}, Total pulses = {:.0f}".format(n_sf, sf_file_length, pulses_per_sf_file, n_sf * pulses_per_sf_file))
                # approx 10 MB per pulse
                disk_size = np.ceil(
                    10e-3 * max(min(n_sf * pulses_per_sf_file, proc.pulses_per_block), 2 * pulses_per_sf_file))

                our_opts = " ".join(our_opts)
                logger.info(
                        "Creating Job {} ({} sf files, walltime={:02d}:{:02d}, disk={:.0f} GB, threads={})".format(jobid, n_sf, hours_walltime, mins_walltime,disk_size,nthread))
                launch.write("sbatch {} {} # walltime={}:{}\n".format(wait_cmd,job_file_name, hours_walltime, mins_walltime))

                with open(job_file_name, "w") as job_file:
                    job_file.write("#!/bin/bash \n")
                    job_file.write("#SBATCH --job-name={} \n".format(jobid))
                    job_file.write("#SBATCH --output={} \n".format(os.path.join(batdir, jobid + ".out")))
                    job_file.write("#SBATCH --ntasks=1 \n")
                    job_file.write("#SBATCH --mem=4g \n")  # I think this is not a big deal.
                    job_file.write("#SBATCH --tmp={:.0f}GB \n".format(np.ceil(disk_size)))
                    job_file.write("#SBATCH --time={:d}:{:d}:00 \n".format(hours_walltime, mins_walltime))
                    job_file.write("#SBATCH --account=oz005 \n")
                    job_file.write("#SBATCH --cpus-per-task={} \n".format(nthread))
                    job_file.write("echo {}\n".format(os.path.join(batdir, jobid + ".out")))
                    job_file.write("source ~/mtsp_pyextra/bin/activate # Activate the python environment\n")
                    job_file.write("srun python {} {} --exec-id {} {} -t {}\n".format(mtsp_script, our_opts, obs['uid'], jsonfile, nthread))
                ijob+=1


        logger.info("Created jobs.")
        logger.info("{}".format(launchfile))

        print(". {}".format(launchfile))

    # nfos=proc.process_fold(dat.observations)

    # proc.pulses_per_block=256

    # proc.process_single(nfos)


def read_psr_info(file):
    psrinfo = {}
    with open(file) as f:
        for line in f:
            e = line.split()
            psrinfo[e[0]] = {'period': float(e[2]), 'dm': float(e[3]), 'rm': float(e[4]), 'dm_override': 'No', 'rm_override': 'No'}
    return psrinfo

def read_psr_override(file, psrinfo, key='dm'):
    if os.path.exists(file):
        with open(file) as f:
            for line in f:
                e = line.split()
                if e[0] in psrinfo:
                    psrinfo[e[0]][key]=float(e[1])
                    psrinfo[e[0]]['{}_override'.format(key)] = 'Yes'
    return psrinfo


if __name__ == "__main__":
    run_MTSP()
