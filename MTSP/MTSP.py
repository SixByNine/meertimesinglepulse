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
    parser.add_argument("-v", "--verbose", action='store_true', help="Verbose mode")
    parser.add_argument("--done-since", type=float, help="Don't reprocess files processed with this version or later")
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
                pulse_bundle_size=args.pulse_bundle_size)

    logger.info("MTSP version {} date {}".format(proc.version, proc.updated))

    if args.inputfile is None:
        psrinfo = read_psr_info(args.psrinfo)
        read_psr_override(args.dm_override, psrinfo, key='dm')
        read_psr_override(args.rm_override, psrinfo, key='rm')
        dat = in_data(logger)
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

        dat.check_already_done(args.done_since,args.outdir)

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
                if args.wait and ijob > 50:
                    wait_cmd="--begin=now+{}".format(1800*int(ijob/50))
                our_opts=list(opts)
                jobid = "mtsp_{}".format(obs['uid'])
                n_sf = len(obs['bands'][0]['sf_files'])
                job_file_name = os.path.join(batdir, "{}.bash".format(jobid))

                pulses_per_sf_file = 10.0 / obs['psr']['info']['period']

                #for nthread in [1, 2, 4, 6, 8, 12, 16]:
                for nthread in [1, 2, 4, 6]:
                    thread_factor = np.power(nthread, -0.9)
                    walltime = max(2 * n_sf * pulses_per_sf_file * thread_factor + 1800.0 + 3600 * n_sf / 50.0, 3600.0)
                    hours_walltime = int(walltime / 3600.0)
                    mins_walltime = int((walltime - hours_walltime * 3600.0) / 60.0)
                    if nthread >= args.threads and hours_walltime < 12:
                        break

                # approx 10 MB per pulse
                disk_size = np.ceil(
                    10e-3 * max(min(n_sf * pulses_per_sf_file, proc.pulses_per_block), 2 * pulses_per_sf_file))

                our_opts = " ".join(our_opts)
                logger.info(
                        "Creating Job {} ({} sf files, walltime={:02d}:{:02d}, disk={:.0f} GB, threads={})".format(jobid, n_sf, hours_walltime, mins_walltime,disk_size,nthread))
                launch.write("sbatch {} {}# walltime={}:{}\n".format(job_file_name,wait_cmd, hours_walltime, mins_walltime))

                with open(job_file_name, "w") as job_file:
                    job_file.write("#!/bin/bash \n")
                    job_file.write("#SBATCH --job-name={} \n".format(jobid))
                    job_file.write("#SBATCH --output={} \n".format(os.path.join(batdir, jobid + ".out")))
                    job_file.write("#SBATCH --ntasks=1 \n")
                    job_file.write("#SBATCH --mem=16g \n")  # I think this is not a big deal.
                    job_file.write("#SBATCH --tmp={:.0f}GB \n".format(np.ceil(disk_size)))
                    job_file.write("#SBATCH --time={:d}:{:d}:00 \n".format(hours_walltime, mins_walltime))
                    job_file.write("#SBATCH --account=oz005 \n")
                    job_file.write("#SBATCH --cpus-per-task={} \n".format(nthread))
                    job_file.write("echo {}\n".format(os.path.join(batdir, jobid + ".out")))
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


def parse_obsheader(hdrfile):
    hdr={}
    with open(hdrfile) as h:
        for line in h:
            e=line.split(maxsplit=2)
            if len(e) > 1:
                hdr[e[0]]=e[1]
    return hdr


class in_data:
    def __init__(self, logger):
        self.observations = []
        self.logger = logger

    def isfloat(self, value):
        try:
            float(value)
            return True
        except ValueError:
            return False

    def fill_cal_info(self, jones_index, no_cal, cal_valid_after, precal_after="2020-04-11-00:00:00"):
        precal_after = datetime.datetime.strptime(precal_after+"+0000", "%Y-%m-%d-%H:%M:%S%z").timestamp()
        t, mjd, f_lo, f_hi = np.loadtxt(jones_index,usecols=(1,2,3,4),unpack=True)
        fn,refants = np.loadtxt(jones_index,usecols=(0,5),dtype='str',unpack=True)
        jonesfiles = []
        for i in range(len(fn)):
            jonesfiles.append(jonesfile(fn[i],t[i],mjd[i],f_lo[i],f_hi[i], time_post = cal_valid_after,refant=refants[i]))

        good=[]
        for o in self.observations:
            if 'header' not in o:
                self.logger.warn("Warning {} - no header - ignorning".format(o['uid']))
                continue
            cfreq = np.mean(np.array(o['header']['FREQ']).astype(float))
            if 'SEARCH_OUTNCHAN' not in o['header']:
                self.logger.warn("Warning {} - no SEARCH_OUTNCHAN - ignorning".format(o['uid']))
                continue
            if 'ANTENNAE' in o['header']:
                array = o['header']['ANTENNAE'].split(",")
            else:
                self.logger.warn("Warning {} - no array information".format(o['uid']))
                array=[]
                for i in range(64):
                    array.append("m{:03d}".format(i))
            o['jones'] = 'None'
            time = datetime.datetime.strptime(o['utc']+"+0000", "%Y-%m-%d-%H:%M:%S%z").timestamp()
            if time > precal_after:
                o['jones'] = 'PreCal'
                good.append(o)
            else:
                for jf in sorted(jonesfiles, key=lambda x: x.time, reverse=True):
                    if jf.matches(time, cfreq, array):
                        o['jones'] = jf.filename
                        break
                if not no_cal and o['jones'] == 'None':
                    self.logger.warn("Discard {} - No calibration file".format(o['uid']))
                else:
                    good.append(o)
        self.observations = good


    def fill_zap_info(self, zaplist, zapdir):
        if zaplist is None:
            default_zap_info = {'use_defaults': True, 'auto_zap':True, 'chan_list':[], 'nchan': 1024, 'valid_bands':['1284','1124','1444']}
        else:
            with open(zaplist) as f:
                default_zap_info = json.load(f)

        def get_adjusted_chans(zi, nchan):
            znchan = zi['nchan']
            shift = int((znchan - nchan) // 2)
            ret = np.array(zi['chan_list']) - shift
            mask = np.logical_and(ret >= 0, ret < nchan)
            return [int(c) for c in ret[mask]]

        for o in self.observations:
            if 'SEARCH_OUTNCHAN' not in o['header']:
                print("Missing SEARCH_OUTNCHAN for {}".format(o['uid']))
            nchan = int(o['header']['SEARCH_OUTNCHAN'])


            zapfile = os.path.join(zapdir, o['utc']+".zap")
            if os.path.exists(zapfile):
                with open(zapfile) as f:
                    zap_info = json.load(f)
                    zap_info['chan_list'] = get_adjusted_chans(zap_info, nchan)
                    zap_info['nchans'] = nchan
                    if zap_info['use_defaults']:
                        zap_info['chan_list'] = [int(c) for c in np.unique(np.concatenate((zap_info['chan_list'], get_adjusted_chans(default_zap_info, nchan))))]
                    self.logger.info("Use custom zaplist for {}".format(o['uid']))
            else:
                zap_info = default_zap_info.copy()
                zap_info['chan_list'] = get_adjusted_chans(default_zap_info, nchan)
                zap_info['nchan'] = nchan
            o['zap_info'] = zap_info





    def fill_psr_dict(self, template_dir, ephemeris_dir, psrinfo):
        def fpd(psrname):
            template = None
            ephemeris = None
            info = None
            if not template_dir is None:
                tpath = os.path.join(template_dir, "{}.std".format(psrname))
                if os.path.exists(tpath):
                    template = tpath
            if not ephemeris_dir is None:
                epath = os.path.join(ephemeris_dir, "{}.par".format(psrname))
                if os.path.exists(epath):
                    ephemeris = epath
            if psrname in psrinfo:
                info = psrinfo[psrname]
            return {'name': psrname, 'template': template, 'ephemeris': ephemeris, 'info': info}

        good = []
        for o in self.observations:
            o['psr'] = fpd(o['psr'])
            if o['psr']['info'] is None:
                self.logger.warn("Discard {} - unknown pulsar".format(o['uid']))
                continue
            if o['psr']['template'] is None:
                self.logger.warn("Discard {} - no template".format(o['uid']))
                continue
            if o['psr']['ephemeris'] is None:
                self.logger.warn("Discard {} - no ephemeris".format(o['uid']))
                continue
            good.append(o)

        self.observations = good

    def check_already_done(self, good_since,outdir):
        if good_since==None:
            return # We re-process all!
        self.logger.info("Checking processed status of {} observations".format(len(self.observations)))
        # look for existing output
        good=[]
        for input_data in self.observations:
            skip=False
            utc = input_data['utc']
            psr = input_data['psr']
            output_root = os.path.join(outdir, psr['name'], utc)
            self.logger.debug("Looking for pipeline_info.json in {}".format(output_root))
            if os.path.exists(output_root):
                for bd in os.scandir(output_root):
                    if bd.is_dir():
                        fn = os.path.join(bd.path, "plots", "pipeline_info.json")
                        if os.path.isfile(fn):
                            with open(fn) as f:
                                pl_nfo = json.load(f)
                                ver = float(pl_nfo['version']['stage3'])
                                if ver >= good_since:
                                    skip=True
                                    self.logger.debug("{} {} already processed with version {}".format(psr,utc,ver))
            if not skip:
                good.append(input_data)
        self.observations=good
        self.logger.info("{} observations still to process".format(len(self.observations)))


    def scan_directory(self, directory, psrmask="J", utcmask="2", min_n_sf=1):
        # scan pulsar directores
        for pd in os.scandir(directory):
            if pd.is_dir() and pd.name.startswith(psrmask):
                psrname = pd.name
                self.logger.debug("Looking for data with psr={}".format(psrname))
                # scan for UTC directories
                for ud in os.scandir(pd.path):
                    if ud.is_dir() and ud.name.startswith(utcmask):
                        utc = ud.name
                        self.logger.debug("Looking for data at UTC ={}".format(utc))
                        observation = {'psr': psrname, 'utc': utc, 'bands': [], 'uid': "{}_{}".format(psrname, utc)}
                        # scan for band data
                        for bd in os.scandir(ud.path):
                            if bd.is_dir() and self.isfloat(bd.name):
                                self.logger.debug("Looking for data in band ={}".format(bd.name))
                                sf_files = []
                                for sf in os.scandir(bd.path):
                                    if sf.name.endswith(".sf"):
                                        sf_files.append(sf.path)
                                    if sf.name == "obs.header":
                                        observation['header'] = parse_obsheader(sf.path)
                                if len(sf_files) >= min_n_sf:
                                    observation['bands'].append({'name': "{:.0f}".format(float(bd.name)), \
                                                                 'sf_files': sorted(sf_files)})
                        if len(observation['bands']) > 0:
                            self.observations.append(observation)



class jonesfile:
    def __init__(self,filename, time, mjd, f_lo,f_hi, time_pre=0, time_post=4.5,refant="*"):
        self.filename=filename
        self.time=time
        self.mjd=mjd
        self.f_lo = f_lo*1e-6
        self.f_hi = f_hi*1e-6
        self.time_post = 3600.0 * time_post
        self.time_pre = 3600.0 * time_pre
        self.refant = refant

    def matches(self, time, cfreq, array):
        delta_t = time - self.time
        return -self.time_pre < delta_t < self.time_post and self.f_hi > cfreq > self.f_lo and (self.refant in array)

if __name__ == "__main__":
    run_MTSP()
