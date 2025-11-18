import datetime
import json
import os

import numpy as np


class MTSP_dataset:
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
                    if 'chan_list' in zap_info:
                        zap_info['chan_list'] = get_adjusted_chans(zap_info, nchan)
                    else:
                        zap_info['chan_list'] = []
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

    def check_already_done(self, good_since,outdir,only_reproc=False,bad_versions=[]):
        process_all_new_data = not only_reproc
        if good_since==None:
            if only_reproc:
                good_since=-1
            else:
                return # We re-process all!
        self.logger.info("Checking processed status of {} observations".format(len(self.observations)))
        # look for existing output
        good=[]
        for input_data in self.observations:
            skip=False
            done=False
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
                                ver = float(pl_nfo['version']['stage1'])
                                done=True
                                if ver >= good_since:
                                    if ver in bad_versions:
                                        self.logger.debug("{} {} processed with bad version {}".format(psr,utc,ver))
                                    else:       
                                        skip=True 
                                        self.logger.debug("{} {} already processed with version {}".format(psr,utc,ver))
            if not skip:
                if done or process_all_new_data:
                    good.append(input_data)
                else:
                    self.logger.debug("{} {} not already processed".format(psr,utc))
        self.observations=good
        self.logger.info("{} observations still to process".format(len(self.observations)))



    def create_observation(self, psrname, utc):
        observation = {'psr': psrname, 'utc': utc, 'bands': [], 'uid': "{}_{}".format(psrname, utc)}
        return observation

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
                        observation = self.create_observation(psrname, utc)
                        # there is a per node directory.
                        for noded in os.scandir(ud.path):
                            # scan for band data
                            if not noded.is_dir():
                                continue
                            for bd in os.scandir(noded.path):
                                if bd.is_dir() and self.isfloat(bd.name):
                                    self.logger.debug("Looking for data in band ={}".format(bd.name))
                                    sf_files = []
                                    for sf in os.scandir(bd.path):
                                        if sf.name.endswith(".sf"):
                                            sf_files.append(sf.path)
                                        if sf.name == "obs.header":
                                            observation['header'] = self.parse_obsheader(sf.path)
                                    if len(sf_files) >= min_n_sf:
                                        observation['bands'].append({'name': "{:.0f}".format(float(bd.name)), \
                                                                     'sf_files': sorted(sf_files)})
                            if len(observation['bands']) > 0:
                                observation['sf_file_len'] = 10.0
                                if len(observation['bands'][0]['sf_files']) > 1:
                                    try:
                                        t0=datetime.datetime.strptime(os.path.basename(observation['bands'][0]['sf_files'][0]), "%Y-%m-%d-%H:%M:%S.sf")
                                        t1=datetime.datetime.strptime(os.path.basename(observation['bands'][0]['sf_files'][1]), "%Y-%m-%d-%H:%M:%S.sf")
                                        observation['sf_file_len'] = (t1-t0).seconds
                                    except ValueError as err:
                                        self.logger.warn("Incorrect filename {} or {}".format(observation['bands'][0]['sf_files'][0],observation['bands'][0]['sf_files'][1]))
                                        observation['sf_file_len'] = 10.0


                                self.observations.append(observation)


    def parse_obsheader(self, hdrfile):
        hdr={}
        with open(hdrfile) as h:
            for line in h:
                e=line.split(maxsplit=2)
                if len(e) > 1:
                    hdr[e[0]]=e[1]
        return hdr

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


