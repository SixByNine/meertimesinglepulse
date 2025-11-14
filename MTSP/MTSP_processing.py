#!/usr/bin/env python
from __future__ import print_function, division

import numpy as np

import datetime
import psrchive
import os
import shutil
import subprocess
import json
import multiprocessing
import time

from MTSP_functions import apply_pol_cal, clean_firststage, mask_to_windows, windows_to_mask, get_onoff, \
    apply_channel_mask, clean_secondstage, combine_freq, combine_time, get_wrap_phase, make_new_predictor, \
    install_ephemeris, print_args, debaseline, get_snr, override_dm, align_template, offset_ephemeris_phase,\
    get_total_length, demean

from MTSP_plotting import make_plot_windows, plot_single_pol, plot_position_angle, plot_lin_frac, plot_cir_frac, \
    plot_pulse_intensity_hist, plot_pulse_pa_hist, plot_autocorr, plot_folded_archive, squash_images,plot_lrf_spec, plot_2dfs, plot_ped, plot_lrfs2, plot_p3evolution

from MTSP_multiprocess import process_one_pulse, initialise_process_one_pulse, process_bundle


class MTSP:
    def __init__(self, workdir, outdir, logger, threads=1, pulse_bundle_size=100, pulses_per_block=10000, nchan_scrunch=16, dspsr_extra_options=[]):
        self.dspsr = 'dspsr'
        self.dspsr_options = ['-a', 'psrfits', '-scloffs', '-t',"{}".format(threads)]
        self.dspsr_options.extend(dspsr_extra_options)
        self.workdir = workdir
        self.outdir = outdir
        self.logger = logger
        self.version = "1.50"
        self.updated = "2025-11-14"
        self.pulses_per_block = pulses_per_block
        self.pulse_bundle_size = pulse_bundle_size
        self.nchan_scrunch = nchan_scrunch
        self.nthread = threads
        self.logger.info("MTSP version {} updated {}".format(self.version, self.updated))
        self.logger.info("psrchive from {}".format(psrchive.__file__))

    def get_nfos(self, observations, stage='fold'):
        self.logger.info("Find fold nfo on {} observations".format(len(observations)))
        nfo_list = []
        for input_data in observations:
            utc = input_data['utc']
            psr = input_data['psr']
            output_root = os.path.join(self.outdir, psr['name'], utc)
            for bd in os.scandir(output_root):
                self.logger.debug("Looking for pipeline_info.json in {}".format(bd.path))
                if bd.is_dir():
                    fn = os.path.join(bd.path, stage, "pipeline_info.json")
                    if os.path.isfile(fn):
                        with open(fn) as f:
                            nfo_list.append(json.load(f))
                        break
        return nfo_list

    def process_fold(self, observations):
        """
        Executes the 'clean and pulse find' section of the MTSP pipeline

        0. Create working directories
        1. Fold average pulse
           1.1 join sub-bands
           1.2 Apply basis correction
        2. Initial clean
        3. Find the on/off regions
        4. Second stage clean
        4. Output Channel mask
        5. Re-find on/off regions
        6. Export results and clean up.
        """
        self.logger.info("Process Fold on {} observations".format(len(observations)))
        nfo_list = []
        
        for input_data in observations:
            # 0. Create working directories

            work_dir = os.path.join(self.workdir, input_data['uid'], "fold")
            self.logger.info("work_dir: '{}'".format(work_dir))
            if os.path.isdir(work_dir):
                shutil.rmtree(work_dir)
            os.makedirs(work_dir)

            utc = input_data['utc']
            psr = input_data['psr']
            if 'jones' in input_data:
                jones = input_data['jones']
            else:
                jones="None"


            zap_info = input_data['zap_info']

            ephemeris = os.path.join(work_dir, "{}.par".format(psr['name']))
            template = os.path.join(work_dir, "{}.std".format(psr['name']))

            shutil.copy(psr['ephemeris'], ephemeris)
            shutil.copy(psr['template'], template)

            if psr['info']['dm_override'] == "Yes":
                self.logger.info("Override DM to {}".format(psr['info']['dm']))
                override_dm(ephemeris,psr['info']['dm'])

            offset_ephemeris_phase(ephemeris)


            std = psrchive.Archive_load(template)
            std.pscrunch()
            std.fscrunch()

            now = datetime.datetime.utcnow()

            pl_nfo = {}
            pl_nfo['version'] = {'stage1': self.version}
            pl_nfo['updated'] = {'stage1': self.updated}
            pl_nfo['executed'] = {'stage1': now.isoformat()}
            pl_nfo['input_data'] = input_data
            pl_nfo['jones'] = jones

            pl_nfo['output_data'] = {}
            pl_nfo['processing_log'] = {'fold': []}

            install_ephemeris(ephemeris, psr)

            pl_nfo['psr'] = psr
            self.logger.info("{}".format(psr))

            # Use dspsr to fold first profiles
            avT_data = []
            band_names = []
            for band in input_data['bands']:
                self.logger.info("Process band {}".format(band['name']))
                

                avT_filename = self.fold_one_band(work_dir, utc, psr, zap_info, ephemeris, pl_nfo, avT_data, band_names, band)
                error_count=0
                while not os.path.isfile(avT_filename):
                    if error_count > 30:
                        raise RuntimeError("Failed to create {} after 30 tries".format(avT_filename))
                    self.logger.error("Failed to create {}".format(avT_filename))
                    error_count+=1
                    time.sleep(error_count)
                    self.logger.error("Retry")
                    avT_filename = self.fold_one_band(work_dir, utc, psr, zap_info, ephemeris, pl_nfo, avT_data, band_names, band)
                    
                avT_data.append(avT_filename)
                band_names.append(band['name'])
            # 1.1 join sub-bands
            pl_nfo['orig_subbands'] = len(input_data['bands'])
            if len(input_data['bands']) > 1:
                self.logger.info("Combine sub-bands...")
                avT_name = os.path.join(work_dir, "{}.avT".format(utc))
                ars = []
                for f in avT_data:
                    ars.append(psrchive.Archive_load(f))

                avT = combine_freq(ars)
                avT.update_model()
                avT.unload(avT_name)

                for f in avT_data:
                    os.unlink(f)

            else:
                self.logger.info("Single-band data")
                avT_name = os.path.join(work_dir, "{}.avT".format(utc))
                os.rename(avT_data[0], avT_name)
                avT = psrchive.Archive_load(avT_name)

            outband = "+".join(band_names)
            pl_nfo['bandname']=outband

            # 1.2 Calibrate (currently only pac -XP basis corrections)
            self.logger.info("Apply Basis Correction")
            if jones == "None":
                self.logger.info("No Calibration performed")
                apply_pol_cal(avT,cal=None)
                pl_nfo['calibration'] = "BasisCorrection"
            elif jones == "PreCal":
                self.logger.info("Pre Calibration applied for this data")
                apply_pol_cal(avT,cal=None)
                pl_nfo['calibration'] = "BasisCorrection"
            else:
                self.logger.info("Apply Calibration from {}".format(jones))
                cal = psrchive.ManualPolnCalibrator(jones)
                apply_pol_cal(avT, cal=cal)
                pl_nfo['calibration'] = "V/H Correction Applied"


            avT.convert_state("Stokes")

            self.logger.info("RFI Clean (remove pre-determined channels)")
            # 2. Initial cleaning
            clean_input = avT.clone()
            clean_input.remove_baseline()
            clean_input.dedisperse()
            clean_input.pscrunch()

            # We might have specified channels to remove ahead of time.
            channel_mask = zap_info['chan_list']
            apply_channel_mask(clean_input, channel_mask)

            if zap_info['auto_zap']:
                self.logger.info("RFI Clean (stage 1)")
                self.logger.info("Prepare Channel Mask")
                zapmask = clean_firststage(clean_input, std,self.logger)
                channel_mask = np.arange(len(zapmask))[zapmask]

                clean = clean_input.clone()
                self.logger.info("Apply Channel Mask")
                apply_channel_mask(clean, channel_mask)

                # 3. Find on/off regions
                on, off = get_onoff(clean, std)
                # Convert to window and back to mask to deal with differnt numbers of bins
                on_regions, off_regions = mask_to_windows(on, off)

                off = windows_to_mask(off_regions[0], np.linspace(0.0, 1.0, avT.get_nbin(), endpoint=False))
                for off_region in off_regions:
                    off = np.logical_or(off,
                                        windows_to_mask(off_region,
                                                        np.linspace(0.0, 1.0, avT.get_nbin(), endpoint=False)))

                # 4. Second stage cleaning
                self.logger.info("RFI Clean (stage 2)")
                zapmask = clean_secondstage(clean_input, off)

                channel_mask = np.arange(len(zapmask))[zapmask]

            # 4.1 Output calibrated and cleaned file
            self.logger.info("Output calibrated and cleaned file {}.avTCz".format(utc))
            avTCz = avT.clone()
            apply_channel_mask(avTCz, channel_mask)
            avTCz_name = os.path.join(work_dir, "{}.avTCz".format(utc))

            # 5. re-find on-off regions
            on, off = get_onoff(avTCz, std)
            on_regions, off_regions = mask_to_windows(on, off)
            pl_nfo['zap_chans'] = channel_mask.tolist()


            # 5.1 Rotate profile to centre profile

            wrap_phase = get_wrap_phase(off_regions)
            pl_nfo['wrap_phase'] = "{:.2f}".format(wrap_phase)


            fold_period = avTCz.get_Integration(0).get_folding_period()
            delay_seconds = fold_period*wrap_phase

            self.logger.info("Wrap phase is {:.2f}, fold_period is {}, delay is {}".format(wrap_phase, fold_period, delay_seconds))

            offset_ephemeris_phase(ephemeris, delay_seconds)
            avT.set_ephemeris(ephemeris)
            avTCz.set_ephemeris(ephemeris)

            # Output cleaned file
            avTCz.unload(avTCz_name)
            # Output orig file
            avT.unload(avT_name)


            # We could just offset, but this works too.

            on, off = get_onoff(avTCz, std)
            on_regions, off_regions = mask_to_windows(on, off)
            pl_nfo['windows'] = {'on': on_regions.tolist(), 'off': off_regions.tolist()}




            snr = get_snr(avTCz, std)
            tobs = avTCz.integration_length()
            npulse = tobs / psr['info']['period']
            pl_nfo['snr'] = snr
            pl_nfo['snr_per_pulse'] = snr/np.sqrt(npulse)





            # 6. Export results

            pl_nfo['output_root'] = os.path.join(self.outdir, psr['name'], utc, outband)

            # TODO: add output files to pl_nfo

            output_dir = os.path.join(pl_nfo['output_root'], 'fold')

            pl_nfo['output_data']['fold'] = {}
            pl_nfo['output_data']['fold']['avT'] = os.path.relpath(avT_name, work_dir)
            pl_nfo['output_data']['fold']['avTCz'] = os.path.relpath(avTCz_name, work_dir)

            pl_nfo['output_data']['fold']['template'] = os.path.relpath(template, work_dir)
            pl_nfo['output_data']['fold']['ephemeris'] = os.path.relpath(ephemeris, work_dir)

            if os.path.isdir(output_dir):
                self.logger.info("Removing old output directory")
                shutil.rmtree(output_dir)

            self.logger.info("Copy out {} => {}".format(work_dir,output_dir))
            shutil.copytree(work_dir, output_dir, symlinks=True)

            self.logger.info("Removing work directories")
            shutil.rmtree(work_dir)

            pl_nfo_file = os.path.join(output_dir, "pipeline_info.json")
            with open(pl_nfo_file, 'w') as fp:
                json.dump(pl_nfo, fp)
            nfo_list.append(pl_nfo)

            self.logger.info("Done")
        return nfo_list

    def fold_one_band(self, work_dir, utc, psr, zap_info, ephemeris, pl_nfo, avT_data, band_names, band):
        ompenv = os.environ.copy()
        ompenv['OMP_NUM_THREADS'] = "{}".format(self.nthread)
        total_length = get_total_length(band['sf_files'])
        self.logger.info("Total observing length {:.2f}s".format(total_length))
        for f in band['sf_files']:
            if not os.path.isfile(f):
                self.logger.error("Missing file {}".format(f))
                raise FileNotFoundError("Missing file {}".format(f))
            with open(f,"rb") as fp:
                dat = fp.read(1024) # Try reading 1kb from file
                self.logger.info("Can open {} read {} bytes".format(f,len(dat)))
                pass
        cmd = [self.dspsr]
        cmd.extend(self.dspsr_options)
        cmd.extend(['-j', 'edit rm={}'.format(psr['info']['rm'])])
        cmd.extend(["-E", ephemeris])
        cmd.extend(['-O', utc])
        cmd.extend(['-e', "avT_{}".format(band['name'])])

        if 'trim_start' in zap_info:
            cmd.extend(['-S',"{:.2f}".format(float(zap_info['trim_start']))])
            total_length -= float(zap_info['trim_start'])

        if 'trim_end' in zap_info:
            cmd.extend(['-T',"{:.2f}".format(total_length - float(zap_info['trim_end']))])
            total_length -= float(zap_info['trim_end'])

        if 'extra_fold_dspsr_options' in zap_info:
            cmd.extend(zap_info['extra_fold_dspsr_options'])

        cmd.extend(band['sf_files'])
        #self.logger.info("Execute dspsr with run(): '{}'".format(print_args(cmd)))
        pl_nfo['processing_log']['fold'].append(print_args(cmd))
        #proc = subprocess.Popen(cmd, cwd=work_dir, stderr=subprocess.PIPE, stdout=subprocess.PIPE, env=ompenv)
        #stdout, stderr = proc.communicate()
        # proc = subprocess.run(cmd, cwd=work_dir, env=ompenv, capture_output=True)

        # stdout,stderr = proc.stdout,proc.stderr
        # self.logger.info(stdout.decode("UTF-8"))
        # self.logger.info(stderr.decode("UTF-8"))
        shellcmd=print_args(cmd)+f" > {work_dir}/dspsr.log 2>&1"
        with open(f"{work_dir}/dspsr.sh","w") as fp:
            fp.write("#!/bin/bash\n")
            fp.write("export OMP_NUM_THREADS={}\n".format(self.nthread))
            fp.write("echo 'Source working dspsr env'\n")
            fp.write("source /home/mkeith/dspsr_works_env\n")
            fp.write("echo 'Running dspsr with command:'\n")
            fp.write(f"echo \"{shellcmd}\"\n")
            fp.write("which dspsr\n")
            fp.write(f"cd {work_dir}\n")
            fp.write(f"{shellcmd}\n\n")
        self.logger.info(f"Execute dspsr with shell script: '{work_dir}/dspsr.sh'")

        proc = subprocess.run(["/bin/bash",f"{work_dir}/dspsr.sh"],capture_output=True)
        stdout,stderr = proc.stdout,proc.stderr
        self.logger.info(stdout.decode("UTF-8"))
        self.logger.info(stderr.decode("UTF-8"))

        cp = subprocess.run(["ls", "-l", work_dir], capture_output=True)
        self.logger.info(cp.stdout.decode("UTF-8"))
        avT_filename = os.path.join(work_dir, "{}.avT_{}".format(utc, band['name']))
        return avT_filename



    def process_single(self, pl_nfos):
        """
        Executes the 'single-pulse archive generation' section of the MTSP pipeline

        0. Create working directories
        1. Create first 1000 pulses
           1.1 join sub-bands
           1.2 Apply basis correction
           1.3 Apply channel Mask
           1.4 Fscrunch to N chans
           1.L Loop until all pulses created
        2. Make pulse bundle files
        3. Make fscrunched files
        4. Export results and clean up
        """
        self.logger.info("Process Single on {} observations".format(len(pl_nfos)))

        class sp_file_tracker:
            def __init__(self, logger):
                self.raw_pulses = {}
                self.processed_pulses = {}
                self.garbage = []
                self.logger = logger
                self.lock = multiprocessing.Lock()

            def add_sp_files(self, sp_files, band_name):
                self.lock.acquire()
                for sp in sorted(sp_files):
                    if sp.startswith("pulse"):
                        n = sp.split(".")[0]
                        pn = int(n[6:])
                        if pn in self.processed_pulses:
                            self.garbage.append(sp)
                            continue  # WE already dealt with this pulse fully.
                        if pn in self.raw_pulses:
                            # Add to the sp files for this pulse
                            self.raw_pulses[pn][band_name] = sp
                        else:
                            self.raw_pulses[pn] = {}
                            # A new pulse
                            self.raw_pulses[pn][band_name] = sp
                self.lock.release()

            def garbage_collect(self, nband):
                self.lock.acquire()
                for pn in sorted(self.raw_pulses.keys()):
                    if len(self.raw_pulses[pn]) != nband:
                        self.garbage.extend(self.raw_pulses[pn].values())
                        del self.raw_pulses[pn]
                self.lock.release()

            def add_processed_pulse(self, pn, fname):
                self.lock.acquire()
                self.processed_pulses[pn] = fname
                self.garbage.extend(self.raw_pulses[pn].values())
                del self.raw_pulses[pn]
                self.lock.release()

            def reject(self, pn):
                self.lock.acquire()
                self.garbage.extend(self.raw_pulses[pn].values())
                del self.raw_pulses[pn]
                self.lock.release()

            def get_processed_pulses(self):
                self.lock.acquire()
                pns = sorted(self.processed_pulses.keys())
                out = []
                j = pns[0]
                for i in pns:
                    if i == j:
                        out.append(self.processed_pulses[i])
                    else:
                        self.logger.error("Missing pulses identified! Terminating early.")
                        break
                    j += 1
                self.lock.release()
                return out

        for pl_nfo in pl_nfos:
            input_data = pl_nfo['input_data']

            work_dir = os.path.join(self.workdir, input_data['uid'], "single")
            self.logger.info("work_dir: '{}'".format(work_dir))
            if os.path.isdir(work_dir):
                shutil.rmtree(work_dir)
            os.makedirs(work_dir)

            utc = input_data['utc']
            psr = pl_nfo['psr']

            jones = pl_nfo['jones']

            now = datetime.datetime.utcnow()

            pl_nfo['version']['stage2'] = self.version
            pl_nfo['updated']['stage2'] = self.updated
            pl_nfo['executed']['stage2'] = now.isoformat()


            ephemeris = os.path.join(work_dir, "{}.par".format(psr['name']))
            # USE the same ephemeris as fold, otherwise behaviour is undefined.
            fold_eph_path = os.path.join(pl_nfo['output_root'], 'fold', pl_nfo['output_data']['fold']['ephemeris'])
            shutil.copy(fold_eph_path, ephemeris)

            channel_mask = pl_nfo['zap_chans']

            # Work out the spin frequency.
            f0=1/psr['info']['period']
            # But this may be wrong... so check the par file
            try:
                with open(psr['ephemeris']) as parf:
                    for line in parf:
                        if line.startswith("F0"):
                            e=line.split()
                            f0=float(e[1])
            except Exception:
                self.logger.exception("Errror getting F0")

            pulses_per_sf_file = pl_nfo['input_data']['sf_file_len'] * f0
            self.logger.info(f"Pulsar F0={f0} ; pulses per sf file: {pulses_per_sf_file}")
            sf_files_per_block = max(2, int(np.ceil(self.pulses_per_block / pulses_per_sf_file)))

            self.logger.info("process max {} .sf files at a time".format(sf_files_per_block))

            pl_nfo['output_data']['single'] = {}
            pl_nfo['output_data']['single']['spCF'] = []
            pl_nfo['output_data']['single']['spCf{}'.format(self.nchan_scrunch)] = []

            pl_nfo['processing_log'] = {'single': []}

            pl_nfo['processing_log']['single'].append("Processing with {} threads".format(self.nthread))


            avTCz_name = os.path.join(pl_nfo['output_root'], 'fold', pl_nfo['output_data']['fold']['avTCz'])

            self.logger.info("load predictor from fold data...")
            avTCz = psrchive.Archive_load(avTCz_name)
            pred = make_new_predictor(avTCz, work_dir, self.logger)


            tracker = sp_file_tracker(self.logger)
            sf_start = 0
            more_data = True
            while more_data:
                self.logger.info("Next block {} -> {}".format(sf_start, sf_start + sf_files_per_block))
                for band in input_data['bands']:
                    ext = "sp_{}".format(band['name'])
                    if sf_start >= len(band['sf_files']):
                        more_data = False
                        self.logger.info("No more data!")
                        break

                    sf_files = sorted(band['sf_files'])[sf_start:sf_start + sf_files_per_block]
                    
                    expected_number_of_pulses= len(sf_files) * pulses_per_sf_file
                    min_number_of_pulses = expected_number_of_pulses-pulses_per_sf_file*2 # Hopefully this makes sense.

                    self.dspsr_one_block(pl_nfo, work_dir, psr, ephemeris, sf_files, band)

                    output_files = []
                    for fn in os.scandir(work_dir):
                        if fn.name.endswith(".{}".format(ext)):
                            output_files.append(fn.name)
                    self.logger.info("Found {} pulses, expected ~{} want at least {}".format(len(output_files),expected_number_of_pulses,min_number_of_pulses))
                    error_count=0
                    while len(output_files) < min_number_of_pulses:
                        self.logger.error("Only {} pulses found - not enough, try again...".format(len(output_files)))
                        if error_count > 30:
                            raise RuntimeError("Giving up after 30 tries")
                        error_count+=1
                        time.sleep(error_count)
                        self.logger.info("Retry dspsr")
                        self.dspsr_one_block(pl_nfo, work_dir, psr, ephemeris, sf_files, band)
                        output_files=[]
                        for fn in os.scandir(work_dir):
                            if fn.name.endswith(".{}".format(ext)):
                                output_files.append(fn.name)

                    tracker.add_sp_files(output_files, band['name'])

                tracker.garbage_collect(nband=len(input_data['bands']))

                self.logger.info("Calibrate, combine bands, convert to Stokes, fscrunch")
                self.logger.info(
                    "Total {} pulses to process, {} bands".format(len(tracker.raw_pulses), len(input_data['bands'])))


                if jones == "None":
                    self.logger.warn("No polarisation calibration")
                elif jones == "PreCal":
                    self.logger.info("Pre calibration applied")
                else:
                    self.logger.info("Using {} for pol calibration".format(jones))

                self.logger.info("Process with {} threads".format(self.nthread))
                # Use asynchronous processing to process pulses in parallel.
                threadpool = multiprocessing.Pool(processes=self.nthread, initializer=initialise_process_one_pulse,
                                                  initargs=(
                                                  channel_mask, input_data['bands'], tracker.raw_pulses, work_dir,
                                                  self.nchan_scrunch, avTCz_name, jones))

                keys = sorted(tracker.raw_pulses.keys())
                self.logger.info("Wait for threads to run...")
                i = 0
                for sp_ar_fname in threadpool.imap(process_one_pulse, keys):
                    pn = keys[i]
                    self.logger.debug("Got pulse {}".format(pn))
                    if sp_ar_fname is None:
                        tracker.reject(pn)
                    else:
                        tracker.add_processed_pulse(pn, sp_ar_fname)
                    i += 1

                threadpool.close()
                threadpool.join()

                self.logger.info("Pulses processed, cleaning up...")

                # Can we make this in the thread? Probably not worth it
                for garb in tracker.garbage:
                    os.unlink(os.path.join(work_dir, garb))
                tracker.garbage = []  # we have cleaned out the garbage...

                self.logger.info("Block of .sf files processed")
                sf_start += sf_files_per_block - max(1, int(np.ceil(1.0 / pulses_per_sf_file)))

            # Done all blocks of sf files.
            self.logger.info("All sp files made, make pulse bundles.")
            # 2. Make pulse bundles
            npulse = len(tracker.processed_pulses)
            nbundles = npulse // self.pulse_bundle_size
            self.logger.info("There are {} complete bundles of {} pulses".format(nbundles, self.pulse_bundle_size))

            last = 0
            bundles = []
            pulses = tracker.get_processed_pulses()
            bundle_numbers = []
            for i in range(nbundles):
                start = i * self.pulse_bundle_size
                end = (i + 1) * self.pulse_bundle_size
                if (npulse - end) < 0.25 * self.pulse_bundle_size:
                    end = npulse
                    self.logger.info("Adding last few pulses to end of last bundle")

                last = end
                bundle_numbers.append((start, end))

                bundles.append(pulses[start:end])
            if last < npulse:
                self.logger.info("Creating one last partial bundle")
                bundle_numbers.append((last, npulse))
                bundles.append(pulses[last:])

            # Set up for async processing of bundles
            self.logger.info("Process bundles with {} threads".format(self.nthread))

            pl_nfo['npulses'] = len(pulses)
            pl_nfo['nbundles'] = len(bundles)

            threadpool = multiprocessing.Pool(processes=self.nthread)
            threads = []
            i = 0
            for bundle in bundles:
                bundle_fname = os.path.join(work_dir, "{}_{:05d}-{:05d}.spCf{}".format( \
                    utc, bundle_numbers[i][0], bundle_numbers[i][1] - 1, self.nchan_scrunch))

                Fbundle_fname = os.path.join(work_dir, "{}_{:05d}-{:05d}.spCF".format( \
                    utc, bundle_numbers[i][0], bundle_numbers[i][1] - 1))
                self.logger.info("Creating {}".format(bundle_fname))

                threads.append(threadpool.apply_async(func=process_bundle, args=(bundle, bundle_fname, Fbundle_fname,work_dir)))

                pl_nfo['output_data']['single']['spCf{}'.format(self.nchan_scrunch)].append(
                    os.path.relpath(bundle_fname, work_dir))
                pl_nfo['output_data']['single']['spCF'].append(os.path.relpath(Fbundle_fname, work_dir))
                i += 1

            self.logger.info("Wait for threads to complete")
            for thread in threads:
                thread.get()
            self.logger.info("All bundles complete")
            # Done all bundles

            ## Forget about dynamic spectrum for now
            ## Write out dynamic spectrum
            ##dynamic_spec = np.array(dynamic_spec)
            ## Axis are 0=pulse, 1=window, 2=pol, 3=freq
            ## want     0=window, 1=pol, 2=pulse, 3=freq
            ##dynamic_spec = np.moveaxis(dynamic_spec,(0,1,2),(2,0,1))
            # dspec_fname = os.path.join(work_dir,"{}_dyspec.npy".format(utc))
            ##np.save(dspec_fname, dynamic_spec)
            # 4. copy out data and clean up.

            output_dir = os.path.join(pl_nfo['output_root'], 'single')

            if os.path.isdir(output_dir):
                shutil.rmtree(output_dir)

            shutil.copytree(work_dir, output_dir, symlinks=True)
            shutil.rmtree(work_dir)

            pl_nfo_file = os.path.join(output_dir, "pipeline_info.json")
            with open(pl_nfo_file, 'w') as fp:
                json.dump(pl_nfo, fp)

        return pl_nfos

    def dspsr_one_block(self, pl_nfo, work_dir, psr, ephemeris, sf_files, band):
        ompenv = os.environ.copy()
        ompenv['OMP_NUM_THREADS'] = "{}".format(self.nthread)


        for f in sf_files:
            if not os.path.isfile(f):
                self.logger.error("Missing file {}".format(f))
                raise FileNotFoundError("Missing file {}".format(f))
            with open(f,"rb") as fp:
                dat = fp.read(1024) # Try reading 1kb from file
                self.logger.info("Can open {} read {} bytes".format(f,len(dat)))
                

        cmd = [self.dspsr]
        cmd.extend(self.dspsr_options)
        cmd.extend(['-j', 'edit rm={}'.format(psr['info']['rm'])])
        cmd.extend(['-s', '-K'])  # Single pulse mode, dedisperse output
        cmd.extend(["-E", ephemeris])
        cmd.extend(['-e', "sp_{}".format(band['name'])])

        cmd.extend(sf_files)

        self.logger.info("Process {} sf files".format(len(sf_files)))
        self.logger.info("Execute dspsr: '{}'".format(print_args(cmd)))

        pl_nfo['processing_log']['single'].append(print_args(cmd))

        shellcmd=print_args(cmd)+f" > {work_dir}/dspsr.log 2>&1"
        with open(f"{work_dir}/dspsr.sh","w") as fp:
            fp.write("#!/bin/bash\n")
            fp.write("export OMP_NUM_THREADS={}\n".format(self.nthread))
            fp.write("echo 'Source working dspsr env'\n")
            fp.write("source /home/mkeith/dspsr_works_env\n")
            fp.write("echo 'Running dspsr with command:'\n")
            fp.write(f"echo \"{shellcmd}\"\n")
            fp.write("which dspsr\n")
            fp.write(f"cd {work_dir}\n")
            fp.write(f"{shellcmd}\n\n")
        self.logger.info(f"Execute dspsr with shell script: '{work_dir}/dspsr.sh'")

        proc = subprocess.run(["/bin/bash",f"{work_dir}/dspsr.sh"],capture_output=True)
        stdout,stderr = proc.stdout,proc.stderr
        self.logger.info(stdout.decode("UTF-8"))
        self.logger.info(stderr.decode("UTF-8"))

        # proc = subprocess.Popen(cmd, cwd=work_dir, stderr=subprocess.PIPE, stdout=subprocess.PIPE,
        #                                     env=ompenv)
        # stdout, stderr = proc.communicate()
        # self.logger.info(stdout.decode("UTF-8"))
        # self.logger.info(stderr.decode("UTF-8"))

        cp = subprocess.run(["ls", "-l", work_dir], capture_output=True)
        self.logger.info(cp.stdout.decode("UTF-8"))

    def process_plots(self, pl_nfos):
        self.logger.info("Process Plots on {} observations".format(len(pl_nfos)))

        for pl_nfo in pl_nfos:
            input_data = pl_nfo['input_data']

            work_dir = os.path.join(self.workdir, input_data['uid'], "plots")
            self.logger.info("work_dir: '{}'".format(work_dir))
            if os.path.isdir(work_dir):
                shutil.rmtree(work_dir)
            os.makedirs(work_dir)

            utc = input_data['utc']
            psr = pl_nfo['psr']
            now = datetime.datetime.utcnow()

            pl_nfo['version']['stage3'] = self.version
            pl_nfo['updated']['stage3'] = self.updated
            pl_nfo['executed']['stage3'] = now.isoformat()

            ephemeris = os.path.join(work_dir, "{}.par".format(psr['name']))
            shutil.copy(psr['ephemeris'], ephemeris)

            onwindows = np.array(pl_nfo['windows']['on'],dtype=float)
            offwindows = np.array(pl_nfo['windows']['off'],dtype=float)
            channel_mask = np.array(pl_nfo['zap_chans'],dtype=int)

            pl_nfo['output_data']['plots'] = {'full':{}, 'zoom': {}, 'other':{}}

            pol_label = ["I", "Q", "U", "V", "pa", "Lfrac", "Cfrac"]
            for l in pol_label:
                pl_nfo['output_data']['plots']['full'][l] = []
                pl_nfo['output_data']['plots']['zoom'][l] = []

            pl_nfo['processing_log'] = {'plots': []}


            self.logger.info("Onpulse windows (corrected): {}".format(onwindows))

            plot_windows=None

            spCF_files = pl_nfo['output_data']['single']['spCF']
            single_data_dir = os.path.join(pl_nfo['output_root'], 'single')

            # Load first file to check number of bins
            ar = psrchive.Archive_load(os.path.join(single_data_dir, spCF_files[0]))
            nsub, npol, nband, nbin = ar.get_data().shape
            pulses_per_bundle = nsub


            plot_windows = make_plot_windows(onwindows,self.logger)
            totalw = 0
            for w in plot_windows:
                self.logger.info("Plot window: {} -> {}".format(w[0],w[1]))
                totalw += w[1] - w[0]

            prefer_bins = np.ceil(128 / totalw)

            bin_scrunch = int(np.floor(nbin / prefer_bins))
            if bin_scrunch > 1:
                # Might want to bscrunch a bit...
                while int(nbin) % int(prefer_bins) > 0:
                    prefer_bins += 1

            bin_scrunch = max(int(np.floor(nbin / prefer_bins)), 1)

            # Here we use the S/N computed earlier to determine if the scrunching is really needed.
            if 'snr_per_pulse' in pl_nfo:
                snr_per_bin = pl_nfo['snr_per_pulse'] / np.sqrt(totalw*nbin/bin_scrunch)
                self.logger.info("bins={:.0f}, snr per pulse = {:.2f}, per bin = {:.2f}".format(prefer_bins,pl_nfo['snr_per_pulse'],snr_per_bin))
                while snr_per_bin > 3 and bin_scrunch > 1:
                    bin_scrunch /= 2
                    snr_per_bin = pl_nfo['snr_per_pulse'] / np.sqrt(totalw*nbin/bin_scrunch)
                    prefer_bins *= 2
                    self.logger.info("bins={:.0f}, snr per pulse = {:.2f}, per bin = {:.2f}".format(prefer_bins,pl_nfo['snr_per_pulse'],snr_per_bin))

            nwindow = len(plot_windows)
            self.logger.info("bscrunch by {}".format(bin_scrunch))
            pl_nfo['bscrunch'] = bin_scrunch

            phases = np.linspace(0, 1, int(nbin/bin_scrunch), endpoint=False)
            offmask = windows_to_mask(offwindows[0] , phases)
            onmask = windows_to_mask(onwindows[0], phases)

            if len(offwindows) > 1:
                for w in offwindows[1:]:
                    offmask = np.logical_or(offmask,windows_to_mask(w, phases))

            if len(onwindows) > 1:
                for w in onwindows[1:]:
                    onmask = np.logical_or(onmask, windows_to_mask(w, phases))

            # Plot folded archive


            avTCz = pl_nfo['output_data']['fold']['avTCz']
            fold_data_dir = os.path.join(pl_nfo['output_root'], 'fold')
            ar=psrchive.Archive_load(os.path.join(fold_data_dir,avTCz))
            ar.dedisperse()
            ar.defaraday()
            ar.remove_baseline()

            ar.tscrunch()

            freq_lo = ar.get_centre_frequency() - ar.get_bandwidth() / 2.0
            freq_hi = ar.get_centre_frequency() + ar.get_bandwidth() / 2.0

            dat=ar.get_data()[0,:,:,:]

            tmplt = pl_nfo['output_data']['fold']['template']
            tmplt_ar=psrchive.Archive_load(os.path.join(fold_data_dir,tmplt))
            tmplt_ar.tscrunch()
            tmplt_ar.fscrunch()

            align_template(ar,tmplt_ar)
            tmplt_dat = tmplt_ar.get_data()[0,0,0,:]

            zap_chans = np.array(pl_nfo['zap_chans']).astype(int)

            # def plot_folded_archive(data, template, flo, fhi, zap_chans, ipol, plotname, psrname, plot_windows=None):


            pol_label = ["I", "Q", "U", "V", "pa", "Lfrac"]
            for i in range(4):
                plotname = "{}.F_{}_full.png".format(utc,pol_label[i])
                pl_nfo['output_data']['plots']['full']['Fstack_{}'.format(pol_label[i])] = [plotname]
                plot_folded_archive(dat,tmplt_dat,freq_lo,freq_hi,zap_chans,i,os.path.join(work_dir, plotname),psr['name'])

                plotname = "{}.F_{}_zoom.png".format(utc,pol_label[i])
                pl_nfo['output_data']['plots']['zoom']['Fstack_{}'.format(pol_label[i])] = [plotname]
                plot_folded_archive(dat,tmplt_dat,freq_lo,freq_hi,zap_chans,i,os.path.join(work_dir, plotname),psr['name'],plot_windows=plot_windows)






            # Plot single pulses

            data_list=[]
            max_plots=10000/self.pulse_bundle_size
            self.logger.info("Make plots with {} windows and {} bins".format(nwindow, nbin / bin_scrunch))
            for i in range(len(spCF_files)):
                data_list.append(self.plot_one_pulse(i, bin_scrunch, offmask, pl_nfo, plot_windows, psr, pulses_per_bundle, single_data_dir,
                                                     spCF_files, work_dir))
                if i >= max_plots:
                    break

            self.logger.info("Individual plots made".format(nwindow, nbin / bin_scrunch))
            dat = np.concatenate(data_list,axis=0) # Join in subint axis


            # Pulse energy distribution


            plotname = "{}.ped.png".format(utc)
            pl_nfo['output_data']['plots']['other']['ped'] = [plotname]
            plot_ped(dat, os.path.join(work_dir, plotname), psr['name'], onmask, offmask)

            plotname = "{}.I_hist.png".format(utc)
            pl_nfo['output_data']['plots']['other']['I_hist'] = [plotname]
            plot_pulse_intensity_hist(dat, os.path.join(work_dir, plotname), psr['name'], plot_windows)

            plotname = "{}.pa_hist.png".format(utc)
            pl_nfo['output_data']['plots']['other']['pa_hist'] = [plotname]
            plot_pulse_pa_hist(dat, os.path.join(work_dir, plotname), psr['name'], plot_windows)

            plotname = "{}.lrfs.png".format(utc)
            pl_nfo['output_data']['plots']['other']['lrfs'] = [plotname]
            plot_lrf_spec(dat, os.path.join(work_dir, plotname), psr['name'], plot_windows)

            for i,plot_window in enumerate(plot_windows):
                plotname = "{}.lrfs2_{}.png".format(utc, i)
                pl_nfo['output_data']['plots']['other']['lrfs2'] = [plotname]
                #plot_lrfs2(fulldat, os.path.join(work_dir, plotname), psr['name'], [0., 1.], offmask=fulloffmask)
                plot_lrfs2(dat, os.path.join(work_dir, plotname), psr['name'], plot_window, offmask=offmask)

            plotname = "{}.p3evolution_{}.png".format(utc, i)
            pl_nfo['output_data']['plots']['other']['p3evolution'] = [plotname]
            plot_p3evolution(dat, os.path.join(work_dir, plotname), psr['name'], offmask=offmask)

            plotname = "{}.2dfs.png".format(utc)
            pl_nfo['output_data']['plots']['other']['2dfs'] = [plotname]
            plot_2dfs(dat, os.path.join(work_dir, plotname), psr['name'], plot_windows)

            self.logger.info("Compress images")
            # compress pictures
            imglist=[]
            for type in pl_nfo['output_data']['plots']:
                for tt in pl_nfo['output_data']['plots'][type]:
                    self.logger.info("{} {} {}".format(type,tt,pl_nfo['output_data']['plots'][type][tt]))
                    imglist.extend(pl_nfo['output_data']['plots'][type][tt])
            squash_images(work_dir,imglist)

            # Save 'dat' file
            datname="{}.npz".format(utc)
            pl_nfo['output_data']['plots']['dat'] = [datname]
            np.savez_compressed(os.path.join(work_dir,datname),dat=dat)

            # Write out data
            output_dir = os.path.join(pl_nfo['output_root'], 'plots')

            self.logger.info("Copy out {} => {}".format(work_dir,output_dir))
            if os.path.isdir(output_dir):
                shutil.rmtree(output_dir)

            shutil.copytree(work_dir, output_dir, symlinks=True)
            shutil.rmtree(work_dir)

            pl_nfo_file = os.path.join(output_dir, "pipeline_info.json")
            with open(pl_nfo_file, 'w') as fp:
                json.dump(pl_nfo, fp)

        return pl_nfos

    def plot_one_pulse(self, i, bin_scrunch, offmask, pl_nfo, plot_windows, psr, pulses_per_bundle, single_data_dir,
                       spCF_files, work_dir):

        pol_label = ["I", "Q", "U", "V", "pa", "Lfrac"]
        y0 = i * pulses_per_bundle
        spCF_name = spCF_files[i]
        self.logger.debug("load {}".format(os.path.join(single_data_dir, spCF_name)))
        spCF = psrchive.Archive_load(os.path.join(single_data_dir, spCF_name))
        # First, rotate phase to put the wraps at the edge

        do_debaseline=True
        if 'zap_info' in pl_nfo['input_data']:
            if 'debaseline' in pl_nfo['input_data']['zap_info']:
                do_debaseline =  pl_nfo['input_data']['zap_info']['debaseline']

        spCF.fscrunch()
        if bin_scrunch > 1:
            spCF.bscrunch(int(bin_scrunch))
        # Now we work on the data
        dat = spCF.get_data()
        nsub, npol, nband, nbin = dat.shape
        self.logger.debug("Initial dat     shape = {}".format(dat.shape))

        if do_debaseline:
            self.logger.debug("Debaseline")
            debaseline(dat, offmask,self.logger)
            self.logger.debug("Debaseline - done")
        else:
            self.logger.debug("No debaseline as disabled -- try to directly estimate mean of noise to subtract")
            demean(dat)

        # There should be no bands, but sum anyway just in case
        dat = np.mean(dat, axis=2)  # sub, pol, band, bin

        # Wrap the data to make it possible to plot over the edge.
        pdat = np.pad(dat, pad_width=((0, 0), (0, 0), (nbin, nbin)), mode='wrap')
        # The X-axis of the plot in phase
        x = np.linspace(-1, 2, 3 * nbin, endpoint=False)
        # Tscrunch
        totalprof = np.mean(pdat, axis=0)
        totallin = np.sqrt(np.power(totalprof[2, :], 2) + np.power(totalprof[1, :], 2))
        self.logger.debug("Final dat       shape = {}".format(pdat.shape))
        self.logger.debug("Final totalprof shape = {}".format(totalprof.shape))
        self.logger.debug("Final x         shape = {}".format(x.shape))
        position_angle = 0.5 * np.rad2deg(np.arctan2(pdat[:, 2, :], pdat[:, 1, :]))
        linear_pol = np.sqrt(np.power(pdat[:, 2, :], 2) + np.power(pdat[:, 1, :], 2))

        linear_pol -= np.mean(linear_pol[:, :nbin][:, offmask])
        linear_pol_rms = np.std(linear_pol[:, :nbin][:, offmask])
        cir_rms = np.std(pdat[:, 3, :nbin][:, offmask])
        for ipol in range(npol):
            plotname = "{}.{}_full.png".format(spCF_name, pol_label[ipol])
            self.logger.debug("Making {}".format(plotname))
            plot_single_pol(x, y0, pdat, totalprof, os.path.join(work_dir, plotname), psr['name'], ipol=ipol)
            pl_nfo['output_data']['plots']['full']['{}'.format(pol_label[ipol])].append(plotname)

            plotname = "{}.{}_zoom.png".format(spCF_name, pol_label[ipol])
            self.logger.debug("Making {}".format(plotname))
            plot_single_pol(x, y0, pdat, totalprof, os.path.join(work_dir, plotname), psr['name'], ipol=ipol,
                            plot_windows=plot_windows)
            pl_nfo['output_data']['plots']['zoom']['{}'.format(pol_label[ipol])].append(plotname)


        plotname = "{}.pa_full.png".format(spCF_name)
        pl_nfo['output_data']['plots']['full']['pa'].append(plotname)
        self.logger.debug("Making {}".format(plotname))
        plot_position_angle(x, y0, position_angle, linear_pol, linear_pol_rms, totalprof, totallin, totalprof[3],
                            os.path.join(work_dir, plotname), psr['name'])


        plotname = "{}.pa_zoom.png".format(spCF_name)
        pl_nfo['output_data']['plots']['zoom']['pa'].append(plotname)
        self.logger.debug("Making {}".format(plotname))
        plot_position_angle(x, y0, position_angle, linear_pol, linear_pol_rms, totalprof, totallin, totalprof[3],
                            os.path.join(work_dir, plotname), psr['name'], plot_windows=plot_windows)

        plotname = "{}.Lfrac_full.png".format(spCF_name)
        pl_nfo['output_data']['plots']['full']['Lfrac'].append(plotname)
        self.logger.debug("Making {}".format(plotname))
        plot_lin_frac(x, y0, pdat, linear_pol, totalprof, totallin, linear_pol_rms, os.path.join(work_dir, plotname),
                      psr['name'])

        plotname = "{}.Lfrac_zoom.png".format(spCF_name)
        self.logger.debug("Making {}".format(plotname))
        pl_nfo['output_data']['plots']['zoom']['Lfrac'].append(plotname)
        plot_lin_frac(x, y0, pdat, linear_pol, totalprof, totallin, linear_pol_rms, os.path.join(work_dir, plotname),
                      psr['name'], plot_windows=plot_windows)

        plotname = "{}.Cfrac_full.png".format(spCF_name)
        self.logger.debug("Making {}".format(plotname))
        pl_nfo['output_data']['plots']['full']['Cfrac'].append(plotname)
        plot_cir_frac(x, y0, pdat, cir_rms, totalprof, os.path.join(work_dir, plotname), psr['name'])

        plotname = "{}.Cfrac_zoom.png".format(spCF_name)
        pl_nfo['output_data']['plots']['zoom']['Cfrac'].append(plotname)
        self.logger.debug("Making {}".format(plotname))
        plot_cir_frac(x, y0, pdat, cir_rms, totalprof, os.path.join(work_dir, plotname), psr['name'],
                      plot_windows=plot_windows)


        return dat
