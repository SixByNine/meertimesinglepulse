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

from MTSP_functions import apply_basis_correction, clean_firststage, mask_to_windows, windows_to_mask, get_onoff, \
    apply_channel_mask, clean_secondstage, combine_freq, combine_time, get_wrap_phase, make_new_predictor, \
    install_ephemeris, print_args

from MTSP_multiprocess import process_one_pulse, initialise_process_one_pulse, process_bundle


class MTSP:
    def __init__(self, workdir, outdir, logger, threads=1):
        self.dspsr = 'dspsr'
        self.dspsr_options = ['-a', 'psrfits', '-scloffs', '-j', 'edit rcvr:hand=-1']
        self.workdir = workdir
        self.outdir = outdir
        self.logger = logger
        self.version = "0.96"
        self.updated = "2019-11-05"
        self.pulses_per_block = 10000
        self.pulse_bundle_size = 100
        self.nchan_scrunch = 16
        self.nthread = threads

    def get_fold_nfo(self, observations):
        self.logger.info("Find fold nfo on {} observations".format(len(observations)))
        nfo_list = []
        for input_data in observations:
            utc = input_data['utc']
            psr = input_data['psr']
            output_root = os.path.join(self.outdir, psr['name'], utc)
            for bd in os.scandir(output_root):
                self.logger.debug("Looking for pipeline_info.json in {}".format(bd.path))
                if bd.is_dir():
                    fn = os.path.join(bd.path, "fold", "pipeline_info.json")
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
        ompenv = os.environ.copy()
        ompenv['OMP_NUM_THREADS'] = "{}".format(self.nthread)
        for input_data in observations:
            # 0. Create working directories

            work_dir = os.path.join(self.workdir, input_data['uid'], "fold")
            self.logger.info("work_dir: '{}'".format(work_dir))
            if os.path.isdir(work_dir):
                shutil.rmtree(work_dir)
            os.makedirs(work_dir)

            utc = input_data['utc']
            psr = input_data['psr']

            ephemeris = os.path.join(work_dir, "{}.par".format(psr['name']))
            template = os.path.join(work_dir, "{}.std".format(psr['name']))

            shutil.copy(psr['ephemeris'], ephemeris)
            shutil.copy(psr['template'], template)

            std = psrchive.Archive_load(template)
            std.pscrunch()
            std.fscrunch()

            now = datetime.datetime.utcnow()

            pl_nfo = {}
            pl_nfo['version'] = {'stage1': self.version}
            pl_nfo['updated'] = {'stage1': self.updated}
            pl_nfo['executed'] = {'stage1': now.isoformat()}
            pl_nfo['input_data'] = input_data

            pl_nfo['output_data'] = {}
            pl_nfo['processing_log'] = {'fold': []}

            install_ephemeris(ephemeris, psr)

            pl_nfo['psr'] = psr
            self.logger.info("{}".format(psr))

            # Use dspsr to fold first profiles
            avT_data = []
            band_names = []
            for band in input_data['bands']:
                cmd = [self.dspsr]
                cmd.extend(self.dspsr_options)
                cmd.extend(['-j', 'edit rm={}'.format(psr['info']['rm'])])
                cmd.extend(["-E", ephemeris])
                cmd.extend(['-O', utc])
                cmd.extend(['-e', "avT_{}".format(band['name'])])
                cmd.extend(band['sf_files'])
                self.logger.info("Execute dspsr: '{}'".format(print_args(cmd)))
                pl_nfo['processing_log']['fold'].append(print_args(cmd))
                proc = subprocess.Popen(cmd, cwd=work_dir, stderr=subprocess.PIPE, stdout=subprocess.PIPE, env=ompenv)
                stdout, stderr = proc.communicate()
                self.logger.info(stdout.decode("UTF-8"))
                self.logger.info(stderr.decode("UTF-8"))
                avT_data.append(os.path.join(work_dir, "{}.avT_{}".format(utc, band['name'])))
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

            # 1.2 Calibrate (currently only pac -XP basis corrections)
            self.logger.info("Calibration (only basis correction)")
            apply_basis_correction(avT)
            pl_nfo['calibration'] = "BasisCorrection"

            self.logger.info("RFI Clean (stage 1)")
            # 2. Initial cleaning
            clean_input = avT.clone()
            clean_input.remove_baseline()
            clean_input.dedisperse()
            clean_input.pscrunch()

            zapmask = clean_firststage(clean_input, std)
            channel_mask = np.arange(len(zapmask))[zapmask]

            clean = clean_input.clone()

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
            avTCz.unload(avTCz_name)

            # 5. re-find on-off regions
            on, off = get_onoff(avTCz, std)
            on_regions, off_regions = mask_to_windows(on, off)
            pl_nfo['windows'] = {'on': on_regions.tolist(), 'off': off_regions.tolist()}
            pl_nfo['zap_chans'] = channel_mask.tolist()

            # 6. Export results

            pl_nfo['output_root'] = os.path.join(self.outdir, psr['name'], utc, outband)

            # TODO: add output files to pl_nfo

            output_dir = os.path.join(pl_nfo['output_root'], 'fold')

            pl_nfo['output_data']['fold'] = {}
            pl_nfo['output_data']['fold']['avT'] = os.path.relpath(avT_name, work_dir)
            pl_nfo['output_data']['fold']['avTCz'] = os.path.relpath(avTCz_name, work_dir)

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
            now = datetime.datetime.utcnow()

            pl_nfo['version']['stage2'] = self.version
            pl_nfo['updated']['stage2'] = self.updated
            pl_nfo['executed']['stage2'] = now.isoformat()

            ephemeris = os.path.join(work_dir, "{}.par".format(psr['name']))
            shutil.copy(psr['ephemeris'], ephemeris)

            onwindows = pl_nfo['windows']['on']
            offwindows = pl_nfo['windows']['off']
            channel_mask = pl_nfo['zap_chans']

            wrap_phase = get_wrap_phase(offwindows)
            pl_nfo['wrap_phase'] = "{:.2f}".format(wrap_phase)

            pulses_per_sf_file = 10.0 / psr['info']['period']
            sf_files_per_block = max(2, int(np.ceil(self.pulses_per_block / pulses_per_sf_file)))

            self.logger.info("process max {} .sf files at a time".format(sf_files_per_block))

            pl_nfo['output_data']['single'] = {}
            pl_nfo['output_data']['single']['spCF'] = []
            pl_nfo['output_data']['single']['spCf{}'.format(self.nchan_scrunch)] = []

            pl_nfo['processing_log'] = {'single': []}

            pl_nfo['processing_log']['single'].append("Processing with {} threads".format(self.nthread))

            self.logger.info("load predictor from fold data...")
            avTCz_name = os.path.join(pl_nfo['output_root'], 'fold', pl_nfo['output_data']['fold']['avTCz'])
            avTCz = psrchive.Archive_load(avTCz_name)
            pred = make_new_predictor(avTCz, work_dir, self.logger)

            ompenv = os.environ.copy()
            ompenv['OMP_NUM_THREADS'] = "{}".format(self.nthread)
            tracker = sp_file_tracker(self.logger)
            sf_start = 0
            more_data = True
            while more_data:
                self.logger.info("Next block {} -> {}".format(sf_start, sf_start + sf_files_per_block))
                for band in input_data['bands']:
                    ext = "sp_{}".format(band['name'])
                    cmd = [self.dspsr]
                    cmd.extend(self.dspsr_options)
                    cmd.extend(['-j', 'edit rm={}'.format(psr['info']['rm'])])
                    cmd.extend(['-s', '-K'])  # Single pulse mode, dedisperse output
                    cmd.extend(["-E", ephemeris])
                    cmd.extend(['-p', pl_nfo['wrap_phase']])  # Set wrap phase to avoid splitting pulse.
                    cmd.extend(['-e', "sp_{}".format(band['name'])])

                    if sf_start >= len(band['sf_files']):
                        more_data = False
                        self.logger.info("No more data!")
                        break

                    sf_files = sorted(band['sf_files'])[sf_start:sf_start + sf_files_per_block]

                    cmd.extend(sf_files)

                    self.logger.info("Process {} sf files".format(len(sf_files)))
                    self.logger.info("Execute dspsr: '{}'".format(print_args(cmd)))

                    pl_nfo['processing_log']['single'].append(print_args(cmd))

                    proc = subprocess.Popen(cmd, cwd=work_dir, stderr=subprocess.PIPE, stdout=subprocess.PIPE,
                                            env=ompenv)
                    stdout, stderr = proc.communicate()
                    self.logger.info(stdout.decode("UTF-8"))
                    self.logger.info(stderr.decode("UTF-8"))

                    output_files = []
                    for fn in os.scandir(work_dir):
                        if fn.name.endswith(".{}".format(ext)):
                            output_files.append(fn.name)

                    tracker.add_sp_files(output_files, band['name'])

                tracker.garbage_collect(nband=len(input_data['bands']))

                self.logger.info("Calibrate, combine bands, convert to Stokes, fscrunch")
                self.logger.info(
                    "Total {} pulses to process, {} bands".format(len(tracker.raw_pulses), len(input_data['bands'])))

                self.logger.info("Process with {} threads".format(self.nthread))
                # Use asynchronous processing to process pulses in parallel.
                threadpool = multiprocessing.Pool(processes=self.nthread, initializer=initialise_process_one_pulse,
                                                  initargs=(
                                                  channel_mask, input_data['bands'], tracker.raw_pulses, work_dir,
                                                  self.nchan_scrunch, avTCz_name))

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
            threadpool = multiprocessing.Pool(processes=self.nthread)
            threads = []
            i = 0
            for bundle in bundles:
                bundle_fname = os.path.join(work_dir, "{}_{:05d}-{:05d}.spCf{}".format( \
                    utc, bundle_numbers[i][0], bundle_numbers[i][1] - 1, self.nchan_scrunch))

                Fbundle_fname = os.path.join(work_dir, "{}_{:05d}-{:05d}.spCF".format( \
                    utc, bundle_numbers[i][0], bundle_numbers[i][1] - 1))
                self.logger.info("Creating {}".format(bundle_fname))

                threads.append(threadpool.apply_async(func=process_bundle, args=(bundle, bundle_fname, Fbundle_fname)))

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
