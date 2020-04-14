import os

import psrchive

from MTSP_functions import combine_time
from MTSP_functions import apply_pol_cal, apply_channel_mask, combine_freq, is_full_period
import multiprocessing


class class_process_one_pulse:
    def __init__(self, channel_mask, bands, raw_pulses, work_dir, nchan_scrunch, ar, calibrator):
        self.channel_mask = channel_mask
        self.bands = bands
        self.raw_pulses = raw_pulses
        self.work_dir = work_dir
        self.nchan_scrunch = nchan_scrunch
        self.ar = psrchive.Archive_load(ar)
        self.pred = self.ar.get_model()
        self.calibrator = calibrator
        self.pred.load_file(os.path.join(work_dir, "t2pred.dat"))


global_process_one_pulse = None


def initialise_process_one_pulse(channel_mask, bands, raw_pulses, work_dir, nchan_scrunch, ar, jones):
    global global_process_one_pulse
    # Create calibration object (per thread) if required
    if jones == "None" or jones == "PreCal":
        cal = None
    else:
        cal = psrchive.ManualPolnCalibrator(jones)

    global_process_one_pulse = class_process_one_pulse(channel_mask=channel_mask, bands=bands, raw_pulses=raw_pulses,
                                                       work_dir=work_dir, nchan_scrunch=nchan_scrunch, ar=ar, calibrator=cal)

def process_one_pulse(pn):
    global global_process_one_pulse
    channel_mask = global_process_one_pulse.channel_mask
    bands = global_process_one_pulse.bands
    pred = global_process_one_pulse.pred
    raw_pulse = global_process_one_pulse.raw_pulses[pn]
    work_dir = global_process_one_pulse.work_dir
    nchan_scrunch = global_process_one_pulse.nchan_scrunch
    calibrator = global_process_one_pulse.calibrator

    reject = False
    if len(bands) > 1:
        ars = []
        for band_name in raw_pulse:
            f = raw_pulse[band_name]

            ar = (psrchive.Archive_load(os.path.join(work_dir, f)))
            if not is_full_period(ar):
                # self.logger.info("Reject fractional pulse {} ({:.5f} s)".format(f, ar.integration_length()))
                reject = True
                break

            # Here we do need to update the model as the dedispersion frequency
            # is different for the two parts of the band...
            # ar.set_ephemeris(ephemeris)
            # ar.update_model()
            ar.set_model(pred)
            ars.append(ar)
        if not reject:
            sp_ar = combine_freq(ars)
    else:
        f = raw_pulse[bands[0]['name']]
        sp_ar = psrchive.Archive_load(os.path.join(work_dir, f))
        # DO NOT UPDATE MODEL... this breaks single pulse data
        # Subint start ties will be wrong.
        # sp_ar.set_ephemeris(ephemeris)
        # sp_ar.update_model()
        #sp_ar.set_model(pred)
        if not is_full_period(sp_ar):
            # self.logger.info("Reject fractional pulse {} ({:.5f} s)".format(f, sp_ar.integration_length()))
            reject = True

    if reject:
        return None
    else:
        sp_ar.dedisperse()
        # sp_ar.update_model()
        # sp_ar.set_model(pred)
        apply_pol_cal(sp_ar,cal=calibrator)
        apply_channel_mask(sp_ar, channel_mask)
        sp_ar.defaraday()
        sp_ar.convert_state(b"Stokes")

        sp_ar.fscrunch_to_nchan(nchan_scrunch)

        sp_ar_fname = os.path.join(work_dir, "pulse_{:08d}.sp".format(pn))
        sp_ar.unload(sp_ar_fname)

        # tracker.add_processed_pulse(pn, sp_ar_fname)
        return sp_ar_fname


def process_bundle(bundle, bundle_fname, fbundle_fname, work_dir):
    ars = []
    for fn in bundle:
        ar = psrchive.Archive_load(fn)
        ars.append(ar)
    added = combine_time(ars)

    ### Attempt set the predictor somehow. I'm not sure about this.
    # This makes no sense and is not needed MJK Feb-2020
    # BReaks subint start times
    #added.update_model()
    #pred = added.get_model()
    #pred.load_file(os.path.join(work_dir, "t2pred.dat"))
    #added.set_model(pred)
    ####

    added.unload(bundle_fname)
    added.fscrunch()
    added.unload(fbundle_fname)
    # Delete the old data...
    for fn in bundle:
        os.unlink(fn)
