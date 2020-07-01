from MTSP_dataset import MTSP_dataset

MTSP_settings = {}
MTSP_settings['inputroot'] = '/fred/oz005/search'
MTSP_settings['outdir'] = '/fred/oz005/search_processed'
MTSP_settings['wrkdir'] = '/fred/oz005/users/mkeith/work'
MTSP_settings['stddir'] = '/fred/oz005/search_processed/meertime_templates'
#MTSP_settings['ephdir'] = '/fred/oz005/timing_processed/meertime_ephemerides'
#MTSP_settings['ephdir'] = '/fred/oz005/users/aparthas/reprocessing_MK/TPA/tpa_ephemerides/'
MTSP_settings['ephdir'] = '/fred/oz005/search_processed/new_pars/'
MTSP_settings['batdir'] = '/fred/oz005/search_processed/batch'
MTSP_settings['psrinfo'] = '/home/mkeith/MTSP/psr.info'
MTSP_settings['dm_override'] = '/home/mkeith/MTSP/psr.dm_override'
MTSP_settings['rm_override'] = '/home/mkeith/MTSP/psr.rm_override'
MTSP_settings['jones_index'] = '/home/mkeith/MTSP/jones.index'
MTSP_settings['threads'] = 1
MTSP_settings['pulse_bundle_size'] = 256
MTSP_settings['cal_valid_after'] = 8
MTSP_settings['zaplist'] = '/home/mkeith/MTSP/zap1284.json'
MTSP_settings['zapdir'] = '/home/mkeith/MTSP/obs_zaps'
MTSP_settings['min_sf'] = 2
MTSP_settings['dspsr_options'] = ['-j','edit rcvr:hand=-1']
MTSP_settings['datasetclass']=MTSP_dataset
