from alt.PRESS_functions import PRESS_dataset

MTSP_settings = {}
MTSP_settings['inputroot'] = '/fred/oz146/incoming/search'
MTSP_settings['outdir'] = '/fred/oz146/sp_processed'
MTSP_settings['wrkdir'] = '/fred/oz146/users/mkeith/work'
MTSP_settings['stddir'] = '/fred/oz146/users/mkeith/templates'
MTSP_settings['ephdir'] = '/fred/oz146/users/mkeith/ephemerdies'
MTSP_settings['batdir'] = '/fred/oz146/users/mkeith/batch'
MTSP_settings['psrinfo'] = '/fred/oz146/users/mkeith/MTSP/psr.info'
MTSP_settings['dm_override'] = '/fred/oz146/users/mkeith/MTSP/psr.dm_override'
MTSP_settings['rm_override'] = '/fred/oz146/users/mkeith/MTSP/psr.rm_override'
MTSP_settings['jones_index'] = '/fred/oz146/users/mkeith/MTSP/jones.index'
MTSP_settings['threads'] = 1
MTSP_settings['pulse_bundle_size'] = 256
MTSP_settings['cal_valid_after'] = 8
MTSP_settings['zaplist'] = '/fred/oz146/users/mkeith/MTSP/zap.json'
MTSP_settings['zapdir'] = '/fred/oz146/users/mkeith/MTSP/obs_zaps'

MTSP_settings['dspsr_options'] = [] # extra options to pass to dspsr.

MTSP_settings['datasetclass']=PRESS_dataset
