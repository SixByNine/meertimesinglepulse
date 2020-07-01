import os
import re

from MTSP_dataset import MTSP_dataset


class PRESS_dataset(MTSP_dataset):
    """Scan directories in the PRESS format (i.e. UTC first then pulsar)"""

    def scan_directory(self, directory, psrmask="J", utcmask="2", min_n_sf=1):
        # scan pulsar directores

        for ud in os.scandir(directory):
            if ud.is_dir() and ud.name.startswith(utcmask):
                #utc = ud.name
                utc = re.sub(r"(..)-(..)-(..)$",r"\1:\2:\3",ud.name) # PRESS utc is in a funny format
                self.logger.debug("Looking for data at UTC ={} ({})".format(utc,ud.name))
                for pd in os.scandir(ud.path):
                    if pd.is_dir() and pd.name.startswith(psrmask):
                        psrname = pd.name
                        if psrname.endswith("_R"):
                            # this is a cal observation, skip
                            continue
                        self.logger.debug("Looking for data with psr={}".format(psrname))
                        # scan for UTC directories
                        # scan for band data
                        for bd in os.scandir(pd.path):
                            if bd.is_dir() and self.isfloat(bd.name):
                                # CURRENTLY for PRESS make 1 obs per subband, rather than
                                # trying to merge sub-bands
                                observation = self.create_observation(psrname, utc)
                                observation['uid'] += "_{}".format(bd.name)
                                self.logger.debug("Looking for data in band ={}".format(bd.name))
                                sf_files = []
                                for sf in os.scandir(bd.path):
                                    if sf.name.endswith(".sf"):
                                        sf_files.append(sf.path)
                                    if sf.name == "obs.header":
                                        observation['header'] = self.parse_obsheader(sf.path)
                                if len(sf_files) >= min_n_sf:
                                    observation['bands'].append({'name': "{:.0f}".format(float(bd.name)),
                                                                 'sf_files': sorted(sf_files)})
                            if len(observation['bands']) > 0:
                                self.observations.append(observation)
