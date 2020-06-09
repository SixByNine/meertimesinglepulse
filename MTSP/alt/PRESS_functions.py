import os

from MTSP import MTSP_dataset, parse_obsheader


class PRESS_dataset(MTSP_dataset):
    """Scan directories in the PRESS format (i.e. UTC first then pulsar)"""

    def scan_directory(self, directory, psrmask="J", utcmask="2"):
        # scan pulsar directores

        for ud in os.scandir(directory):
            if ud.is_dir() and ud.name.startswith(utcmask):
                utc = ud.name
                self.logger.debug("Looking for data at UTC ={}".format(utc))
                for pd in os.scandir(ud.path):
                    if pd.is_dir() and pd.name.startswith(psrmask):
                        psrname = pd.name
                        self.logger.debug("Looking for data with psr={}".format(psrname))
                        # scan for UTC directories
                        observation = self.create_observation(psrname, utc)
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
                                if len(sf_files) > 0:
                                    observation['bands'].append({'name': "{:.0f}".format(float(bd.name)),
                                                                 'sf_files': sorted(sf_files)})
                        if len(observation['bands']) > 0:
                            self.observations.append(observation)
