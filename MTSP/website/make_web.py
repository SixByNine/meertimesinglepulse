#!/usr/bin/env python

import json

import os, sys


jsonfiles=[]
for arg in sys.argv[1:]:
    for root, dirnames, filenames in os.walk(arg):
        for filename in filenames:
            if filename=="pipeline_info.json":
                jsonfiles.append(os.path.join(root,filename))


pulsars=[]
observations={}
names=[]

for jf in jsonfiles:
    with open(jf) as f:
        plnfo = json.load(f)

        #print(plnfo.keys())
        root=os.path.dirname(jf)
        psr=plnfo['psr']['name']
        utc=plnfo['input_data']['utc']
        firstplot=os.path.join(root,plnfo['output_data']['plots']['zoom']['I'][0])
        histplot="missing.png"
        corplot="missing.png"
        paplot="missing.png"

        vstr = "{}/{}/{}".format(plnfo['version']['stage1'],plnfo['version']['stage2'],plnfo['version']['stage3'])
        if 'I_hist' in plnfo['output_data']['plots']['other']:
            histplot=os.path.join(root,plnfo['output_data']['plots']['other']['I_hist'][0])
        if 'pa_hist' in plnfo['output_data']['plots']['other']:
            paplot=os.path.join(root,plnfo['output_data']['plots']['other']['pa_hist'][0])
        if 'lrfs' in plnfo['output_data']['plots']['other']:
            corplot=os.path.join(root,plnfo['output_data']['plots']['other']['lrfs'][0])

        cal=plnfo['calibration']
        if cal == "V/H Correction Applied":
            cal = "Y"
        else:
            cal = "N"

        bands=[]
        for b in plnfo['input_data']['bands']:
            bands.append(b['name'])

        bandname = "+".join(bands)
        obsinfo={'utc':utc, 'bandname':bandname, 'firstplot':firstplot, 'paplot': paplot, 'histplot': histplot, 'corplot': corplot, 'versions':vstr, 'cal':cal}

        if psr in names:
            observations[psr].insert(0,obsinfo)
        else:
            names.append(psr)
            pulsars.append(plnfo['psr'])
            observations[psr] = [obsinfo]

        print(psr,utc)


menuinfo={'pulsars':pulsars, 'obs':observations}
with open('menu.json','w') as f:
    json.dump(menuinfo,f)

