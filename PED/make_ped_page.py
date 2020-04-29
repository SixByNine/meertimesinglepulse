#!/usr/bin/env python

import argparse
import numpy as np
import matplotlib


if __name__ == "__main__":
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os,sys
from uncertainties import ufloat

parser = argparse.ArgumentParser("Make TPA PED visualisations")
parser.add_argument("path")
args = parser.parse_args()



class Result:
    def __init__(self, dir, psr,obs,model):
        self.psr=psr
        self.obs=obs
        self.dir=dir
        self.model=model
        self.dirname=model
        self.nc=2
        if model=="lognormal":
            self.nc=1
            self.model="L"
        if model=="normal":
            self.nc=1
            self.model="N"
        if model=="iG":
            self.nc=1

        resfile = os.path.join(dir,"result.txt")
        with open(resfile) as f:
            l = f.readline()
            keys = l.split()[1:]
            vals = np.loadtxt(f,dtype=float)
        self.keys=keys
        self.vals=vals
        self.dict = dict(zip(keys,vals))
        self.log_z = self.dict['logZ']
        self.log_z_e = self.dict['logZ_e']
        self.chisq = self.dict['rchisq']
        self.nullfrac = self.dict['NullFrac']
        self.nullfrac_e = self.dict['NullFrac_e']
        self.n95 = self.dict['Null95']
        self.n5 = self.dict['Null5']
        self.pval=self.dict['p-val_T']
        self.pvalL=self.dict['p-val_L']


def cell_hd(f,val,err=None):
        f.write("<th>{}</th>".format(val))



def cell(f,val,err=None):
    if isinstance(val,float):
        if err==None:
            f.write("<td>{:.2g}</td>".format(val))
        else:
            f.write("<td>{}</td>".format(ufloat(val,err)))
    else:
        f.write("<td>{}</td>".format(val))

def celllink(f,val,link):
    cell(f,"<a href='{}'>{}</a>".format(link,val))

with open("all.html","w") as html:
    html.write("<html>")
    html.write("<body>")

    html.write("<table class='pedtable'>")
    html.write("<tr>")
    cell_hd(html,"PSR")
    cell_hd(html,"Obs")
    cell_hd(html,"BestModel")
    cell_hd(html,"L")
    cell_hd(html,"LL")
    cell_hd(html,"N")
    cell_hd(html,"iG")
    cell_hd(html,"iGN")
    cell_hd(html,"NullFrac")
    cell_hd(html,"Best Chisq")
    cell_hd(html,"Best P-val")
    cell_hd(html,"L Chisq")
    cell_hd(html,"LL Chisq")
    cell_hd(html,"N Chisq")
    cell_hd(html,"iG Chisq")
    cell_hd(html,"iGN Chisq")
    cell_hd(html, "Npulse")
    cell_hd(html, "ZapFrac")
    cell_hd(html, "log")
    cell_hd(html, "bestplots")
    cell_hd(html, "histplots")
    cell_hd(html, "chisqplots")
    cell_hd(html, "cornerplots")
    cell_hd(html, "nestplots")
    cell_hd(html, "tags")
    html.write("</tr>")

    nullf=[]
    nullf_err=[]
    nullf_lims=[]

    i=0
    for psrdir in sorted(os.scandir(args.path), key=lambda e: e.name):
        psr=psrdir.name
        for obsdir in os.scandir(psrdir.path):
            if not obsdir.name.startswith("20"):
                continue
            obs=obsdir.name
            obslist=[]
            for modeldir in os.scandir(obsdir.path):
                if modeldir.is_dir():
                    model = modeldir.name
                    res = Result(modeldir.path,psr,obs,model)
                    obslist.append(res)
            obslist=np.array(obslist)
            if len(obslist) < 5:
                print("error",psr)
                html.write("<tr id='{}_{}'>".format(psr,obs.replace(":","_")))
                cell(html,psr)
                celllink(html, obs, "../singlepulse/?psr={}&utc={}&freq=1284".format(psr, obs))
                cell(html,"ERROR")
                celllink(html, "log", os.path.join(obsdir.path, "log"))
                for i in range(20):
                    cell(html,"--")
                html.write("<td><div class='tags'></div></td>")
                html.write("</tr>")
                continue

            logz = np.array([r.log_z for r in obslist])
            logz_e = np.array([r.log_z_e for r in obslist])
            nc = np.array([r.nc for r in obslist],dtype=int)

            # first do 2v1
            best2 = np.amax(logz[nc==2])
            best1 = np.amax(logz[nc==1])
            if best2 - best1 > 2:
                # 2 component models are better
                bestres = obslist[np.argmax(logz)]
                bestz = bestres.log_z
                odds = logz-bestz
                ngood = np.sum(odds > -2)
                if ngood == 1:
                    bestmodel = bestres.model
                else:
                    bestmodel = "2c"
            else:
                # No evidence for 2 component model
                bestres = obslist[nc==1][np.argmax(logz[nc==1])]
                bestz = bestres.log_z
                odds = logz[nc==1]-bestz
                ngood = np.sum(odds > -2)
                if ngood==1:
                    bestmodel=bestres.model
                else:
                    bestmodel="--"

            odds = logz - bestz
            ii=np.argsort([r.model for r in obslist])
            print(np.sort([r.model for r in obslist]))

            nf = bestres.nullfrac
            nfe=bestres.nullfrac_e
            html.write("<tr id='{}_{}'>".format(psr,obs.replace(":","_")))
            cell(html,psr)
            celllink(html,obs,"../singlepulse/?psr={}&utc={}&freq=1284".format(psr,obs))
            cell(html,bestmodel)
            for o in odds[ii]:
                cell(html,"{:.1f}".format(o))

            if nf-3*nfe < 0 and nf+3*nfe > 1.0:
                cell(html,"??")
            elif nf-3*nfe < 0:
                limnf = bestres.n95
                cell(html,"&lt; {:.2g}".format(limnf))
                nullf_lims.append(limnf)
            elif nf+3*nfe > 1.0:
                limnf = bestres.n5
                cell(html, "&gt; {:.2g}".format(limnf))
            else:
                cell(html,nf,nfe)
                nullf.append(nf)
                nullf_err.append(nfe)

            cell(html,bestres.chisq)
            cell(html,"{:.2g}/{:.2g}".format(bestres.pval,bestres.pvalL))
            for c in np.array([r.chisq for r in obslist])[ii]:
                cell(html, c)

            npls=0
            zap=0
            with open(os.path.join(obsdir.path,"log")) as f:
                for line in f:
                    if line.startswith(psr):
                        e=line.split()
                        npls  = e[2]
                        zap = e[-2]
                        break
            cell(html,npls)
            cell(html,zap)
            celllink(html,"log",os.path.join(obsdir.path,"log"))
            celllink(html,"plots",os.path.join(obsdir.path,"best.html"))

            with open(os.path.join(obsdir.path,"best.html"),'w') as f:
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname,"hist.png")))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname,"chisq.png")))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname,"corner.png")))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname,"nest.png")))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname,"data.png")))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname,"prof.png")))

            for p in ['hist','chisq','corner','nest']:
                celllink(html, p, os.path.join(obsdir.path, "{}.html".format(p)))
                with open(os.path.join(obsdir.path, "{}.html".format(p)), 'w') as f:
                    for r in obslist:
                        f.write("<div style='float:left'><p>{}</p><img src='{}'></div>".format(r.model,os.path.join(r.dirname, "{}.png".format(p))))

            html.write("<td><div class='tags'></div></td>")
            html.write("</tr>")
            print(psr,obs,bestmodel, odds,nf)

        i+=1
        if i > 100:
            continue



    html.write("</table>")
    html.write("</body>")
    html.write("</html>")


nullf_lims=np.array(nullf_lims)
nullf=np.array(nullf)
nullf_err=np.array(nullf_err)

plt.figure(figsize=(16,9))

x = np.arange(len(nullf)+len(nullf_lims))

i=np.argsort(nullf)
plt.errorbar(np.arange(len(nullf)),nullf[i],yerr=nullf_err[i],ls='None', marker='.')
i=np.argsort(nullf_lims)
plt.errorbar(np.arange(len(nullf_lims))+len(nullf),nullf_lims[i], yerr=nullf_lims[i],uplims=True, ls='None')
plt.savefig("nullf.png")
plt.close()


