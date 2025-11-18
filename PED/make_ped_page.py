#!/usr/bin/env python

import argparse
import numpy as np
import matplotlib
import pandas

if __name__ == "__main__":
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os, sys
from uncertainties import ufloat

import re



parser = argparse.ArgumentParser("Make TPA PED visualisations")
parser.add_argument("path")
args = parser.parse_args()


class Result:
    def __init__(self, dir, psr, obs, model):
        self.psr = psr
        self.obs = obs
        self.dir = dir
        self.model = model
        self.dirname = model

        mm = model.split("-")
        self.nc = len(mm)

        goodness = 0
        modelarr = []
        for model in mm:
            if model == "ConvolvedDelta":
                modelarr.append("&delta;")
                goodness += 1
            elif model == "LogNormal":
                modelarr.append("LN")
                goodness += 2
            elif model == "Normal":
                modelarr.append("Nm")
                goodness += 4
            elif model == "PowerLaw":
                modelarr.append("PL")
                goodness += 3
            elif model == "iG":
                modelarr.append("iG")
                goodness += 5
            elif model == "NN_LogNormal":
                modelarr.append("NN-LN")
                goodness += 6
                raise Exception("Don't want this one!")
            else:
                modelarr.append(model)
        self.model = "+".join(modelarr)

        self.goodness = goodness * 10 ** self.nc

        resfile = os.path.join(dir, "result.txt")
        self.resfile=resfile
        with open(resfile) as f:
            l = f.readline()
            keys = l.split()[1:]
            vals = np.loadtxt(f, dtype=float)
        self.keys = keys
        self.vals = vals
        self.dict = dict(zip(keys, vals))
        self.log_z = self.dict['logZ']
        self.log_z_e = self.dict['logZ_e']
        self.chisq = self.dict['rchisq']
        if 'NullFr' in self.dict:
            self.nullfrac = self.dict['NullFr']
            self.nullfrac_e = self.dict['NullFr_e']
            self.n95 = self.dict['Null95']
            self.n5 = self.dict['Null5']
        else:
            self.nullfrac = 0
            self.nullfrac_e = 0
            self.n95 = 0
            self.n5 = 0
        self.pval = self.dict['p-val_T']
        self.pvalL = self.dict['p-val_L']

        self.ngood = int(self.dict['ngood'])
        self.nzap = int(self.dict['nzap'])
        self.int3s = self.dict['int3s']
        self.act3s = int(self.dict['act3s'])
        if self.model=="&delta;":
            if self.int3s < 0.01:
                self.int3s=0.0
            elif self.int3s > 0.99:
                self.int3s=1.0

        if 'efac' in self.dict:
            self.efac=self.dict['efac']
            self.has_efac=True
        else:
            self.efac=1.0
            self.has_efac=False

def cell_hd(f, val, err=None):
    f.write("<th>{}</th>".format(val))


def cell(f, val, err=None):
    if isinstance(val, float):
        if err == None:
            f.write("<td>{:.2g}</td>".format(val))
        else:
            f.write("<td>{}</td>".format(ufloat(val, err)))
    else:
        f.write("<td>{}</td>".format(val))


def celllink(f, val, link):
    cell(f, "<a href='{}'>{}</a>".format(link, val))

def texcell(f,val,err=None):
    if isinstance(val, float):
        if err == None:
            f.write("&${:#.2g}$\t".format(val))
        else:
            f.write("& ${:uS}$\t".format(ufloat(val, err)))
    else:
        f.write("& {}\t".format(val))

sbs = pandas.read_csv("sbs.csv",encoding='utf-8')

int3s=[]
act3s_frac=[]

model_by_pref = {}
model_by_best = {}
model_by_good = {}

psrs_need_normal=[]
psrs_need_powerlaw=[]
psrs_need_lognormal=[]

nullcmp={}
for a in ["Y","N","--"]:
    for b in [True, False]:
        nullcmp[(a,b)]=0

superwide_list = np.loadtxt("superwide_rms",usecols=(0),dtype=str)

with open("all.html", "w") as html, open("table.tex","w") as tex:
    html.write("<html>")
    html.write("<body>")

    html.write("<table class='pedtable'>")
    html.write("<tr>")
    cell_hd(html, "i")
    cell_hd(html, "PSR")
    cell_hd(html, "Obs")
    cell_hd(html, "BestModel")
    cell_hd(html, "Preferred?")
    cell_hd(html, "Need")
    cell_hd(html, "HTRU")
    cell_hd(html, "Nc<sub>min</sub>")
    cell_hd(html, "N<sub>model</sub>")
    #    cell_hd(html,"L")
    #    cell_hd(html,"LL")
    #    cell_hd(html,"N")
    #    cell_hd(html,"iG")
    #    cell_hd(html,"iGN")
    cell_hd(html, "NullFrac<sub>b</sub>")
    cell_hd(html, "NullFrac<sub>p</sub>")
    cell_hd(html, "HTRU")
    cell_hd(html, "&chi;<sup>2</sup><sub>b</sub>")
    cell_hd(html, "&chi;<sup>2</sup><sub>p</sub>")
    #    cell_hd(html,"Best P-val")
    #    cell_hd(html,"L Chisq")
    #    cell_hd(html,"LL Chisq")
    #    cell_hd(html,"N Chisq")
    #    cell_hd(html,"iG Chisq")
    #    cell_hd(html,"iGN Chisq")
    cell_hd(html, "Npulse")
    cell_hd(html, "Nzap")
    cell_hd(html, "act3s")
    cell_hd(html, "int3s")
    cell_hd(html, "log")
    cell_hd(html, "best")
    cell_hd(html, "histplots")
    cell_hd(html, "chisqplots")
    cell_hd(html, "cornerplots")
    cell_hd(html, "tags")
    html.write("</tr>")

    nullf = []
    nullf_err = []
    nullf_lims = []
    ffffff = open("ffffff","w")
    obs_counter: int = 0
    for psrdir in sorted(os.scandir(args.path), key=lambda e: e.name):
        psr = psrdir.name
        if not psrdir.name.startswith("J"):
            continue
        for obsdir in os.scandir(psrdir.path):
            if not obsdir.name.startswith("20"):
                continue

            obs_counter += 1
            obs = obsdir.name
            obslist = []
            for modeldir in os.scandir(obsdir.path):
                if modeldir.is_dir():
                    model = modeldir.name
                    try:
                        res = Result(modeldir.path, psr, obs, model)
                    except:
                        continue
                    obslist.append(res)
            obslist = np.array(obslist)
            if len(obslist) < 2:
                print("error", psr)
                html.write("<tr id='{}_{}'>".format(psr, obs.replace(":", "_")))
                cell(html, "{}".format(obs_counter))
                cell(html, psr)
                celllink(html, obs, "../singlepulse/?psr={}&utc={}&freq=1284".format(psr, obs))
                cell(html, "ERROR")
                celllink(html, "log", os.path.join(obsdir.path, "log"))
                for i in range(20):
                    cell(html, "--")
                html.write("<td><div class='tags'></div></td>")
                html.write("</tr>")
                continue

            logz = np.array([r.log_z for r in obslist])
            logz_e = np.array([r.log_z_e for r in obslist])
            nc = np.array([r.nc for r in obslist], dtype=int)

            # first do 2v1
            #            if np.sum(nc==2) > 0:
            #                best2 = np.amax(logz[nc==2])
            #            else:
            #                best2=-np.inf
            #            best1 = np.amax(logz[nc==1])
            #            if best2 - best1 > 2:
            #                # 2 component models are better
            #                bestres = obslist[np.argmax(logz)]
            #                bestz = bestres.log_z
            #                odds = logz-bestz
            #                ngood = np.sum(odds > -2)
            #                bestmodel = bestres.model
            #
            #                #if ngood == 1:
            #                #    bestmodel = bestres.model
            #                #else:
            #                #    bestmodel = "2c"
            #            else:
            #                # No evidence for 2 component model
            #                bestres = obslist[nc==1][np.argmax(logz[nc==1])]
            #                bestz = bestres.log_z
            #                odds = logz[nc==1]-bestz
            #                ngood = np.sum(odds > -2)
            #                bestmodel=bestres.model
            #                #if ngood==1:
            #                #    bestmodel=bestres.model
            #                #else:
            #                #    bestmodel="--"

            bestres = obslist[np.argmax(logz)]
            bestz = bestres.log_z
            bestmodel = bestres.model

            odds = logz - bestz
            ii = np.argsort([r.model for r in obslist])
            #print(np.sort([r.model for r in obslist]))

            html.write("<tr id='{}_{}'>".format(psr, obs.replace(":", "_")))
            cell(html, "{}".format(obs_counter))

            psr_tex=psr.replace("-","$-$").replace("+","$+$")
            flags=[]
            if bestres.has_efac:
                flags.append("e")

            if "{}/{}".format(psr,obs) in superwide_list:
                flags.append("W")

            if len(flags) > 0:
                tex_flags=r"$^\mathrm{"+(",".join(flags))+"}$"
                html_flags=r"<sup>"+(",".join(flags))+"</sup>"
            else:
                tex_flags=""
                html_flags=""


            cell(html, "{}{}".format(psr,html_flags))
            tex.write("{}{}".format(psr_tex,tex_flags))
            celllink(html, obs, "../singlepulse/?psr={}&utc={}&freq=1284".format(psr, obs))
            texcell(tex,obs)
            idx = np.argsort(odds)
            bests = []
            rbests=[]
            bb = obslist[odds > -1.5]
            ipref = np.argmin([res.goodness for res in bb])
            pref = bb[ipref]
            pref_model = pref.model
            isdelta=pref_model=="&delta;"

            if not pref_model in model_by_pref:
                model_by_pref[pref_model] = list()
            model_by_pref[pref_model].append(psr)
            if not bestmodel in model_by_best:
                model_by_best[bestmodel] = list()
            model_by_best[bestmodel].append(psr)

            others = []
            minc = 99
            ncs = set()
            needs_normal=True
            needs_lognormal=True
            needs_powerlaw=True
            for res, o in zip(obslist[idx][::-1], odds[idx][::-1]):
                if o > -1.5:
                    if res.nc == 1:
                        bests.append("<span style='font-weight:bold;'>" + res.model + "</span>")
                        rbests.append(res.model)
                    else:
                        bests.append(res.model)
                        rbests.append(res.model)
                    if not isdelta:
                        if not res.model in model_by_good:
                            model_by_good[res.model] = list()
                        model_by_good[res.model].append(psr)
                    if not "Nm" in res.model:
                        needs_normal=False
                    if not "LN" in res.model:
                        needs_lognormal=False
                    if not "PL" in res.model:
                        needs_powerlaw=False
                    minc = min(minc, res.nc)
                    ncs.add("{}".format(res.nc))
                elif o > -2.5:
                    others.append("<span style='color:gray'>" + res.model + "</span>")
                # else:
                # others.append("<span style='color:red'>" + res.model + "</span>")
            others = ", ".join(others)
            bests = ", ".join(bests)
            rbests = ", ".join(rbests)
            rbests = rbests.replace("&delta;",r"$\delta$")

            oo = ", ".join([bests, others])

            cell(html, "<span style='font-size:small;'>" + oo + "</span>")
            #texcell(tex,rbests)
            texcell(tex,bestres.model.replace("&delta;",r"$\delta$"))

            celllink(html, pref_model, os.path.join(obsdir.path, "pref.html"))

            needs=""
            if needs_normal:
                needs+="!Nm"
            if needs_lognormal:
                needs+="!LN"
            if needs_powerlaw:
                needs+="!PL"
            cell(html,needs)

            sbs_class=""
            try:
                sbs_class = sbs[sbs.Name==psr]['class'].values[0]
            except IndexError:
                pass

            cell(html,sbs_class)
            texcell(tex,sbs_class)

            cell(html, minc)
            texcell(tex,"/".join(sorted(list(ncs))))
            cell(html, len(obslist))
            needsstr=""
            if needs_normal:
                psrs_need_normal.append(psr)
                needsstr+="N"
            else:
                needsstr += r"\phantom{N}"
            if needs_lognormal:
                psrs_need_lognormal.append(psr)
                needsstr += "L"
            else:
                needsstr += r"\phantom{L}"
            if needs_powerlaw:
                psrs_need_powerlaw.append(psr)
                needsstr += "P"
            else:
                needsstr += r"\phantom{P}"
            texcell(tex,needsstr)
            # for o in odds[ii]:
            #    cell(html,"{:.1f}".format(o))

            def writenf(res,dotex=False):
                nf = res.nullfrac
                nfe = res.nullfrac_e
                if nf - 2.0 * nfe < 0 and nf + 2.0 * nfe > 1.0:
                    cell(html, "??")
                    if dotex:
                        texcell(tex,"---")
                    return False
                elif nf - 2.0 * nfe < 0:
                    limnf = res.n95
                    cell(html, "&lt; {:.2g}".format(limnf))
                    if dotex:
                        texcell(tex,"$<{:.2g}$".format(limnf))
                    nullf_lims.append(limnf)
                    return False
                elif nf + 2.0 * nfe > 1.0:
                    limnf = res.n5
                    cell(html, "&gt; {:.2g}".format(limnf))
                    if dotex:
                        texcell(tex,"$>{:.2g}$".format(limnf))
                    return True
                else:
                    cell(html, nf, nfe)
                    if dotex:
                        texcell(tex,nf,nfe)
                    nullf.append(nf)
                    nullf_err.append(nfe)
                    return True


            sbs_null = ""
            try:
                sbs_null = sbs[sbs.Name == psr]['null'].values[0]
            except IndexError:
                pass



            cell(html, sbs_null)
            texcell(tex,sbs_null)

            has_null = writenf(bestres,dotex=True)
            writenf(pref)

            if not sbs_null=="":
                nullcmp[(sbs_null,has_null)]+=1
                if sbs_null=="N" and has_null:
                    print(psr,sbs[sbs.Name==psr]['Np'].values[0],bestres.ngood)




            if bestres.chisq > 2.5:
                ffffff.write("{} {}\n".format(obsdir.path,bestres.chisq))
            cell(html, "{:4.2f}".format(bestres.chisq))
            cell(html, "{:4.2f}".format(pref.chisq))
            # cell(html,"{:.2g}/{:.2g}".format(bestres.pval,bestres.pvalL))
            # for c in np.array([r.chisq for r in obslist])[ii]:
            #    cell(html, c)

            # with open(os.path.join(obsdir.path,"run.log")) as f:
            #    for line in f:
            #        if line.startswith(psr):
            #            e=line.split()
            #            npls  = e[2]
            #            zap = e[-2]
            #            break
            cell(html, bestres.ngood)
            cell(html, bestres.nzap)

            texcell(tex,bestres.ngood+bestres.nzap)
            texcell(tex,bestres.nzap)
            int3s.append(bestres.int3s)
            act3s_frac.append(bestres.act3s/bestres.ngood)



            cell(html, bestres.act3s)
            cell(html, bestres.int3s)

            texcell(tex,bestres.act3s)
            if bestres.int3s == 0.0:
                texcell(tex,"---")
            else:
                texcell(tex,bestres.int3s)
            if bestres.int3s < 0.05:
                pass
                #print(psr,bestres.model,bestres.int3s)

            celllink(html, "log", os.path.join(obsdir.path, "run.log"))
            celllink(html, "best", os.path.join(obsdir.path, "best.html"))
            with open(os.path.join(obsdir.path, "best.html"), 'w') as f:
                f.write(
                    "<p>{} <span style='font-size:small;'> &chi;: {:.2f}</span> best|<a href='pref.html'>pref</a></p>".format(
                        bestres.model, bestres.chisq))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname, "hist.png")))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname, "chisq.png")))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname, "corner.png")))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname, "data.png")))
                f.write("<img src='{}'>".format(os.path.join(bestres.dirname, "prof.png")))

            with open(os.path.join(obsdir.path, "pref.html"), 'w') as f:
                f.write(
                    "<p>{} <span style='font-size:small;'> &chi;: {:.2f}</span> <a href='best.html'>best</a>|pref</p>".format(
                        pref.model,
                        pref.chisq))
                f.write("<img src='{}'>".format(os.path.join(pref.dirname, "hist.png")))
                f.write("<img src='{}'>".format(os.path.join(pref.dirname, "chisq.png")))
                f.write("<img src='{}'>".format(os.path.join(pref.dirname, "corner.png")))
                f.write("<img src='{}'>".format(os.path.join(pref.dirname, "data.png")))
                f.write("<img src='{}'>".format(os.path.join(pref.dirname, "prof.png")))

            for p in ['hist', 'chisq', 'corner']:
                celllink(html, p, os.path.join(obsdir.path, "{}.html".format(p)))
                with open(os.path.join(obsdir.path, "{}.html".format(p)), 'w') as f:
                    for r, o in zip(obslist[idx][::-1], odds[idx][::-1]):
                        f.write(
                            "<div style='float:left'><p>{} <span style='font-size:small;'>lnZ: {:.1f} &chi;: {:.2f}</span></p><img src='{}'></div>".format(
                                r.model, o, r.chisq, os.path.join(r.dirname, "{}.png".format(p))))

            html.write("<td><div class='tags'></div></td>")
            html.write("</tr>")
            tex.write(r"\\ %")
            if has_null:
                tex.write("fNULL")
            tex.write("\n")
            #print(psr, obs, bestmodel, odds)
        if obs_counter > 100:
            pass

    html.write("</table>")
    html.write("</body>")
    html.write("</html>")
total=obs_counter
nullf_lims = np.array(nullf_lims)
nullf = np.array(nullf)
nullf_err = np.array(nullf_err)

int3s = np.array(int3s)
act3s_frac = np.array(act3s_frac)

plt.figure(figsize=(16, 9))

x = np.arange(len(nullf) + len(nullf_lims))

#i = np.argsort(nullf)
#plt.errorbar(np.arange(len(nullf)), nullf[i], yerr=nullf_err[i], ls='None', marker='.')
#i = np.argsort(nullf_lims)
#plt.errorbar(np.arange(len(nullf_lims)) + len(nullf), nullf_lims[i], yerr=nullf_lims[i], uplims=True, ls='None')


np.savez("null.npz",nullf=nullf,nullf_lims=nullf_lims)




plt.figure()
plt.hist(act3s_frac,bins=np.linspace(0,1,21,endpoint=True))
plt.savefig("act3s.pdf")
plt.close()

plt.figure()
plt.hist(int3s,bins=np.linspace(0,1,21,endpoint=True))
plt.savefig("int3s.pdf")
plt.close()






table_preamble=r"""    \begin{tabular}{llllllllllll}
    \hline
    PSR & 
    Observation & 
    Best Model & 
    SBS &
    $n_c$&
    Req'd &
    SBS Null &
    $f_\textrm{null}$ &
    $N_\textrm{pulse}$ &
    $N_\textrm{zap}$ &
    $N_{3\sigma}$ &
    $f_\mathrm{i3}$\\
    \hline
    """

with open("table_hd.tex","w") as out, open("table.tex") as iii:
    out.write(table_preamble)
    i=0
    for line in iii:
        if i >= 50:
            break
        out.write(line)
        i+=1
    out.write(r"   \hline \end{tabular}")
    out.write("\n")

with open("table_null.tex","w") as out, open("table.tex") as iii:
    out.write(table_preamble)
    i=0
    for line in iii:
        if i >= 60:
            out.write(r"   \hline \end{tabular}\end{table*}")
            out.write("\n")
            out.write(r""" \begin{table*} \centering \contcaption{} """)
            out.write(table_preamble)
            i = 0
        if "fNULL" in line:
            out.write(line)
            i+=1
    out.write(r"   \hline \end{tabular}")
    out.write("\n")

with open("table_split.tex","w") as out, open("table.tex") as iii:
    out.write(table_preamble)
    i=0
    for line in iii:
        if i >= 60:
            out.write(r"   \hline \end{tabular}\end{table*}")
            out.write("\n")
            out.write(r""" \begin{table*} \centering \contcaption{} """)
            out.write(table_preamble)
            i=0
        out.write(line)
        i+=1
    out.write(r"   \hline \end{tabular}")
    out.write("\n")

print("INT3s > 0.95",np.sum(int3s>0.95))
print("ACT3s > 0.95",np.sum(act3s_frac>0.95))


print("\n\nPref")
for m in model_by_pref:
    print("{:>9s} {:>4d} {:>8.1f}%".format(m,len(model_by_pref[m]),100*len(model_by_pref[m])/total))


print("\n\nGood")
for m in model_by_good:
    print("{:>9s} {:>4d} {:>8.1f}%".format(m, len(model_by_good[m]), 100 * len(model_by_good[m]) / total))


print("\n\nNeeds:")
print("{:>9s} {:>4d} {:>8.1f}%".format("LN", len(psrs_need_lognormal), 100 * len(psrs_need_lognormal) / total))
print("{:>9s} {:>4d} {:>8.1f}%".format("Nm", len(psrs_need_normal), 100 * len(psrs_need_normal) / total))
print("{:>9s} {:>4d} {:>8.1f}%".format("PL", len(psrs_need_powerlaw), 100 * len(psrs_need_powerlaw) / total))


print("")
print("")
print(nullcmp)

print("")
print("TOTAL:",total)
print("")

ffffff.close()
