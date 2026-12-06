"""Render the three aircraft-profile and resource figures from a completed study."""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from sensitivity_tools.reference_diagnostics import DAYS, rows as aircraft_rows


def profile_means(raw_directory):
    for suffix in DAYS:
        for fleet in ('baseline', 'high'):
            for concept in ('mobile', 'fixed'):
                case = f'{fleet}_{concept}{suffix}'
                estimates = defaultdict(list)
                archives = sorted((raw_directory / case).glob('seed*.zip'))
                if not archives:
                    raise FileNotFoundError(f'Missing reference replications for {case}')
                for path in archives:
                    per_seed = defaultdict(list)
                    with ZipFile(path) as archive:
                        for record in aircraft_rows(archive, 'aircraft_results'):
                            if record['completed'] != 'True':
                                continue
                            delay = float(record['departure_delay_min'])
                            if delay >= 180:
                                continue
                            technology = record['aircraft_type']
                            model = record['aircraft_model']
                            if model.startswith('Heart'):
                                mission = 'hybrid' if technology == 'Hybrid-electric' else 'electric'
                                model = f'Heart ES-36, {mission} mission'
                            per_seed['Model', model].append(delay)
                            per_seed['Technology', technology].append(delay)
                    for group, values in per_seed.items():
                        estimates[group].append(statistics.mean(values))
                for (level, profile), means in estimates.items():
                    yield case, level, profile, statistics.mean(means), len(means)


def model_figure(frame, fig):
    cases = ['baseline_mobile','baseline_fixed','high_mobile','high_fixed']
    models = frame[(frame.level == 'Model') & frame.case.isin(cases)].pivot(
        index='profile', columns='case', values='mean')[cases]
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def chart(name,labels,xdata,xlabel,xticks,side_labels):
        f,axs=plt.subplots(1,2,figsize=(8.6,max(3.4,len(labels)*.43+1.2)),sharey=True)
        colors=['#166683','#ac5521']
        for k,ax in enumerate(axs):
            for j in range(2):
                x=xdata[:,k*2+j]
                y=np.arange(len(labels))+(j-.5)*.30
                ax.scatter(x,y,color=colors[j],marker=['o','D'][j],s=26,zorder=3)
            ax.set(yticks=np.arange(len(labels)),yticklabels=labels,xticks=xticks,xlabel=xlabel,title=side_labels[k])
            ax.grid(axis='x',alpha=.22);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0)
            ax.set_xlim(-xticks[-1]*.02,xticks[-1]*1.03)
        axs[0].invert_yaxis()
        f.legend(handles=[Line2D([],[],color=c,linestyle='',marker=m,label=l) for c,m,l in zip(colors,['o','D'],['Mobile concept','Fixed concept'])],loc='lower center',ncol=2,frameon=False)
        f.tight_layout(rect=(0,.09,1,1));f.savefig(fig/name,bbox_inches='tight');plt.close(f)
    chart('reference_aircraft_profiles.pdf',models.index.to_list(),models.values,'Regular departure delay (min)',[0,10,20,30,40],['Baseline fleet','Intensive fleet'])


def technology_figure(source, out):
    types=[('Conventional','SAF',[0,5,10,15,20]),('Hydrogen','Hydrogen',[0,10,20,30,40,50]),('Electric','Battery-electric',[0,.2,.4,.6,.8])]
    days=[('_11mar','11\nMar'),('_13may','13\nMay'),('_09jul','9\nJul'),('_11jul','11\nJul'),('','11\nSep'),('_18sep','18\nSep')]
    with source.open() as f:
        data={(r['case'],r['profile']):r for r in csv.DictReader(f) if r['level']=='Technology'}
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#263642','xtick.color':'#33454e','ytick.color':'#33454e','axes.edgecolor':'#75838c'})
    fig,axs=plt.subplots(2,3,figsize=(9.1,5.5),sharey='col')
    fig.subplots_adjust(top=.86,bottom=.145,left=.135,right=.99,wspace=.26,hspace=.44)
    colors=['#166683','#ad5624']
    used=[]
    for i,(fleet,display) in enumerate([('baseline','Baseline fleet'),('high','Intensive fleet')]):
        for j,(tech,name,ticks) in enumerate(types):
            ax=axs[i,j]
            if i==0:ax.set_title(name,fontsize=13,weight='semibold',pad=10,color='#203845')
            if j==0:ax.set_ylabel(display,fontsize=11,weight='semibold',labelpad=9)
            for k,concept in enumerate(['mobile','fixed']):
                rows=[data[(fleet+'_'+concept+suffix,tech)] for suffix,_ in days]
                vals=[float(r['mean']) for r in rows]
                used+=vals
                ax.bar([d+(k-.5)*.38 for d in range(6)],vals,width=.35,color=colors[k],zorder=2)
            ax.set_ylim(0,ticks[-1]*1.055);ax.set_yticks(ticks)
            ax.set_xticks(range(6),[v for _,v in days],fontsize=9)
            ax.tick_params(axis='both',length=0,pad=4)
            ax.grid(axis='y',color='#dbe1e3',linewidth=.7,zorder=0)
    assert len(used)==72
    fig.text(.013,.52,'Mean regular departure delay (min)',va='center',rotation=90,fontsize=11)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['Mobile servicing','Fixed servicing'])],loc='lower center',bbox_to_anchor=(.50,.002),ncol=2,frameon=False)
    fig.text(.135,.965,'Vertical scales differ by aircraft type.',fontsize=9,color='#465b68')
    fig.savefig(out)
    plt.close(fig)


def utilisation_figure(root, figures):
    with (root/"resource_utilisation.csv").open(encoding="utf-8-sig") as f:
        resources = {(r["fleet"],r["concept"],r["resource"]):float(r["utilization_pct"])
                     for r in csv.DictReader(f) if r["day"]=="11 Sep"}
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False})
    fig, axes = plt.subplots(1,2,figsize=(8.55,3.15),sharex=True)
    for ax,concept,labels,names in zip(axes,["Mobile","Fixed"],
        [["hydrogen","saf","electric"],["saf","RH1 reservation","Charging port A1","Charging port A3"]],
        [["Hydrogen tractor","SAF tractor","Mobile charger"],
         ["SAF tractor","RH1 reservation","A1 charging port","A3 charging port"]]):
        for idx,(fleet,color) in enumerate([("Baseline","#236480"),("Intensive","#b05a2d")]):
            y = [i+(idx-.5)*.32 for i in range(len(labels))]
            x = [resources[(fleet,concept,k)] for k in labels]
            ax.barh(y,x,.29,color=color,label=fleet)
            for xx,yy in zip(x,y): ax.text(xx+.9,yy,f"{xx:.1f}",va="center",fontsize=8)
        ax.set(ylabel=None,yticks=range(len(names)),yticklabels=names,xlim=(0,100),
               xticks=[0,25,50,75,100],xlabel="Share of 09:00–21:00 window (%)",title=concept+" concept")
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.17)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y",length=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.subplots_adjust(left=.14,right=.99,bottom=.27,top=.88,wspace=.67)
    for ext in ("pdf","png"):
        fig.savefig(figures/("reference_resource_utilisation."+ext),dpi=220,bbox_inches="tight")
    plt.close(fig)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    study = parser.parse_args().study
    tables = study / 'reference_diagnostics'
    figures = study / 'paper_figures'
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    profiles = pd.DataFrame(profile_means(study/'main/raw_runs'),
                            columns=['case','level','profile','mean','n'])
    source = tables/'profile_delays.csv'
    profiles.to_csv(source, index=False)
    model_figure(profiles, figures)
    technology_figure(source, figures/'reference_delay_by_aircraft_type.pdf')
    utilisation_figure(tables, figures)
