"""Local sensitivity ranking used in the thesis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

C={'mobile':'#C2693C','fixed':'#147D92','neutral':'#54637A','green':'#32765F'}
LABELS={'h2_rate':'H2 transfer rate + off-site cycle','supply_cycle':'Off-site trailer cycle',
        'safety_diameter':'H2 safety diameter','h2_phase_scale':'H2 connection/purge time',
        'handling_shift':'Ground-handling time','fixed_power':'Fixed charger power',
        'fixed_charger_gates':'Fixed charger gates','mobile_power':'Mobile charger + depot power',
        'mobile_capacity':'Mobile charger battery','mobile_chargers':'Mobile chargers','growth_h2_share':'H2 share of added flights',
        'h2_tractors':'H2 tractors','trailers':'H2 trailers','saf_trucks':'SAF trucks',
        'gate_buffer':'Gate buffer','safety_buffer':'Safety buffer','planning_window':'Planning window'}

STYLE = {'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':'#233449','text.color':'#233449',
    'axes.edgecolor':'#B5BEC7','xtick.color':'#54637A','ytick.color':'#54637A',
    'axes.titlesize':12,'axes.titleweight':'bold','savefig.facecolor':'white','figure.facecolor':'white'}


def _draw(ranking, output, metric='all_delay_regular',rows=14):
    """Change in mean delay at the lowest and highest tested value of each input."""
    fig,axes=plt.subplots(1,2,figsize=(12,7),layout='constrained')
    for ax,mode in zip(axes,('mobile','fixed')):
        part=ranking[(ranking['mode']==mode)&(ranking.metric==metric)].sort_values('swing',ascending=False).head(rows)
        for i,r in enumerate(part.itertuples()):
            for end,offset,colour in (('low',-.17,C['neutral']),('high',.17,C[mode])):
                change,lo,hi=getattr(r,end+'_change'),getattr(r,end+'_ci_low'),getattr(r,end+'_ci_high')
                ax.barh(i+offset,change,.32,color=colour,label=('Lowest tested value' if end=='low' else 'Highest tested value') if i==0 else None)
                ax.errorbar(change,i+offset,xerr=[[change-lo],[hi-change]],color='#233449',lw=.8,capsize=2)
        label=lambda r: (LABELS.get(r.factor) or r.factor.replace('weight_','weight: ').replace('_',' '))+f' ({r.low_value:g} to {r.high_value:g})'
        ax.set(yticks=range(len(part)),yticklabels=[label(r) for r in part.itertuples()],
               xlabel='Change in mean departure delay vs reference (min)',title=mode.title()+' infrastructure')
        ax.axvline(0,color='#54637A',lw=.8)
        ax.grid(axis='x',alpha=.15)
        ax.invert_yaxis()
        ax.legend(frameon=False,fontsize=9,loc='lower right')
    fig.savefig(output, dpi=210, bbox_inches='tight')
    plt.close(fig)

def render_ranking(study, output):
    """Read the paired sweep results and save the thesis ranking figure."""
    output.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(STYLE):
        _draw(pd.read_csv(study / "tables/sensitivity_ranking.csv"),
              output / "06_sensitivity_ranking.png")
