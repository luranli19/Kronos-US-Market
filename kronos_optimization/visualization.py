"""Plot measured values only, with evaluation periods on every figure."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .stages import FILES

BLUE,TEAL,RED,GOLD = '#244c78','#008375','#cd583c','#ce9131'
LABEL = {'zero':'Random walk','original':'Original · GPU','spy_optimized':'SPY candidate',
         'us_general':'US general','historical_mean':'Historical mean','momentum':'Momentum',
         'paper':'Paper settings','pilot_cpu42':'Pilot · CPU'}
NAMES = ['zero','original','spy_optimized','us_general']
COLORS = ['#67768b',RED,TEAL,BLUE]


def charts(out):
    folder = out/'charts'
    folder.mkdir(exist_ok=True)
    read = lambda f: pd.read_csv(out/(f+'.csv'))
    plt.rcParams.update({'figure.figsize':(9,5),'axes.spines.right':False,'axes.spines.top':False,
        'axes.edgecolor':'#a5b1bd','text.color':'#162f49','axes.labelcolor':'#162f49',
        'axes.titleweight':'bold','font.size':11,'figure.dpi':145})

    def canvas(title,period='Development and calibration'):
        fig,ax = plt.subplots(layout='constrained')
        ax.set_title(title,loc='left',pad=11,fontsize=16)
        fig.suptitle('KRONOS    /    SPY DAILY     •     '+period.upper(),x=.015,ha='left',
                     color=TEAL,fontsize=10,fontweight='bold')
        ax.grid(axis='y',color='#e4ebef')
        ax.set_axisbelow(True)
        return fig,ax

    def save(fig,file):
        fig.savefig(folder/(file+'.png'),bbox_inches='tight')
        plt.close(fig)

    for k,title in [('sample_count','Sample count'),('lookback','Context length in sessions'),
                    ('temperature','Temperature'),('top_p','Nucleus probability')]:
        file = FILES.get(k,k+'_sensitivity')
        df = read(file)
        fig,ax = canvas(title+' and normalized loss')
        for split,color in zip(['development','calibration'],[BLUE,TEAL]):
            a = df[df.split==split].groupby(k).mean(numeric_only=True)
            ax.plot(a.index.astype(str),a.objective,'o-',label=split.title(),color=color)
        ax.axhline(1,color='#7a8897',ls='--',lw=1)
        ax.set(xlabel=title,ylabel='Loss relative to zero return')
        ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,-.15),ncol=2)
        if k=='sample_count':
            b = ax.twinx()
            b.plot(a.index.astype(str),a.seed_sd*10000,'s:',color=RED)
            b.set_ylabel('Calibration seed SD in bp · all horizons',color=RED)
        save(fig,file)

    def heat(frame,title,period,file,xlabel,ylabel,fmt='.3f'):
        fig,ax = canvas(title,period)
        ax.grid(False)
        im = ax.imshow(frame.values,aspect='auto',cmap='YlGnBu')
        ax.set_xticks(range(frame.shape[1]),frame.columns)
        ax.set_yticks(range(len(frame)),frame.index)
        ax.set(xlabel=xlabel,ylabel=ylabel)
        for (i,j),v in np.ndenumerate(frame.values):
            ax.text(j,i,format(v,fmt),ha='center',va='center',color='white' if im.norm(v)>.55 else '#11273f')
        save(fig,file)

    j = read('joint').query("split=='calibration'")
    heat(j.pivot_table(index='temperature',columns='top_p',values='objective'),
         'Joint normalized loss','Calibration','joint','Top-p','Temperature')
    m = read('model_comparison').query("split=='calibration'").groupby('model').mean(numeric_only=True)
    fig,ax = canvas('Checkpoint cost and loss','Calibration')
    for (name,row),color in zip(m.iterrows(),[BLUE,TEAL,RED]):
        ax.scatter(row.seconds,row.objective,s=130,label=name,color=color)
    ax.legend(frameon=False)
    ax.set(xlabel='Seconds for both splits and all seeds',ylabel='Normalized loss')
    save(fig,'model_comparison')
    t = read('optuna_trials').query("state=='COMPLETE'")
    fig,ax = canvas('TPE search history','Validation')
    ax.scatter(t.trial,t.objective,color=BLUE)
    ax.step(t.trial,t.objective.cummin(),where='post',color=RED,label='Best so far')
    ax.set(xlabel='Trial',ylabel='Normalized loss')
    ax.legend(frameon=False)
    save(fig,'history')
    keys = ['model','lookback','temperature','top_p','top_k']
    values = {}
    for k in keys:
        means = t.groupby(k).objective.transform('mean')
        values[k] = means.var()/t.objective.var() if t.objective.var()>0 else 0
    fig,ax = canvas('Descriptive parameter importance','Validation · correlated TPE trials')
    pd.Series(values).sort_values().plot.barh(ax=ax,color=TEAL)
    ax.set(xlabel='Share of trial loss variance between groups (univariate)',xlim=(0,1))
    save(fig,'importance')
    blocks = [b for b in t if b.startswith('block')]
    chosen = t.loc[[t[b].idxmin() for b in blocks],keys+['trial']].copy()
    chosen.index = blocks
    chosen.to_csv(out/'block_winners.csv')
    fig,ax = canvas('Best trial parameters by chronological third','Validation')
    ax.axis('off')
    tab = ax.table(cellText=chosen.values,rowLabels=blocks,colLabels=chosen.columns,loc='center',cellLoc='center')
    tab.scale(1,2.3)
    for (r,k),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#d5eae9' if r==0 else '#edf3f7')
    save(fig,'stability')
    period = 'Retrospective holdout'
    a = read('holdout_metrics').query("sample=='all'")
    fig,ax = canvas('Forecast error by trading horizon',period)
    for k,color in zip(NAMES,COLORS):
        df = a[a.method==k]
        ax.plot(df.h,100*df.rmse,label=LABEL[k],color=color,marker='.')
    ax.set(xlabel='Trading sessions',ylabel='Return RMSE (%)')
    ax.legend(frameon=False)
    save(fig,'horizons')
    r = read('regime_metrics')
    heat(r.pivot_table(index='regime',columns='method',values='objective')[NAMES].rename(columns=LABEL),
         'Normalized loss across market regimes',period,'regimes','Method','Regime')
    fig,ax = canvas('Loss against a random walk',period)
    df = a.groupby('method').objective.mean().sort_values()
    ax.barh([LABEL[k] for k in df.index],df,color=[TEAL if k in NAMES[2:] else BLUE for k in df.index])
    ax.axvline(1,color=RED,ls='--')
    ax.set_xlabel('Normalized loss · lower is better')
    save(fig,'benchmarks')
    f = read('spy_forecast')
    fig,ax = canvas('SPY cumulative return from '+f.origin.iloc[0],'Forward forecast · unscored')
    for k,color in zip(NAMES[1:],COLORS[1:]):
        ax.plot(f.session.str[5:],100*f[k+'_return'],marker='.',color=color,label=LABEL[k])
    ax.tick_params(axis='x',rotation=45)
    ax.set(ylabel='Total return (%)',xlabel='NYSE session (month-day)')
    ax.legend(frameon=False)
    save(fig,'forecast')
