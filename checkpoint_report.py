"""Report matched retrospective replays only after all three configurations freeze."""
import json
import numpy as np
import pandas as pd
import yaml
from kronos_optimization.engine import market, HOME, write
from kronos_optimization.evaluation import disjoint
from kronos_optimization.stages import actual, metrics, loss, log


def evaluate(engine,root,winners,idx):
    freeze = json.loads((root/'frozen.json').read_text())
    plan = json.loads((root/'protocol.json').read_text())
    assert freeze['configs']==winners
    deployed = yaml.safe_load((HOME/'configs/kronos_spy_optimized.yaml').read_text())['parameters']
    settings = dict(winners, current_spy=deployed)
    y,quote = actual('SPY',idx)
    fs = {'zero':np.zeros_like(y)[None]}
    for label,p in settings.items():
        fs[label] = np.stack([engine.predict('SPY',idx,p,s) for s in plan['seeds']])
        log(root,f'Exploratory replay complete for {label}')
    dates = market('SPY')[0].index[idx]
    np.savez_compressed(root/'replay.npz',dates=dates.values,actual=y,**fs)
    rows = []
    h = plan['horizons']
    for name,f in fs.items():
        m = metrics(y,quote,f,h).assign(model=name)
        m['disjoint_n'] = [disjoint(idx,j).sum() for j in m.h]
        m['disjoint_loss'] = [loss(y[mask],f[:,mask])[j-1] for j in m.h
                              for mask in [disjoint(idx,j)]]
        rows.append(m)
    replay = pd.concat(rows)
    replay.to_csv(root/'exploratory.csv',index=False)
    trials = pd.read_csv(root/'trials.csv')
    finalists = pd.read_csv(root/'confirmation.csv')
    summary = []
    for name in fs:
        scores = replay[(replay.model==name)&replay.h.isin(h)]
        row = dict(model=name,replay=scores.objective.iloc[0],disjoint=scores.disjoint_loss.mean())
        if name in winners:
            group = trials[trials.model==name]
            best = finalists[finalists.model==name].sort_values('objective').iloc[0]
            row.update(winners[name],trial=int(best.trial),confirmation=best.objective,
                       screen_median=group.objective.median(),screen_best=group.objective.min(),
                       screen_seconds=group.seconds.sum())
        summary.append(row)
    report = pd.DataFrame(summary)
    report.to_csv(root/'summary.csv',index=False)
    print(report.to_string(index=False))
    chart(root,report,trials,replay)
    log(root,'Comparison complete. No changes to the prediction defaults.')


def chart(root,report,trials,replay):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#13776e','#d38424','#345680']
    fig,(left,right) = plt.subplots(1,2,figsize=(12,5),layout='constrained')
    fig.suptitle('SPY   /   Independent checkpoint searches',fontsize=17,fontweight='bold')
    for i,(name,color) in enumerate(zip(trials.model.unique(),colors)):
        a = trials[trials.model==name]
        left.scatter(a.trial+1,a.objective,color=color,s=13,alpha=.32)
        left.plot(a.trial+1,a.objective.cummin(),lw=2,color=color,label=name)
        b = replay[replay.model==name]
        right.plot(b.h,b.normalized_loss,marker='.',color=color,label=name)
    left.set(title='Validation screening · best loss so far',xlabel='Matched setting number',
             ylabel='Five-horizon normalized loss')
    right.set(title='April–December 2026 · exploratory replay',xlabel='Trading sessions',
              ylabel='Normalized loss by horizon',xticks=[1,3,5,10,15])
    for ax in [left,right]:
        ax.axhline(1,color='gray',ls='--',lw=1,label='Zero return')
        ax.grid(axis='y',alpha=.15)
        ax.spines[['right','top']].set_visible(False)
        ax.legend(frameon=False,fontsize=9)
    fig.savefig(root/'comparison.png',dpi=150)
    plt.close(fig)
