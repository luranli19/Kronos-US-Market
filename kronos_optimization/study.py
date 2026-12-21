"""Sequential TPE, pre-holdout selection and locked evaluation."""
import json
import time
import numpy as np
import optuna
import pandas as pd
import yaml
from .engine import HOME, Engine, market, origins, write, sha
from .stages import STAGES, actual, forecasts, log, loss, metrics, record


def read(path):
    return json.loads(path.read_text())


def optimize(e,c,out,a):
    budget = a.trials or c['optimization']['initial_trial_budget']
    if not 1<=budget<=c['optimization']['extended_trial_budget']:
        raise ValueError('Trial budget outside configured range')
    stages = {k:read(out/(s+'.json')) for s,k in STAGES.items()}
    fixed = stages['sample_count']['selected']
    space = {k:v['ranking'][:2 if k=='model' else 3] for k,v in stages.items() if k!='sample_count'}
    # Bound the cost of repeating long contexts across all 15 auxiliary assets.
    space['lookback'] = [n for n in stages['lookback']['ranking'] if n<=64][:3]
    if 0 not in space['top_k']:
        space['top_k'].append(0)
    h = c['forecast']['evaluation_horizons']
    bounds = c['periods']['validation']
    idx = origins('SPY',bounds,c['validation_origins'])
    y,price = actual('SPY',idx)
    database = out/'study.sqlite'
    if database.exists() and not a.resume:
        raise ValueError('Study exists. Supply --resume')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(storage='sqlite:///'+database.as_posix(),study_name='daily',
        load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=42))
    state = optuna.trial.TrialState
    for t in study.get_trials(states=(state.RUNNING,)):
        study.tell(t.number,state=state.FAIL)
    trials = out/'trials'
    trials.mkdir(exist_ok=True)

    def objective(t):
        p = fixed.copy()
        for k in ['model','lookback','temperature','top_k','top_p']:
            p[k] = 1.0 if k=='top_p' and p['top_k'] else t.suggest_categorical(k,space[k])
        f = forecasts(e,c,'SPY',idx,p)
        score = loss(y,f)[np.array(h)-1].mean()
        t.set_user_attr('config',p)
        blocks = [loss(y[g],f[:,g])[np.array(h)-1].mean() for g in np.array_split(np.arange(len(y)),min(3,len(y)))]
        t.set_user_attr('blocks',blocks)
        write(trials/f'{t.number}.json',dict(params=p,objective=score,blocks=blocks,calls=e.calls[-len(f):]))
        metrics(y,price,f,h).to_csv(trials/f'{t.number}.csv',index=False)
        log(out,f'Trial {t.number} SPY loss {score:.6f} {p}')
        return score

    def export():
        rows = [dict(trial=t.number,state=t.state.name,objective=t.value,**t.user_attrs.get('config',t.params),
                     **{f'block{i+1}':s for i,s in enumerate(t.user_attrs.get('blocks',[]))}) for t in study.trials]
        pd.DataFrame(rows).to_csv(out/'optuna_trials.csv',index=False)

    while len(study.get_trials(states=(state.COMPLETE,)))<budget:
        if time.monotonic()>e.deadline:
            raise TimeoutError('Resume the study with --resume')
        try:
            study.optimize(objective,n_trials=1,n_jobs=1)
        finally:
            export()
    export()
    shortlist = []
    for trial in sorted(study.get_trials(states=(state.COMPLETE,)),key=lambda t:t.value):
        p = trial.user_attrs['config']
        if p not in shortlist:
            shortlist.append(p)
        if len(shortlist)==2:
            break
    if c['baseline'] not in shortlist:
        shortlist.append(c['baseline'])
    aux = []
    for asset in c['validation_assets']:
        j = origins(asset,bounds,len(idx))
        if not market(asset)[0].index[j].equals(market('SPY')[0].index[idx]):
            raise ValueError('Unmatched validation dates')
        for i,p in enumerate(shortlist):
            f = forecasts(e,c,asset,j,p)
            m = metrics(*actual(asset,j),f,h)
            aux.append(m.assign(asset=asset,candidate=i,**p))
            log(out,f'{asset} candidate {i} validation {m.objective.iloc[0]:.6f}')
        pd.concat(aux).to_csv(out/'universe.csv',index=False)
        record(e,out)
    scores = pd.concat(aux).groupby('candidate').objective.mean()
    winners = dict(spy_optimized=shortlist[0],us_general=shortlist[scores.idxmin()])
    for name,p in winners.items():
        doc = dict(status='provisional',selection='SPY' if name=='spy_optimized' else c['validation_assets'],
                   validation=bounds,objective=float(study.best_value if name=='spy_optimized' else scores.min()),
                   seeds=c['diagnostics']['random_seeds'],horizons=h,parameters=p)
        (out/f'kronos_{name}.yaml').write_text(yaml.safe_dump(doc,sort_keys=False))
    write(out/'best_parameters.json',dict(configs=winners,shortlist=shortlist,asset_average=scores.to_dict(),
        frozen_utc=pd.Timestamp.now(tz='UTC').isoformat(),protocol=out.name))
    log(out,f'Frozen candidates {winners}')


def execute(e,c,out,a):
    path = out/'best_parameters.json'
    if a.mode=='predict' and not path.exists():
        root = out.parent
        lock = read(root/'holdout_lock.json')
        source = root/lock['protocol']
        previous = read(source/'protocol.json')
        current = read(out/'protocol.json')
        for k in ('version','revisions','config'):
            if previous[k]!=current[k]:
                raise ValueError(f'Frozen protocol mismatch in {k}')
        frozen = read(source/'best_parameters.json')
        if sha(frozen)!=lock['freeze']:
            raise ValueError('Changed freeze')
        from .evaluation import predict
        write(out/'prediction_source.json',lock)
        return predict(e,c,out,frozen['configs'])
    if a.mode=='optimize' and not path.exists():
        optimize(e,c,out,a)
    frozen = read(path)
    if frozen['protocol']!=out.name:
        raise ValueError('Mismatched protocol')
    from .evaluation import evaluate, predict
    if a.mode=='predict':
        return predict(e,c,out,frozen['configs'])
    split = 'validation' if a.mode=='optimize' else 'holdout'
    if split=='holdout':
        if not (out/'validation_metrics.csv').exists():
            raise ValueError('Complete validation first')
        lock = HOME/'optimization_results'/'holdout_lock.json'
        if lock.exists() and read(lock)['freeze']!=sha(frozen):
            raise ValueError('Holdout already allocated to another freeze')
        if not lock.exists():
            write(lock,dict(freeze=sha(frozen),protocol=out.name))
    if not (out/(split+'_metrics.csv')).exists():
        evaluate(e,c,out,frozen['configs'],split)
