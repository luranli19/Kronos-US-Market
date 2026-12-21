"""Check archived results without a new forecasting or tuning run."""
from kronos_optimization.engine import HOME, market, origins, sha
from kronos_optimization.stages import actual, loss, STAGES, FILES
import json
import numpy as np
import pandas as pd
import yaml


def verify():
    root = HOME/'optimization_results'
    lock = json.loads((root/'holdout_lock.json').read_text())
    out = root/lock['protocol']
    read = lambda file: pd.read_csv(out/(file+'.csv'))
    frozen = json.loads((out/'best_parameters.json').read_text())
    assert sha(frozen)==lock['freeze']
    protocol = json.loads((out/'protocol.json').read_text())
    assert sha(protocol)[:12]==out.name
    c = protocol['config']
    primary = np.array(c['forecast']['evaluation_horizons'])-1
    for key in STAGES.values():
        data = read(FILES.get(key,key+'_sensitivity'))
        grid = c['search_space']['models' if key=='model' else key]
        assert set(data[key])==set(grid)
        assert len(data)==30*len(grid)
    for split in ('validation','holdout'):
        table = read(split+'_metrics')
        idx = origins('SPY',c['periods'][split],None if split=='holdout' else c['validation_origins'])
        with np.load(out/(split+'_predictions.npz')) as data:
            np.testing.assert_array_equal(data['dates'],market('SPY')[0].index[idx].values)
            y,_ = actual('SPY',idx)
            np.testing.assert_allclose(data['actual'],y)
            assert table.method.nunique()==8 and len(table)==240
            for k in table.method.unique():
                f = data[k]
                assert np.isfinite(f).all()
                rows = table[(table.method==k)&(table['sample']=='all')]
                ratio = loss(y,f)
                np.testing.assert_allclose(rows.normalized_loss,ratio)
                np.testing.assert_allclose(rows.objective,ratio[primary].mean())
                if split=='validation' and k=='spy_optimized':
                    np.testing.assert_allclose(rows.objective,read('optuna_trials').objective.min())
                dis = table[(table.method==k)&(table['sample']=='disjoint')]
                np.testing.assert_array_equal(rows.nonoverlap,dis.n)
        print(split,len(idx),'origins, recomputed all losses')
    u = read('universe')
    assert set(u.asset)==set(c['validation_assets'])
    scores = u.groupby('candidate').objective.mean()
    assert frozen['shortlist'][scores.idxmin()]==frozen['configs']['us_general']
    for key,p in frozen['configs'].items():
        assert yaml.safe_load((out/f'kronos_{key}.yaml').read_text())['parameters']==p
    assert read('regime_metrics').regime.nunique()==6
    assert len(list((out/'charts').glob('*.png')))==13
    forecast = read('spy_forecast')
    x,_,cal,_ = market('SPY')
    assert len(forecast)==15 and pd.DatetimeIndex(forecast.session).equals(cal[len(x):len(x)+15])
    for key in read('runtime_metrics').key:
        path = HOME/'optimization_cache'/key
        spec = json.loads(path.with_suffix('.json').read_text())['spec']
        assert sha(spec)==key
        assert np.load(path.with_suffix('.npy')).shape==(len(spec['origins']),15)
    print('Freeze, data, selections, forecast calendar, 13 charts and caches passed')


if __name__=='__main__':
    verify()
