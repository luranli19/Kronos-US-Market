from kronos_optimization.engine import contexts, market, origins, validate, HOME, adjusted, sessions
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from kronos_optimization.stages import actual, loss, metrics
from kronos_optimization.evaluation import references, disjoint, regimes
from model.kronos import top_k_top_p_filtering

C = yaml.safe_load((HOME/'configs/kronos_optimization.yaml').read_text())


@pytest.mark.skipif(not (HOME/'optimization_data/SPY.parquet').exists(),reason='Run prepare_research.py first')
def test_purge_and_calendar():
    x,_,cal,_ = market('SPY')
    for bounds in C['periods'].values():
        idx = origins('SPY',bounds)
        assert x.index[idx[0]]>=pd.Timestamp(bounds[0])
        assert x.index[idx[-1]+15]<=pd.Timestamp(bounds[1])
        assert x.index[idx].equals(cal[idx])
        for h in range(1,16):
            assert (np.diff(idx[disjoint(idx,h)])>=h).all()
    assert pd.Timestamp('2025-12-25') not in cal


@pytest.mark.skipif(not (HOME/'optimization_data/SPY.parquet').exists(),reason='Run prepare_research.py first')
def test_prefix_invariance():
    x,_,cal,_ = market('SPY')
    idx = np.array([1900])
    z = x.copy()
    z.iloc[1901:]*=9
    for data in [x,z]:
        frames,dates = contexts(data,cal,idx,480)
        pd.testing.assert_frame_equal(frames[0],x.iloc[1421:1901])
        assert list(dates[0])==list(x.index[1901:1916])
    for fn in [references,lambda s,i: regimes(s,C['periods']['development'],i)]:
        orig = fn(x.close,idx)
        changed = fn(z.close,idx)
        for k in orig:
            np.testing.assert_array_equal(orig[k],changed[k])
    np.testing.assert_allclose(actual('SPY',idx)[0][0],x.close.iloc[1901:1916]/x.close.iloc[1900]-1)


def test_actions():
    raw = pd.DataFrame(dict(open=[100,99,99],high=[100,99,99],low=[100,99,99],
                            close=[100,99,99],volume=[5,6,7],dividends=[0,1,0]))
    assert adjusted(raw).close.tolist()==[100,100,100]
    raw.loc[2,'dividends']=3
    assert adjusted(raw).close.iloc[1]==100


def test_close_cutoff():
    done,_ = sessions('2025-11-24',now=pd.Timestamp('2025-11-28 17:59',tz='UTC'))
    assert done[-1]==pd.Timestamp('2025-11-26')


def test_metrics():
    y = np.array([[1.]*15,[-1.]*15])
    f = np.stack([y,-y])
    assert np.allclose(loss(y,f),2)
    assert np.allclose(loss(y,np.zeros_like(f)),1)
    m = metrics(y,np.ones(2),f,[1,15])
    assert m.balanced.eq(.5).all() and m.agreement.eq(0).all()
    with pytest.raises(ValueError):
        loss(y*0,f)


def test_filter_and_constraints():
    logits = torch.tensor([[3.,2.,1.]])
    for p in [.1,1.]:
        assert torch.isfinite(top_k_top_p_filtering(logits.clone(),top_k=2,top_p=p)).sum()==2
    with pytest.raises(ValueError):
        validate(dict(C['baseline'],lookback=513))
    with pytest.raises(ValueError):
        validate(dict(C['baseline'],temperature=0))
