import numpy as np
import pandas as pd
import pytest
import yaml

from kronos_optimization import ticker as opt
from prediction_spy import ticker_parameters


def test_window_alignment():
    dates=pd.bdate_range('2023-01-01','2024-12-31')
    windows,test=opt.plan(dates,'2024-01-01','2024-06-30','2024-07-01','2024-09-30',3,5,128)
    assert len(windows)==4
    assert windows[0][0]==pd.Timestamp('2024-01-01')
    assert windows[-1][0]==pd.Timestamp('2024-04-01')
    for a,b,idx in windows:
        assert dates[idx[0]]>=a and dates[idx[-1]+15]<=b
        assert idx[-1]+15<test[0]
    assert dates[test[-1]+15]<=pd.Timestamp('2024-09-30')
    with pytest.raises(ValueError):
        opt.plan(dates,'2024-01-01','2024-06-30','2024-06-30','2024-09-30',3,5,128)


def test_unique_candidates():
    pool=list(opt.candidates('Auto',100))
    assert len(set(opt.sha(p) for p in pool))==100
    assert {p['model'] for p in pool}==set(opt.MODELS)
    assert all(p['top_p']==1 or p['top_k']==0 for p in pool)
    with pytest.raises(ValueError):
        list(opt.candidates('Auto',2))


def test_profile_and_independence(tmp_path,monkeypatch):
    dates=pd.bdate_range('2023-01-01','2024-09-30')
    data=pd.DataFrame(dict(close=np.arange(len(dates))+100.,quote=100.),index=dates)
    monkeypatch.setattr(opt,'load_history',lambda *a,**k:(data,data))
    def fake(data,idx,p,*args):
        return np.full((2,len(idx),15),p['temperature']*.005)
    monkeypatch.setattr(opt,'forecast',fake)
    args=('NVDA','Kronos-small','01/01/2024','06/30/2024','07/01/2024','09/30/2024')
    out,_=opt.optimize(*args,trials=3,device='cpu',root=tmp_path,apply=True)
    selected,profile=ticker_parameters('us_general','NVDA','2024-09-30',tmp_path)
    assert selected['model']=='Kronos-small' and profile.startswith('optimized/')
    assert ticker_parameters('us_general','NVDA','2024-06-01',tmp_path)[1]=='untuned'
    assert ticker_parameters('spy_optimized','SPY','2024-09-30',tmp_path)[1]=='untuned'
    data.loc['2024-07-01':,'close']*=2
    again,_=opt.optimize(*args,trials=3,device='cpu',root=tmp_path)
    for path in (out,again):
        assert yaml.safe_load((path/'best.yaml').read_text())['parameters']==selected
    assert ticker_parameters('us_general','NVDA','2024-09-30',tmp_path)[1]==profile


def test_apply_is_opt_in(tmp_path,monkeypatch):
    dates=pd.bdate_range('2023-01-01','2024-09-30')
    data=pd.DataFrame(dict(close=np.arange(len(dates))+100.,quote=100.),index=dates)
    monkeypatch.setattr(opt,'load_history',lambda *a,**k:(data,data))
    monkeypatch.setattr(opt,'forecast',lambda d,i,*a: np.full((2,len(i),15),-.5))
    out,message=opt.optimize('NVDA','Kronos-small','01/01/2024','06/30/2024','07/01/2024','09/30/2024',
                             trials=1,device='cpu',root=tmp_path)
    assert (out/'best.yaml').exists() and not (tmp_path/'configs').exists()
    assert 'did not beat the default or an unchanged price' in message


@pytest.mark.parametrize('profile,ticker',[('spy_optimized','SPY'),('us_general','NVDA')])
def test_builtin_profile_waits_for_its_selection_data(tmp_path,profile,ticker):
    baseline=opt.SETTINGS['baseline']
    assert ticker_parameters(profile,ticker,'2025-09-29',tmp_path)==(baseline,'untuned')
    assert ticker_parameters(profile,ticker,'2025-09-30',tmp_path)[1]==profile
