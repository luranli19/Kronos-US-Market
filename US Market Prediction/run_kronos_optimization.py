from importlib.metadata import version
if int(version('pandas').split('.')[0])<3:
    raise SystemExit('This study requires pandas 3. Restore requirements-optimization.txt in the GPU environment.')

from kronos_optimization.engine import HOME, VERSION, REVISIONS, Engine, market, origins, predictor, sha, write
import argparse
import sys
import time
import yaml
import pandas as pd
import torch
from kronos_optimization.stages import STAGES, sensitivity, log, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',required=True,choices=[*STAGES,'sensitivity','audit','smoke-test',
                                                      'optimize','holdout','predict','visualize'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    for opt in ['origins','trials','seconds','horizon']:
        parser.add_argument('--'+opt,type=int)
    for opt in ['model','start-date','end-date']:
        parser.add_argument('--'+opt)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--smoke-test',action='store_true')
    a = parser.parse_args()
    if any(x is not None and x<1 for x in (a.seconds,a.trials,a.horizon,a.origins)):
        parser.error('Counts and time limits must be positive')
    c = yaml.safe_load((HOME/'configs/kronos_optimization.yaml').read_text())
    if a.model:
        c['baseline']['model']=a.model
    if a.origins:
        c['origins']=c['validation_origins']=a.origins
    if a.horizon:
        if not 1<=a.horizon<=15:
            parser.error('Invalid horizon')
        c['forecast']['evaluation_horizons']=[a.horizon]
    v = c['periods']['validation']
    v[:] = [a.start_date or v[0],a.end_date or v[1]]
    if not pd.Timestamp('2022-01-03')<=pd.Timestamp(v[0])<pd.Timestamp(v[1])<=pd.Timestamp('2025-09-30'):
        parser.error('Validation range outside allowed dates')
    if a.smoke_test:
        a.mode='smoke-test'
    protocol = dict(config=c,device=a.device,version=VERSION,revisions=REVISIONS,torch=str(torch.__version__),
                    hardware=torch.cuda.get_device_name() if a.device=='cuda' else 'cpu',
                    data={k:market(k)[3] for k in ['SPY']+c['validation_assets']})
    out = HOME/'optimization_results'/sha(protocol)[:12]
    out.mkdir(parents=True,exist_ok=True)
    print(out)
    write(out/'protocol.json',protocol)
    write(out/'environment.json',dict(python=sys.version,executable=sys.executable,cuda=torch.version.cuda,
          packages={k:version(k) for k in ['numpy','pandas','matplotlib','pandas_market_calendars','optuna','torch','pyarrow']}))
    e = Engine(a.device,a.seconds or 900)
    start = time.monotonic()
    try:
        if a.mode=='audit':
            for name in c['search_space']['models']:
                pred = predictor(name,a.device)
                for m in [pred.model,pred.tokenizer]:
                    assert not m.training and next(m.parameters()).device.type==a.device
                print(name,pred.max_context)
            print(sys.version,torch.__version__,torch.version.cuda,protocol['hardware'])
        elif a.mode=='smoke-test':
            print(e.predict('SPY',origins('SPY',c['periods']['development'],2),c['baseline'],42))
        elif a.mode in STAGES or a.mode=='sensitivity':
            sensitivity(e,c,out,a.mode)
        elif a.mode=='visualize':
            from kronos_optimization.visualization import charts
            charts(out)
        else:
            from kronos_optimization.study import execute
            execute(e,c,out,a)
        log(out,f'{a.mode} complete in {time.monotonic()-start:.1f}s, {len(e.calls)} calls, {sum(x["hit"] for x in e.calls)} cached')
    except Exception as exc:
        log(out,f'{a.mode} stopped {exc}')
        raise
    finally:
        record(e,out)


if __name__=='__main__':
    main()
