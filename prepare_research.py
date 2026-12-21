"""One-time retrieval of missing research inputs and pinned weights. Existing files stay intact."""
from pathlib import Path
import yfinance as yf
import yaml


def main():
    home = Path(__file__).resolve().parent
    root = home/'optimization_data'
    root.mkdir(exist_ok=True)
    c = yaml.safe_load((home/'configs/kronos_optimization.yaml').read_text())
    from kronos_optimization.engine import REVISIONS
    from huggingface_hub import snapshot_download
    for name,revision in REVISIONS.items():
        snapshot_download('NeoQuasar/'+name,revision=revision)
    for symbol in ['SPY']+c['validation_assets']:
        path = root/(symbol+'.parquet')
        if path.exists():
            continue
        frame = yf.Ticker(symbol).history(start='2015-01-01',end='2026-12-12' if symbol=='SPY' else '2025-10-01',interval='1d',
                                          auto_adjust=False,actions=True,keepna=True)
        if frame.empty:
            raise ValueError('Unavailable data for '+symbol)
        frame.to_parquet(path)
        print(symbol,len(frame))


if __name__=='__main__':
    main()
