"""One instrument per batch. Only date metadata extends past the forecast origin."""
import hashlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download

HOME = Path(__file__).resolve().parents[1]
REPO = HOME.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from .data import adjusted, normalize, sessions
from model import Kronos, KronosPredictor, KronosTokenizer

REVISIONS = {
    "Kronos-small": "901c26c1332695a2a8f243eb2f37243a37bea320",
    "Kronos-base": "2b554741eca47781b64468546e77fef3e85130e6",
    "Kronos-mini": "f4e68697d9d5aed55cef5c96aabc3376bcad9f81",
    "Kronos-Tokenizer-base": "0e0117387f39004a9016484a186a908917e22426",
    "Kronos-Tokenizer-2k": "26966d0035065a0cae0ebad7af8ece35bc1fb51c",
}


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else
                          json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False))
    tmp.replace(path)


VERSION = sha(b"".join(p.read_bytes() for p in [Path(__file__), REPO/"model/kronos.py",
              REPO/"model/module.py", HOME/"kronos_optimization/data.py"]))


@lru_cache(None)
def market(symbol):
    path = HOME/"optimization_data"/(symbol+".parquet")
    raw = normalize(pd.read_parquet(path)).drop(columns=["adj close"],errors="ignore")
    dates, calendar = sessions("2015-01-01",raw.index.max())
    raw = raw.reindex(dates)
    if raw.isna().any(axis=1).any():
        raise ValueError(f"{symbol} missing bars or action fields {raw.index[raw.isna().any(axis=1)][:4]}")
    return adjusted(raw), raw.close, calendar, sha(path.read_bytes())


def origins(symbol, bounds, n=None):
    x = market(symbol)[0]
    dates = x.loc[bounds[0]:bounds[1]].index[:-15]
    idx = x.index.get_indexer(dates)
    idx = idx[idx>=479]
    if not len(idx) or (n and (n<1 or n>len(idx))):
        raise ValueError("Insufficient aligned daily contexts and future labels")
    return idx if not n else idx[np.linspace(0,len(idx)-1,n,dtype=int)]


def tokenizer(name):
    return "Kronos-Tokenizer-2k" if name=="Kronos-mini" else "Kronos-Tokenizer-base"


def validate(p):
    limit = 2048 if p["model"]=="Kronos-mini" else 512
    if (p["model"] not in ("Kronos-mini","Kronos-small","Kronos-base")
        or not 1<=p["lookback"]<=limit or p["sample_count"]<1 or p["temperature"]<=0
        or not 0<p["top_p"]<=1 or not 0<=p["top_k"]<=100):
        raise ValueError(p)
    return limit


@lru_cache(None)
def predictor(name, device):
    def local(key):
        return snapshot_download("NeoQuasar/"+key,revision=REVISIONS[key],local_files_only=True)
    m = Kronos.from_pretrained(local(name)).eval()
    t = KronosTokenizer.from_pretrained(local(tokenizer(name))).eval()
    if (m.s1_bits,m.s2_bits)!=(t.s1_bits,t.s2_bits):
        raise ValueError("Incompatible token lengths")
    return KronosPredictor(m,t,device=device,max_context=2048 if name=="Kronos-mini" else 512)


def contexts(x, calendar, idx, length):
    windows, targets = [], []
    for i in idx:
        window = x.iloc[i-length+1:i+1]
        future = calendar[i+1:i+16]
        if (len(window)!=length or len(future)!=15 or window.index[-1]>=future[0]
                or not window.index.equals(calendar[i-length+1:i+1])):
            raise ValueError("Invalid historical window")
        windows.append(window)
        targets.append(pd.Series(future))
    return windows,targets


class Engine:
    def __init__(self, device, seconds):
        self.device = device
        self.deadline = time.monotonic()+seconds
        self.cache = HOME/"optimization_cache"
        self.cache.mkdir(exist_ok=True)
        self.calls = []

    @torch.inference_mode()
    def predict(self,symbol,idx,p,seed):
        validate(p)
        x,_,calendar,data = market(symbol)
        frames,dates = contexts(x,calendar,idx,p["lookback"])
        gpu = self.device.startswith("cuda")
        spec = dict(symbol=symbol,data=data,params=p,seed=seed,origins=list(map(str,x.index[idx])),
                    targets=[list(map(str,d)) for d in dates],device=self.device,torch=torch.__version__,
                    revisions=REVISIONS,version=VERSION,hardware=torch.cuda.get_device_name() if gpu else "cpu")
        key = sha(spec)
        path = self.cache/(key+".npy")
        manifest = path.with_suffix(".json")
        hit = path.exists() and manifest.exists()
        if hit:
            values = np.load(path,allow_pickle=False)
            timing = json.loads(manifest.read_text())["timing"]
        else:
            if time.monotonic()>self.deadline:
                raise TimeoutError("Budget reached. Resume with the same command and --resume.")
            pred = predictor(p["model"],self.device)
            if gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            torch.manual_seed(seed)
            result = []
            size = max(1, 24576//((p["lookback"]+15)*p["sample_count"]))
            for i in range(0,len(idx),size):
                batch = frames[i:i+size]
                out = pred.predict_batch(batch,[a.index.to_series() for a in batch],dates[i:i+size],
                                         pred_len=15,T=p["temperature"],top_p=p["top_p"],top_k=p["top_k"],
                                         sample_count=p["sample_count"],verbose=False)
                result.extend(f.close.to_numpy(dtype=float)/a.close.iloc[-1]-1 for a,f in zip(batch,out))
            if gpu:
                torch.cuda.synchronize()
            values = np.stack(result)
            if not np.isfinite(values).all() or values.shape!=(len(idx),15):
                raise ValueError("Invalid forecast")
            timing = dict(seconds=time.perf_counter()-start,
                          peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp,values)
            tmp.replace(path)
            write(manifest,dict(spec=spec,timing=timing))
        self.calls.append(dict(key=key,asset=symbol,seed=seed,origins=len(idx),hit=hit,**p,**timing))
        return values
