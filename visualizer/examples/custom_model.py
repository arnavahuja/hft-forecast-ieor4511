from hft.models import SequenceAdapter
import numpy as np

def create():
    # Illustrative only: replace both functions with your frozen notebook pipeline.
    def features(history):
        mid=(history.bid+history.ask)/2
        return history.assign(ret_5s_bps=np.log(mid/mid.shift(1))*10000)
    def infer(x):
        return float(x[0,-12:,0].sum())
    return SequenceAdapter(features,infer,['ret_5s_bps'],steps=60)
