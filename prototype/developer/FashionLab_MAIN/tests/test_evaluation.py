import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluation import (targets_and_mask,metric_vector,replay_case,load_replay,MODEL_KEYS,ProtocolError)

DATA=Path(__file__).resolve().parents[1]/'data'

def test_month_targets_and_prior_mask():
    d={'gt_val_ptr':np.array([0,4]),'gt_val_i':np.array([4,5,6,7]),
       'hist_train_ptr':np.array([0,2]),'hist_train_i':np.array([1,2])}
    mm=np.array([5,6,6,7]); gt,mask=targets_and_mask(d,0,6,mm)
    assert gt.tolist()==[5,6] and mask.tolist()==[1,2,4]
    assert targets_and_mask(d,0)[0].tolist()==[4,5,6,7]

def test_metric_and_replay_parity():
    top=np.arange(10,20); gt=np.array([10,12]); v=metric_vector(top,gt)
    assert np.isclose(v[0],.2) and v[1]==1 and v[-1]==1
    d={'gt_val_ptr':np.array([0,3]),'gt_val_i':np.array([4,10,12]),
       'hist_train_ptr':np.array([0,2]),'hist_train_i':np.array([1,2])}
    r={'users':np.array([0]),'months':np.array([6])}
    for k in MODEL_KEYS:
        r['t__'+k]=top[None,:];r['m__'+k]=v[None,:]
    p,targets,rows,nmask=replay_case(r,0,d,'main',np.array([5,6,6]))
    assert len(p)==6 and targets.tolist()==[10,12] and nmask==3
    assert rows[-1]['Hit (produk)']==2 and rows[-1]['Miss']==0
    r['t__'+MODEL_KEYS[-1]]=np.array([[4,*range(11,20)]])
    with pytest.raises(ProtocolError,match='masking'):replay_case(r,0,d,'main',np.array([5,6,6]))

def test_snapshot_cohorts_and_means():
    for mode,n,ndcg in [('main',6815,0.008889),('full',441692,0.009215)]:
        r=load_replay(DATA/(mode+'_top10.npz'),mode)
        assert len(r['users'])==n
        assert np.isclose(r['ndcg'].mean(),ndcg,atol=1e-6)
