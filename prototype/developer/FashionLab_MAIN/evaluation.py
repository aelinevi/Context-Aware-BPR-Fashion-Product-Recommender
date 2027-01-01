"""Read-only replay of original TA Top-10 results. No model fitting or target-informed ranking."""
from pathlib import Path
import numpy as np

PREP_SIG='16dcdb3c29aa3bc6'
MONTH_SIG='75178160b5912c16'
N_USERS=826790
N_ITEMS=91731
MODEL_KEYS=('M1','M2','M3','M4','M5','M6')
LABELS=('MF-BPR (Baseline)', 'CA-BPR (Season + Activity)', 'CA-BPR Recent180', 'CA-BPR + KNN5', 'CA-BPR Recent180 + KNN5', 'CA-BPR Recent180 + KNN5 + Tail-6')
NAMES=dict(zip(MODEL_KEYS,LABELS))
METRICS=('precision@10','recall@10','f1@10','ndcg@10','hit@10')
PERIODS={5:'7–31 Mei 2020',6:'1–30 Juni 2020',7:'1–4 Juli 2020'}
class ProtocolError(RuntimeError): pass

def require(ok,msg):
    if not ok: raise ProtocolError(msg)

def read_npz(path, keys=None):
    path=Path(path)
    if not path.is_file(): raise ProtocolError(f'File tidak ditemukan: {path}')
    with np.load(path,allow_pickle=False) as z:
        keys=list(z.files) if keys is None else keys
        require(set(keys)<=set(z.files), f'Kolom kurang pada {path.name}: {set(keys)-set(z.files)}')
        return {k:z[k] for k in keys}

def load_cache(path):
    d=read_npz(path,['cache_signature','n_users','n_items','item_ids','activity_names','val_activity','item_season_mask','item_activity_code','hist_train_ptr','hist_train_i','gt_val_ptr','gt_val_i','val_users'])
    require(str(d['cache_signature'].item())==PREP_SIG,'Signature cache berbeda dari run MAIN / FULL. Jangan gunakan cache lain.')
    require(int(d['n_users'])==N_USERS and int(d['n_items'])==N_ITEMS,'Dimensi katalog/pengguna tidak cocok.')
    require(len(d['item_ids'])==N_ITEMS and len(np.unique(d['item_ids']))==N_ITEMS,'Mapping item tidak valid.')
    require(len(d['val_activity'])==N_USERS and np.all((d['val_activity']>=0)&(d['val_activity']<len(d['activity_names']))),'Aktivitas tidak valid.')
    require(len(d['item_season_mask'])==N_ITEMS and len(d['item_activity_code'])==N_ITEMS,'Metadata item tidak valid.')
    for p,i in [('hist_train_ptr','hist_train_i'),('gt_val_ptr','gt_val_i')]:
        ptr=d[p]; ids=d[i]
        require(len(ptr)==N_USERS+1 and ptr[0]==0 and ptr[-1]==len(ids) and np.all(np.diff(ptr)>=0),f'CSR {p} rusak.')
        require(np.all((ids>=0)&(ids<N_ITEMS)),f'Indeks {i} di luar katalog.')
    require(len(d['gt_val_i'])==1952511,'Jumlah target tidak cocok dengan FULL asli.')
    return d

def load_months(path,d):
    z=read_npz(path,['signature','keys','months'])
    # Reproduce exact key mapping in original temporal notebook.
    ptr=d['gt_val_ptr']; keys=np.repeat(np.arange(int(d['n_users']),dtype=np.int64),np.diff(ptr))*int(d['n_items'])+d['gt_val_i'].astype(np.int64)
    require(np.all(np.diff(keys)>0) and np.array_equal(z['keys'],keys),'Mapping target cache bulanan tidak sama dengan cache V4.')
    mm=z['months']
    require(len(mm)==len(keys) and set(np.unique(mm))=={5,6,7},'Bulan target tidak valid.')
    return mm

def load_replay(path,mode):
    r=read_npz(path)
    require(len(r['users'])==(6815 if mode=='main' else 441692),'Cohort mismatch')
    return r

def slice_csr(ptr,items,u):
    return items[int(ptr[u]):int(ptr[u+1])]

def targets_and_mask(d,u,month=None,months=None):
    start,end=map(int,d['gt_val_ptr'][u:u+2]); ids=d['gt_val_i'][start:end]
    train=slice_csr(d['hist_train_ptr'],d['hist_train_i'],u)
    if month is None: return ids,train
    require(months is not None and month in PERIODS,'Cache bulan diperlukan untuk MAIN.')
    mm=months[start:end]
    return ids[mm==month],np.union1d(train,ids[mm<month])

def metric_vector(top,gt):
    require(len(gt)>0,'Pengguna tidak eligible pada periode ini.')
    require(len(top)==10 and len(np.unique(top))==10,'Ranking bukan Top-10 unik.')
    flags=np.isin(top,gt); h=int(flags.sum()); p=h/10; r=h/len(gt)
    dcg=(flags/np.log2(np.arange(2,12))).sum()
    idcg=(1/np.log2(np.arange(2,2+min(10,len(gt))))).sum()
    return np.array([p,r,2*p*r/(p+r) if h else 0.,dcg/idcg,float(h>0)])

def replay_case(r,row,d,mode,months=None):
    u=int(r['users'][row]); month=int(r['months'][row]) if mode=='main' else None
    gt,mask=targets_and_mask(d,u,month,months)
    require(len(gt)>0 and len(np.unique(gt))==len(gt) and not np.intersect1d(gt,mask).size,'Ground truth tidak valid / beririsan dengan histori masking.')
    model_keys=MODEL_KEYS if mode=='main' else (MODEL_KEYS[0],MODEL_KEYS[-1]); preds={}; stats=[]
    base=r['t__'+MODEL_KEYS[0]][row]
    for key in model_keys:
        top=r['t__'+key][row]; require(not np.intersect1d(top,mask).size,f'Ranking {NAMES[key]} melanggar masking protokol.')
        values=metric_vector(top,gt)
        require(np.allclose(values,r['m__'+key][row],atol=2e-7,rtol=2e-6),f'Metrik {NAMES[key]} tidak cocok dengan run asli. Periksa cache / mapping.')
        preds[NAMES[key]]=top.tolist(); h=int(np.isin(top,gt).sum())
        stats.append({'Model':NAMES[key],'Target':len(gt),'Hit (produk)':h,'Miss':len(gt)-h,'Overlap vs baseline':len(np.intersect1d(top,base)),'Precision@10':float(values[0]),'Recall@10':float(values[1]),'F1@10':float(values[2]),'NDCG@10':float(values[3]),'HitRate@10':int(values[4])})
    return preds,gt,stats,len(mask)
