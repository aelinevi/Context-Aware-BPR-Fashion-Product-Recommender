"""One-time source verification and mmap-friendly conversion for dashboard.
Run: python prepare_assets.py --root "E:\\TA"
Requires trained checkpoints (not included in downloadable dashboard).
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd


EXPECTED_M2={'variant': 'v5_ca_half_embedding', 'gamma': 0.5, 'rule_scale': 1.0, 'metric': 'ndcg@10', 'score': 0.007541282552355447, 'epoch': 13, 'users': 3000, 'tune_hash': 'c2fa0943a5a568c04337a763661bf2e8db1647720e9ea51a5787c7af1f59de46', 'learned_rules': [0.01383325643837452, 0.006331510841846466], 'training_scale': 1.0, 'checkpoint_hash': {'P': '1a5e9257e09a0544b9a9a302f12117ee3c9200958909b7e2a8386d641caa975e', 'Q': '667a7e166aa73ef03f4a05f0c58dbd5c7fed20fe7bf45b88206be36b9a2d5c86', 'B': 'c89cebf20655cd2eb31a6e5d434fa7230ccc67adf93a99024c962dc996b8c794', 'Es': 'bec59839ffa4aff68e0e6a7d35c8c3b79befae31b8c6a61d1267dd8158a57e5e', 'Ea': '64e12919b484b58ff191484922a4713bb438fd0ec61abb96d6a48e8a4a75c4e1', 'weights': '25ebf886eb046895df02f80704b978cc99fbc4d36c6a7d715b5abb91e3452d02'}, 'updates': 11067530}

def digest(a): return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()

def stamp(p: Path) -> dict:
    s=p.stat();return {'size':int(s.st_size),'mtime_ns':int(s.st_mtime_ns)}

def signature(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode('utf8')).hexdigest()[:18]

def file_data(p: Path, keys: list[str]) -> dict:
    if not p.is_file():raise FileNotFoundError(f'FILE BELUM ADA: {p}')
    with np.load(p,allow_pickle=False) as z:
        missing=set(keys)-set(z.files)
        if missing:raise ValueError(f'{p.name} tidak punya kolom {sorted(missing)}')
        return {k:z[k] for k in keys}

def export_one(out: Path, key: str, value: np.ndarray) -> None:
    np.save(out/(key+'.npy'),np.asarray(value),allow_pickle=False)
    print('  OK',key, np.shape(value),flush=True)

def resolve_train_day(root: Path, manifest: dict, cache: Path, n: int, path: str, require_raw: bool=True) -> tuple[Path,np.ndarray]:
    tx=root/'dataset'/'data'/'transactions_train.csv'
    cutoff=manifest['cutoffs']['val_start']
    folder=root/'CA_BPR_V5_TEMPORAL_DRIFT_BIMBINGAN'
    if path:
        candidate=Path(path)
        if not candidate.is_file():raise FileNotFoundError(f'File train_day manual tidak ditemukan: {candidate}')
    elif tx.is_file():
        key=signature({'method':'rebuild-exact-u-day-i-v1','raw':stamp(tx),'cached':stamp(cache), 'cutoff':cutoff,'n':n})
        candidate=folder/f'train_day_exact_{key}.npz'
    else:
        candidates=sorted(folder.glob('train_day_exact_*.npz'))
        if len(candidates)!=1:
            raise ValueError('Transaksi TRAIN raw tidak ditemukan dan jumlah train_day_exact_*.npz bukan satu. '
                             'Isi --train-day PATH; cache harus berasal dari prepared data yang sama.')
        candidate=candidates[0]
        print('PERINGATAN: transaksi raw tidak ada untuk verifikasi signature train_day. Pastikan cache asli sama.')
    if not candidate.is_file():raise FileNotFoundError(f'Chronology Tail-6 tidak ditemukan: {candidate}. Jalankan notebook temporal patch terlebih dahulu.')
    z=file_data(candidate,['signature','train_day'])
    day=np.asarray(z['train_day'],dtype=np.int32)
    if len(day)!=n:raise ValueError('train_day length berbeda dengan train_u (STOP)')
    if tx.is_file():
        key=signature({'method':'rebuild-exact-u-day-i-v1','raw':stamp(tx),'cached':stamp(cache),'cutoff':cutoff,'n':n})
        if str(z['signature'].item())!=key:
            raise ValueError('train_day tidak sesuai signature transaksi dan prepared cache! STOP.')
    if day.max()>=np.datetime64(str(cutoff),'D').astype('int32'):
        raise ValueError('Leakage: ditemukan hari train >= cutoff')
    return candidate,day

def validate_manifest(root: Path, baseline: dict) -> tuple[dict,Path]:
    manifests=[]
    for mf in (root/'GLOBAL_TEMPORAL_V4'/'cache').glob('manifest_*.json'):
        m=json.loads(mf.read_text(encoding='utf-8'))
        if m.get('model_sig')==str(baseline['sig'].item()):manifests.append((m,mf))
    if len(manifests)!=1:raise ValueError(f'Expected 1 baseline manifest; ditemukan {len(manifests)}')
    m,mf=manifests[0]
    if m.get('prep_config',{}).get('max_train_users','MISSING') is not None or m.get('prep_config',{}).get('val_max_users','MISSING') is not None:
        raise ValueError('Prepared cache bukan full-user sesuai eksperimen utama')
    return m,mf

def main():
    ap=argparse.ArgumentParser(description='Buat aset inference dashboard enam model sesuai notebook asli.')
    ap.add_argument('--root',default=str(Path(__file__).resolve().parent.parent),help='Folder proyek TA, mis. E:\\TA')
    ap.add_argument('--recent180',default='',help='Path checkpoint Recent180 epoch 13')
    ap.add_argument('--train-day',default='',help='Path file train_day_exact_*.npz eksplisit')
    ap.add_argument('--output',default='',help='Folder output, default Dashboard/models_export')
    args=ap.parse_args()
    root=Path(args.root).expanduser().resolve()
    out=Path(args.output).expanduser() if args.output else Path(__file__).resolve().parent/'models_export'
    out.mkdir(parents=True,exist_ok=True)
    # Keep marker absent until all verification and exports finish.
    (out/'manifest.json').unlink(missing_ok=True)
    v4=root/'GLOBAL_TEMPORAL_V4'; v5=root/'GLOBAL_TEMPORAL_V5_CA_NEG'
    original=file_data(v4/'checkpoints'/'baseline_best.npz',['sig'])
    manifest,manifest_path=validate_manifest(root,original)
    locks=[]
    for f in (root/'M2_JOINT_E13').glob('*/03_selection.json'):
        lock=json.loads(f.read_text(encoding='utf8'))
        if lock==EXPECTED_M2: locks.append(f.parent)
    if len(locks)!=1: raise ValueError(f'Expected one locked M2 epoch13: {locks}')
    m2=locks[0]; info=json.loads((m2/'protocol.json').read_text(encoding='utf8'))
    baseline_p=Path(info['m1'])/'best.npz'
    b=file_data(baseline_p,['P','Q','B','epoch_1based'])
    if int(b['epoch_1based'])!=13: raise ValueError('M1 epoch bukan 13')
    if {k:digest(b[k]) for k in ('P','Q','B')}!=info['baseline_hash']: raise ValueError('M1 hash mismatch')
    prep_sig=str(manifest['prep_sig'])
    prepared_path=v4/'cache'/f'prepared_{prep_sig}.npz'
    keys=['cache_signature','n_users','n_items','n_activities','user_ids','item_ids','activity_names',
          'item_season_mask','item_activity_code','hist_train_ptr','hist_train_i','val_activity','train_u','train_i','train_s']
    d=file_data(prepared_path,keys)
    if str(d['cache_signature'].item())!=prep_sig:raise ValueError('Prepared cache signature tidak cocok!')
    n_users=int(d['n_users']); n_items=int(d['n_items']);n_acts=int(d['n_activities'])
    if len(d['user_ids'])!=n_users or len(d['item_ids'])!=n_items or len(d['activity_names'])!=n_acts:
        raise ValueError('Size mapping ID prepared cache tidak konsisten')
    if b['P'].shape[0]!=n_users or b['Q'].shape[0]!=n_items or b['B'].shape!=(n_items,):
        raise ValueError('Pure BPR tidak cocok dengan prepared cache')
    # Expected checkpoint and graph signatures are locked from the source notebook
    v5sig='M2_epoch13'
    vp=m2/'latest.npz'
    v=file_data(vp,['P','Q','B','Es','Ea','weights','epoch_1based'])
    if int(v['epoch_1based'])!=13 or {k:digest(v[k]) for k in EXPECTED_M2['checkpoint_hash']}!=EXPECTED_M2['checkpoint_hash']: raise ValueError('M2 checkpoint mismatch')
    graph_sig='c758caa0a8c7fa0e4938'
    gp=root/'V5_ITEMKNN_TRAIN_ONLY'/'graphs'/f'itemknn_train_{graph_sig}.npz'
    g=file_data(gp,['graph_sig','neighbors','similarities'])
    if str(g['graph_sig'].item())!=graph_sig:raise ValueError('KNN graph signature beda dari eksperimen')
    if g['neighbors'].shape!=g['similarities'].shape or g['neighbors'].shape[0]!=n_items:
        raise ValueError('KNN graph tidak sesuai jumlah item')
    if g['neighbors'].min()<-1 or g['neighbors'].max()>=n_items:
        raise ValueError('KNN graph item ids di luar range')
    recent_p=Path(args.recent180) if args.recent180 else root/'M3_GRID_E13'/'a5f7d64d6796a40796'/'R180_S50_M35.npz'
    r=file_data(recent_p,['P','Q','B','Es','Ea','weights','epoch_1based'])
    if int(r['epoch_1based'])!=13: raise ValueError('M3 epoch bukan 13')
    for key in ('P','Q','B','Es','Ea','weights'):
        if r[key].shape!=v[key].shape or not np.isfinite(r[key]).all(): raise ValueError(f'M3 {key} mismatch')
    for key in ('Es','Ea','weights'):
        if not np.array_equal(r[key],v[key]): raise ValueError('M3 frozen context mismatch')
    n_train=len(d['train_u'])
    if not len(d['train_i'])==len(d['train_s'])==n_train:raise ValueError('Training arrays berbeda panjang')
    if np.any(d['train_u'][1:]<d['train_u'][:-1]):raise ValueError('train_u tidak terurut per user')
    chrono_p,train_day=resolve_train_day(root,manifest,prepared_path,n_train,args.train_day)
    if np.any((train_day[1:]<train_day[:-1])&(d['train_u'][1:]==d['train_u'][:-1])):
        raise ValueError('train_day tidak terurut per user! STOP')
    month=(train_day.astype('datetime64[D]').astype('datetime64[M]').astype(np.int64)%12)+1
    seasons=np.where(np.isin(month,[3,4,5]),0,np.where(np.isin(month,[6,7,8]),1,np.where(np.isin(month,[9,10,11]),2,3))).astype('int8')
    if not np.array_equal(seasons,d['train_s']):raise ValueError('train_s berbeda dari verified train_day! STOP')
    train_ptr=np.r_[0,np.cumsum(np.bincount(d['train_u'],minlength=n_users),dtype=np.int64)]
    if int(train_ptr[-1])!=n_train:raise ValueError('train_ptr rusak')
    ptr=np.asarray(d['hist_train_ptr'])
    if len(ptr)!=n_users+1 or int(ptr[-1])!=len(d['hist_train_i']):raise ValueError('hist_train_ptr rusak')
    print(f'OK source verified: {n_users:,} users; {n_items:,} items; {n_train:,} training events')
    for prefix, z in (('bpr',b),('v5',v),('recent',r)):
        for key in ('P','Q','B'):
            export_one(out,f'{prefix}_{key}',z[key])
    for k in ('Es','Ea','weights'):
        export_one(out,'v5_'+k,v[k])
    for k,vv in (('hist_ptr',ptr),('hist_items',d['hist_train_i']),
                 ('knn_neighbors',g['neighbors']),('knn_similarities',g['similarities']),
                 ('item_ids',np.char.zfill(d['item_ids'].astype(str),10)),
                 ('item_season_mask',d['item_season_mask']),('item_activity_code',d['item_activity_code']),
                 ('activity_names',d['activity_names']),('val_activity',d['val_activity']),('train_ptr',train_ptr),('train_items',d['train_i']),('train_day',train_day)):
        export_one(out,k,vv)
    # Give useful active warm users in the UI, not fabricated IDs.
    counts=np.diff(ptr)
    good=np.flatnonzero(counts>=6)
    if not len(good):good=np.flatnonzero(counts>0)
    rng=np.random.default_rng(20261125)
    demo=rng.choice(good,size=min(120,len(good)),replace=False).astype('int32')
    demo.sort();export_one(out,'demo_users',demo)
    info={
        'scorer_version':'six-model-e13','status':'ready','train_cutoff_exclusive':str(manifest['cutoffs']['val_start']),
        'n_users':n_users,'n_items':n_items,'embedding_dim':int(b['P'].shape[1]),
        'gamma_v5':0.5,'original_knn_source_cap':12,'tail_recent_unique':6,'knn_weight':5,
        'checkpoint_sources':{k:str(p) for k,p in [('bpr',baseline_p),('v5',vp),('recent180',recent_p),('knn',gp),('cache',prepared_path),('train_day',chrono_p)]},
        'signatures':{'prep':prep_sig,'v5':v5sig,'knn':graph_sig,'recent180':digest(r['Q'])},
        'notes':'Inference prototype TRAIN-only. Does not use future validation/test targets. Manual contexts may differ from offline evaluated contexts.',
    }
    (out/'manifest.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nSELESAI! Aset siap di:',out)

if __name__=='__main__':
    try:main()
    except (FileNotFoundError,ValueError,KeyError,RuntimeError) as e:
        print('\nGAGAL verifikasi sumber:',e,file=sys.stderr)
        sys.exit(1)
