"""FashionLab: epoch 13 contextual inference and offline aggregate metrics."""
from pathlib import Path
import json, html, random
import numpy as np
import pandas as pd
import streamlit as st
from evaluation import (PREP_SIG,MONTH_SIG,N_USERS,LABELS,PERIODS,ProtocolError,
                        load_cache,load_months,load_replay,replay_case,slice_csr,MODEL_KEYS,targets_and_mask,metric_vector)
from engine import load_assets,recommend_all,SEASONS,source_history
from photos import PhotoResolver,article_id10,find_image_root

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
try: cfg=json.loads((HERE/'config.json').read_text(encoding='utf8'))
except (OSError,ValueError): cfg={}
st.set_page_config(page_title='FashionLab | The personal edit',page_icon='🧥',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.block-container{max-width:1470px;padding:2.4rem 3rem 4rem;}
[data-testid="stSidebar"]{border-right:1px solid #d9d0c3;}
h1,h2,h3{font-family:Georgia,'Times New Roman',serif!important;font-weight:400!important;letter-spacing:-.035em!important;}
.brand{font-family:Georgia,serif;font-size:3.2rem;line-height:1.05;letter-spacing:-.07em;color:#302820;}
.eyebrow{font-size:.68rem;letter-spacing:.24em;text-transform:uppercase;font-weight:650;color:#836d56;margin:1rem 0 .6rem;}
.rule{border-top:1px solid #d8d0c3;margin:1.5rem 0 .65rem;}
.lead{font-size:.95rem;color:#6b6258;line-height:1.6;}
.hero{background:#e9e0d4;padding:1.1rem 1.4rem;margin:1rem 0 1.3rem;border-left:3px solid #8b7560;}
.product-no{font-size:.66rem;letter-spacing:.15em;color:#8b7059;font-weight:650;margin-top:.4rem;}
.product-name{font-size:.89rem;color:#28231e;font-weight:600;margin:.25rem 0;}
.product-meta{font-size:.75rem;color:#82776c;line-height:1.4;margin:.3rem 0 .65rem;}
.hit{display:inline-block;border:1px solid #6e8469;color:#466344;background:#e7eee3;font-size:.65rem;font-weight:650;letter-spacing:.12em;padding:.18rem .45rem;}
.placeholder{height:156px;background:#eae5dc;border:1px solid #ded5c7;display:flex;align-items:center;justify-content:center;font-size:.76rem;color:#837566;}
[data-testid="stMetric"]{background:#eee8de;padding:12px 16px;border:1px solid #e3dace;}
.stTabs [data-baseweb="tab"]{font-size:.78rem;letter-spacing:.04em;}
.stTabs [data-baseweb="tab-list"]{gap:16px;border-bottom:1px solid #d8d0c3;}
</style>''',unsafe_allow_html=True)

def esc(x): return html.escape(str(x))
def eyebrow(s): st.markdown(f'<div class="eyebrow">{esc(s)}</div>',unsafe_allow_html=True)
def divider(): st.markdown('<div class="rule"></div>',unsafe_allow_html=True)

def stamp(path):
    p=Path(path); return p.stat().st_mtime_ns if p.is_file() else 0
@st.cache_resource(show_spinner=False)
def cached_cache(path,revision): return load_cache(path)
@st.cache_resource(show_spinner=False)
def cached_months(path,revision,_d,cache_revision): return load_months(path,_d)
@st.cache_resource(show_spinner=False)
def cached_replay(mode): return load_replay(DATA/(mode+'_top10.npz'),mode)
@st.cache_resource(show_spinner=False)
def cached_assets(path,revision): return load_assets(path)
@st.cache_resource(show_spinner=False)
def cached_photos(path): return PhotoResolver(path)
@st.cache_data(show_spinner=False)
def catalog_read(path,revision):
    p=Path(path)
    if not p.is_file(): return {}
    cols=pd.read_csv(p,nrows=0).columns
    if 'article_id' not in cols: return {}
    fields=['article_id','prod_name','product_type_name','colour_group_name','activity','season']
    df=pd.read_csv(p,usecols=[c for c in fields if c in cols],dtype={'article_id':str},low_memory=False)
    df['article_id']=df['article_id'].map(article_id10)
    return df.drop_duplicates('article_id',keep='last').set_index('article_id').to_dict('index')

def default_export(root):
    # Reuse prior export if present, rather than copying large embedding arrays.
    options=[HERE/'models_export',root/'models_export']
    for pattern in ('*/models_export','*/*/models_export'):
        options.extend(sorted(root.glob(pattern)))
    for p in options:
        try:
            m=json.loads((p/'manifest.json').read_text(encoding='utf8'))
            if m.get('status')=='ready' and m.get('scorer_version')=='six-model-e13' and m.get('signatures',{}).get('prep')==PREP_SIG: return str(p)
        except (OSError,ValueError): pass
    return str(options[0])

def valid_text(v): return str(v) if pd.notna(v) and str(v).strip() else ''

def product(idx,d,catalog,pics,rank=None,hit=False):
    idx=int(idx); aid=article_id10(d['item_ids'][idx]); meta=catalog.get(aid,{})
    path=pics.find(aid) if pics else None
    if path:
        try: st.image(path,use_container_width=True)
        except Exception: st.caption('Foto tidak dapat dibuka')
    else: st.markdown('<div class="placeholder">Foto lokal belum tersedia</div>',unsafe_allow_html=True)
    num=f'NO. {rank:02d} / ' if rank is not None else ''
    name=valid_text(meta.get('prod_name')) or valid_text(meta.get('product_type_name')) or f'Artikel {aid}'
    attrs=' · '.join(filter(None,[valid_text(meta.get('product_type_name')),valid_text(meta.get('colour_group_name'))]))
    mask=int(d['item_season_mask'][idx]); ss=[s for i,s in enumerate(SEASONS) if mask&(1<<i)]
    sl='All Season' if len(ss)==4 else '/'.join(ss) or 'Unknown season'
    ac=int(d['item_activity_code'][idx]); act=str(d['activity_names'][ac]) if 0<=ac<len(d['activity_names']) else 'Unknown activity'
    st.markdown(f'<div class="product-no">{esc(num+aid)}</div><div class="product-name">{esc(name)}</div><div class="product-meta">{esc(attrs)}<br>{esc(sl)} / {esc(act)}</div>'+('<span class="hit">HIT · TARGET AKTUAL</span>' if hit else ''),unsafe_allow_html=True)

def gallery(ids,d,catalog,pics,targets=(),ncols=5):
    targetset=set(map(int,targets)); cols=st.columns(ncols,gap='medium')
    for n,i in enumerate(ids,1):
        with cols[(n-1)%ncols]: product(i,d,catalog,pics,n,int(i) in targetset)

def choose_row(r,mode,month=None):
    pool=np.flatnonzero(r['months']==month)
    prefix=f'{mode}_{month}'
    u=r['users'][pool]; nd=r['ndcg'][pool]
    examples=[int(u[i]) for i in np.argsort(-nd)[:8]]
    key=prefix+'_user'; st.session_state.setdefault(key,examples[0])
    with st.expander('Contoh demo / random user'):
        st.caption('Contoh NDCG tinggi dari hasil offline, bukan sampel acak.')
        for x in examples:
            if st.button(f'User {x}',key=f'{prefix}_demo_{x}'): st.session_state[key]=x
        if st.button('Random user eligible',key=prefix+'_random'): st.session_state[key]=int(random.choice(u))
    # Number input uses a form to avoid rerunning on every typed digit.
    with st.form(prefix+'_form'):
        typed=st.number_input('User index',min_value=0,max_value=N_USERS-1,value=int(st.session_state[key]),step=1,key=prefix+'_typed_'+str(st.session_state[key]))
        submit=st.form_submit_button('Terapkan user',use_container_width=True)
    if submit:
        if int(typed) not in u: st.error('User tidak termasuk cohort eligible pada periode ini. Pilih contoh atau Random user.'); st.stop()
        st.session_state[key]=int(typed)
    return int(pool[np.flatnonzero(u==int(st.session_state[key]))[0]])

with st.sidebar:
    eyebrow('FashionLab / pengaturan')
    root=Path(st.text_input('Folder TA',value=cfg.get('project_root',r'E:\TA'))).expanduser()
    mode=st.radio('Mode evaluasi',['MAIN · enam model','Full Validation · dua model','Free Context · simulasi'],index=0)
    mode_id=('main' if mode.startswith('MAIN') else 'full' if mode.startswith('Full') else 'free')
    st.caption('MAIN dan Full Validation menghitung ulang ranking per pengguna–bulan. Free Context menjalankan inferensi baru tanpa metrik offline.')
    auto_cache=root/'GLOBAL_TEMPORAL_V4'/'cache'/f'prepared_{PREP_SIG}.npz'
    auto_month=root/'CA_BPR_TEMPORAL_CONTEXT_VALIDATION'/f'raw_val_first_month_{MONTH_SIG}.npz'
    with st.expander('Lokasi data / aset',expanded=False):
        cache_path=st.text_input('Prepared cache V4',value=str(auto_cache))
        month_path=st.text_input('Cache bulan target',value=str(auto_month))
        af=[root/'dataset'/'data'/'articles_final.csv',root/'articles_final.csv',root/'dataset'/'data'/'articles.csv']
        article_path=st.text_input('Metadata artikel CSV',value=cfg.get('articles_csv') or str(next((x for x in af if x.is_file()),af[0])))
        image_folder=st.text_input('Folder foto H&M',value=cfg.get('image_folder') or str(find_image_root(root) or root/'dataset'/'data'/'images'))
        export_folder=st.text_input('Folder export model (Epoch 13)',value=cfg.get('export_folder') or default_export(root))
    st.divider()
    try:
        if mode_id!='free':
            d=cached_cache(cache_path,stamp(cache_path)); r=cached_replay(mode_id)
            month=st.selectbox('Bulan evaluasi',[5,6,7],format_func=lambda x:PERIODS[x]); mm=cached_months(month_path,stamp(month_path),d,stamp(cache_path))
            row=choose_row(r,mode_id,month); u=int(r['users'][row]); season_ix=0 if month==5 else 1; activity_ix=int(d['val_activity'][u])
            targets,mask=targets_and_mask(d,u,month,mm)
            assets=cached_assets(export_folder,stamp(Path(export_folder)/'manifest.json'))
            if assets['_manifest']['signatures']['prep']!=PREP_SIG: raise ProtocolError('Prepared cache mismatch')
            preds=recommend_all(u,season_ix,activity_ix,assets,10,extra_mask=mask)
            if mode_id=='full': preds={k:preds[k] for k in (LABELS[0],LABELS[-1])}
            stats=[]; base=preds[LABELS[0]]
            for name,top in preds.items():
                values=metric_vector(np.asarray(top),targets); h=int(np.isin(top,targets).sum())
                stats.append(dict(zip(['Precision@10','Recall@10','F1@10','NDCG@10','HitRate@10'],values)) | {'Model':name,'Target':len(targets),'Hit (produk)':h,'Miss':len(targets)-h,'Overlap vs baseline':len(set(top)&set(base))})
            n_mask=len(mask)
            if not np.isclose(stats[-1]['NDCG@10'],r['ndcg'][row],atol=2e-7): st.warning('NDCG inferensi berbeda dari hasil offline; jangan gunakan kasus ini sebagai reproduksi eksak.')
            else: st.success('NDCG@10 M6 cocok dengan hasil offline.')
            st.caption('Season sesuai bulan; activity dominan TRAIN')
            source='Inferensi ulang epoch 13 · Top-10'; error=None
        else:
            d=cached_assets(export_folder,stamp(Path(export_folder)/'manifest.json'))
            if d['_manifest'].get('signatures',{}).get('prep')!=PREP_SIG: raise ProtocolError('Export Free Context menggunakan prepared cache berbeda.')
            default_u=int(d['demo_users'][0]) if len(d['demo_users']) else 0
            with st.form('free_input'):
                u=int(st.number_input('User index',0,int(d['_n_users'])-1,default_u,step=1))
                season_ix=st.selectbox('Season',range(4),format_func=lambda i:SEASONS[i])
                activity_ix=st.selectbox('Activity',range(len(d['activity_names'])),format_func=lambda i:str(d['activity_names'][i]),index=int(d['val_activity'][default_u]))
                st.form_submit_button('Generate rekomendasi',use_container_width=True)
            p=recommend_all(u,season_ix,activity_ix,d,10)
            preds=dict(zip(LABELS,p.values())); targets=np.array([],dtype=int); stats=[]
            n_mask=len(slice_csr(d['hist_ptr'],d['hist_items'],u)); month=None; source='Inferensi langsung · konteks bebas'; error=None
    except (OSError,ValueError,KeyError,RuntimeError,IndexError) as e:
        error=str(e); preds={}; targets=np.array([],dtype=int); stats=[]
    st.divider(); st.caption('FashionLab · Context-Aware BPR · H&M')

eyebrow('Fashion recommendation / research edition')
st.markdown('<div class="brand">FashionLab<span style="color:#a68c71">.</span></div>',unsafe_allow_html=True)
st.markdown('<div class="lead">The personal edit — season, activity &amp; your purchase history.</div>',unsafe_allow_html=True)
if error:
    st.error(error)
    if mode_id=='free': st.info('Jalankan 2_SIAPKAN_FREE_CONTEXT.bat untuk export epoch 13.')
    else: st.info('Pastikan Folder TA mengarah ke proyek asli E:\\TA dan kedua file cache tersedia. Jalankan 2_SIAPKAN_FREE_CONTEXT.bat terlebih dahulu; tidak perlu training.')
    st.stop()
try: catalog=catalog_read(article_path,stamp(article_path))
except (OSError,ValueError,pd.errors.ParserError): catalog={}; st.warning('Metadata tidak dapat dibaca. Article ID tetap ditampilkan.')
pics=cached_photos(image_folder) if Path(image_folder).is_dir() else None
season=SEASONS[season_ix]; activity=str(d['activity_names'][activity_ix]);
period=PERIODS[month] if mode_id!='free' else 'Konteks bebas'
st.markdown(f'<div class="hero"><div class="eyebrow" style="margin-top:0">{esc(source)}</div><strong>User {u} &nbsp; / &nbsp; {esc(season)} &nbsp; / &nbsp; {esc(activity)}</strong><div class="lead">{esc(period)} · {len(preds)} model · {n_mask:,} produk dimask</div></div>',unsafe_allow_html=True)
if mode_id!='free':
    n1,n2,n3=st.columns(3); n1.metric('Target novel warm',len(targets)); n2.metric('Hit baseline',stats[0]['Hit (produk)']); n3.metric('Hit model akhir',stats[-1]['Hit (produk)'])
else: st.caption('Tidak ada ground truth atau metrik offline untuk kombinasi konteks bebas.')
collection,comparison,research,photo=st.tabs(['THE COLLECTION','MODEL COMPARISON','RESEARCH LAB','PHOTO CHECK'])
with collection:
    divider(); eyebrow('01 / The collection'); st.header('Your personal edit')
    focus=st.selectbox('Model',list(preds),index=len(preds)-1)
    gallery(preds[focus],d,catalog,pics,targets)
    st.caption('Produk yang pernah dibeli sebelum periode evaluasi dimask sesuai protokol; foto tidak memengaruhi ranking.')
    if mode_id=='free':
        with st.expander('Sumber Tail-6 · enam produk unik terbaru TRAIN'):
            gallery(source_history(u,d),d,catalog,pics,ncols=3)
with comparison:
    divider(); eyebrow('02 / Model comparison'); st.header('Six perspectives' if len(preds)==6 else 'Baseline versus final')
    base=set(preds[LABELS[0]]); overlap=[{'Model':name,'Overlap vs baseline':len(base&set(top)),'Produk berbeda':10-len(base&set(top))} for name,top in preds.items()]
    st.caption('Input dan kandidat identik untuk model yang dibandingkan. Overlap bukan akurasi.')
    st.dataframe(pd.DataFrame(overlap),hide_index=True,use_container_width=True)
    if mode_id!='free':
        divider(); st.header('Ground truth validasi'); st.caption(f'Produk unik novel warm yang benar-benar dibeli pada {period}. Bukan histori TRAIN; pada MAIN, produk dari bulan sebelumnya juga tidak menjadi target.')
        with st.expander(f'Lihat {len(targets)} produk aktual',expanded=True):
            page=0
            if len(targets)>20:
                page=st.selectbox('Halaman produk target',range((len(targets)+19)//20),format_func=lambda i:f'{i*20+1}–{min((i+1)*20,len(targets))} dari {len(targets)}')
            gallery(targets[page*20:(page+1)*20],d,catalog,pics,ncols=5)
        st.subheader('Jumlah produk berhasil direkomendasikan @10')
        st.dataframe(pd.DataFrame(stats)[['Model','Target','Hit (produk)','Miss']],hide_index=True,use_container_width=True)
        st.caption('Hit (produk) adalah jumlah irisan Top-10 dengan target. HitRate@10 per unit bernilai 0 atau 1.')
        with st.expander('Metrik akurasi per unit'):
            st.dataframe(pd.DataFrame(stats)[['Model','Precision@10','Recall@10','F1@10','NDCG@10','HitRate@10']],hide_index=True,use_container_width=True)
    else: st.info('Free Context: perubahan season/activity hanya dibandingkan melalui ranking, bukan hit validasi.')
    layout=st.radio('Tampilan',['All / editorial rows','Compare two / side by side'],horizontal=True,index=1)
    if layout.startswith('All'):
        for n,(name,top) in enumerate(preds.items(),1):
            divider(); eyebrow(f'Edit {n:02d}'); st.header(name); gallery(top,d,catalog,pics,targets)
    else:
        c1,c2=st.columns(2,gap='large')
        with c1:
            m1=st.selectbox('Model kiri',list(preds),index=0); gallery(preds[m1],d,catalog,pics,targets,ncols=2)
        with c2:
            m2=st.selectbox('Model kanan',list(preds),index=len(preds)-1); gallery(preds[m2],d,catalog,pics,targets,ncols=2)
with research:
    divider(); eyebrow('03 / Research lab'); st.header('Evaluation protocol')
    st.markdown('**MAIN** — 5.000 pengguna, 6.815 pasangan pengguna–bulan, enam model, Spring/Summer otomatis, activity dominan TRAIN. Masking histori TRAIN + target novel warm bulan sebelumnya.\n\n**Full Validation** — 324.826 pengguna, 441.692 pasangan pengguna–bulan; season sesuai bulan, activity dominan TRAIN, masking TRAIN + target novel warm bulan sebelumnya, baseline vs model akhir.\n\n**Free Context** — seluruh pengguna warm-start yang tersedia, empat musim dan activity manual, tanpa hit offline.')
    for filename,label in [('01_ALL_SIX_METRICS.csv','MAIN · hasil agregat asli'),('01_FULL_VALIDATION_METRICS.csv','Full validation · hasil agregat asli')]:
        st.subheader(label); frame=pd.read_csv(DATA/filename); cols=[c for c in ['label','model','precision@10','recall@10','f1@10','ndcg@10','hit@10','avg_train_popularity_at10','exposure_gini_at10','catalog_coverage_pct_at10','pop10','gini10','coverage10'] if c in frame]; st.dataframe(frame[cols] if cols else frame,hide_index=True,use_container_width=True)
    st.caption('Validasi digunakan ulang dalam pengembangan penelitian, bukan blind holdout. Contoh demo hit tinggi tidak mewakili rata-rata pengguna.')
with photo:
    divider(); eyebrow('04 / Photo check'); st.header('Check the archive')
    aid=article_id10(st.text_input('Article ID',value=article_id10(d['item_ids'][preds[LABELS[-1]][0]])))
    matches=np.flatnonzero(np.array([article_id10(x) for x in d['item_ids']])==aid)
    if len(matches):
        col,_=st.columns([1,3]);
        with col: product(matches[0],d,catalog,pics)
    else: st.info('Article ID tidak ditemukan dalam katalog warm.')
