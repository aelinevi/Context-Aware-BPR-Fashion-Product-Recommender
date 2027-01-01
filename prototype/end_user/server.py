
"""FashionLab Shop: UI untuk pengguna.
Model: CA-BPR Recent180 + KNN (bobot 5) + Tail-6.
"""

import json
import csv
import mimetypes
import webbrowser
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import numpy as np

from engine import (
    load_assets,
    source_history,
    knn_prior,
    normalized_z,
    top_k,
    SEASONS
)

from photos import PhotoResolver, article_id10, find_image_root


# ============================================================
# CONFIGURATION
# ============================================================

HERE = Path(__file__).resolve().parent
HEADER_IMAGE = HERE / 'img' / 'header-fashion.jpg'

print("SERVER FILE:", HERE)
print("HEADER IMAGE:", HEADER_IMAGE)
print("IMAGE EXISTS:", HEADER_IMAGE.is_file())

CFG = json.loads(
    (HERE / 'config.json').read_text(encoding='utf-8')
)

ROOT = Path(CFG['project_root'])


# ============================================================
# RECOMMENDATION ENGINE
# ============================================================

def recommend(u, season, activity, a, k=12):

    if not 0 <= u < a['_n_users']:
        raise ValueError('Nomor member tidak ditemukan.')

    if not (0 <= season < 4 and 0 <= activity < len(a['activity_names'])):
        raise ValueError('Pilihan tidak valid.')

    seen = np.asarray(
        a['hist_items'][
            int(a['hist_ptr'][u]):int(a['hist_ptr'][u + 1])
        ],
        dtype=np.int64
    )

    if not len(seen):
        raise ValueError('Member ini belum punya riwayat belanja.')

    Q = a['recent_Q']

    s = (
        Q @ np.asarray(a['recent_P'][u], np.float32)
    ).astype(np.float32)

    s += np.asarray(a['recent_B'], np.float32)

    s += (
        np.float32(0.5) *
        (a['v5_Es'][season] + a['v5_Ea'][activity]).astype(np.float32)
    ) @ Q.T

    w = a['v5_weights']

    s += np.float32(w[0]) * (
        (a['item_season_mask'] & (1 << season)) != 0
    )

    if activity > 0:
        s += np.float32(w[1]) * (
            a['item_activity_code'] == activity
        )

    s[seen] = -np.inf

    tail = source_history(
        u,
        a,
        n=CFG['tail']
    )

    s = (
        normalized_z(s)
        + np.float32(CFG['knn_weight']) * knn_prior(tail, a)
    )

    s[seen] = -np.inf

    return top_k(s, k), tail


# ============================================================
# LOAD PRODUCT CATALOG
# ============================================================

def load_catalog():

    for p in [
        CFG['articles_csv'],
        ROOT / 'dataset/data/articles_final.csv',
        ROOT / 'articles_final.csv'
    ]:

        if p and Path(p).is_file():

            with open(
                p,
                encoding='utf-8-sig',
                newline=''
            ) as f:

                return {
                    article_id10(r['article_id']): r
                    for r in csv.DictReader(f)
                }

    return {}


# ============================================================
# START SERVER
# ============================================================

def start():

    folder = Path(CFG['export_folder'])

    if not folder.is_absolute():
        folder = HERE / folder

    a = load_assets(folder)

    src = Path(
        a['_manifest']['checkpoint_sources']['recent90']
        .replace('\\', '/')
    ).name

    if '180' not in src:
        raise SystemExit(
            f'Checkpoint di aset ini "{src}", bukan Recent180. Lihat README.'
        )

    cat = load_catalog()

    img = (
        CFG['image_folder']
        or find_image_root(ROOT)
        or ROOT / 'dataset/data/images'
    )

    pics = PhotoResolver(img)

    # --------------------------------------------------------
    # PRODUCT ITEM
    # --------------------------------------------------------

    def item(i):

        aid = article_id10(
            a['item_ids'][int(i)]
        )

        m = cat.get(aid, {})

        return {
            'id': aid,
            'name': m.get('prod_name') or f'Artikel {aid}',
            'type': m.get('product_type_name', ''),
            'colour': m.get('colour_group_name', '')
        }

    # --------------------------------------------------------
    # HTTP HANDLER
    # --------------------------------------------------------

    class H(BaseHTTPRequestHandler):

        def send(self, code, body, kind='application/json'):

            if kind == 'application/json':
                body = json.dumps(body).encode()

            self.send_response(code)

            self.send_header(
                'Content-Type',
                kind
            )

            self.send_header(
                'Content-Length',
                str(len(body))
            )

            self.end_headers()

            self.wfile.write(body)

        # ----------------------------------------------------
        # GET REQUEST
        # ----------------------------------------------------

        def do_GET(self):

            url = urlparse(self.path)
            q = parse_qs(url.query)

            try:

                # HOME PAGE
                if url.path == '/':

                    return self.send(
                        200,
                        (HERE / 'index.html').read_bytes(),
                        'text/html; charset=utf-8'
                    )

                # HEADER FASHION
                if url.path == '/header-fashion':

                    p = HERE / 'img' / 'header-fashion.jpeg'

                    if not p.is_file():

                        return self.send(
                            404,
                            {'error': 'Header image not found'}
                        )

                    return self.send(
                        200,
                        p.read_bytes(),
                        mimetypes.guess_type(str(p))[0] or 'image/jpeg'
                    )

                # PRODUCT IMAGES
                if url.path.startswith('/img/'):

                    aid = url.path[5:]

                    p = pics.find(aid) if aid.isdigit() else None

                    if not p:

                        return self.send(
                            404,
                            {'error': 'no photo'}
                        )

                    return self.send(
                        200,
                        Path(p).read_bytes(),
                        mimetypes.guess_type(str(p))[0] or 'image/jpeg'
                    )

                # API META
                if url.path == '/api/meta':

                    return self.send(
                        200,
                        {
                            'activities': [
                                str(x) for x in a['activity_names']
                            ],
                            'demo': [
                                int(x) for x in a['demo_users']
                            ]
                        }
                    )

                # API RECOMMENDATION
                if url.path == '/api/recommend':

                    u = int(q['user'][0])

                    season = int(q['season'][0])

                    act = int(
                        q.get('activity', ['-1'])[0]
                    )

                    if not 0 <= u < a['_n_users']:

                        raise ValueError(
                            'Nomor member tidak ditemukan.'
                        )

                    if act < 0:

                        act = int(a['val_activity'][u])

                    ids, tail = recommend(
                        u,
                        season,
                        act,
                        a
                    )

                    return self.send(
                        200,
                        {
                            'activity': act,

                            'items': [
                                item(i) for i in ids
                            ],

                            'recent': [
                                item(i) for i in tail
                            ]
                        }
                    )

                # NOT FOUND
                return self.send(
                    404,
                    {'error': 'not found'}
                )

            except (ValueError, KeyError) as e:

                return self.send(
                    400,
                    {'error': str(e)}
                )

        def log_message(self, *args):
            pass

    # --------------------------------------------------------
    # RUN SERVER
    # --------------------------------------------------------

    server = ThreadingHTTPServer(
        ('127.0.0.1', 8600),
        H
    )

    print(
        'FashionLab jalan di http://localhost:8600 (Ctrl+C untuk berhenti)'
    )

    webbrowser.open(
        'http://localhost:8600'
    )

    server.serve_forever()


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    start()
