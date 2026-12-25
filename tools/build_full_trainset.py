"""Download trojblue/danbooru2025-metadata and rebuild the FULL train split
exactly per clean_data.ipynb + get_full_set.ipynb, writing ONLY
data/danbooru2025_train.parquet. The existing val parquet is never written;
its ids are additionally excluded from train as a disjointness guarantee,
and the reproduced val tail is compared against it as a diagnostic.

Download: 43 shards (~7.6 GB), processed streaming shard-by-shard into
data/danbooru2025_cleaned.parquet (reused if present; --rebuild-cleaned
forces a fresh download). Images are NOT downloaded (tags/metadata only).

    python tools/build_full_trainset.py            # bg-friendly, ~10-20 min
"""
import argparse, ast, json, sys, time, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

BASE = 'https://huggingface.co/datasets/trojblue/danbooru2025-metadata/resolve/main/data'
N_SHARDS = 43
KEEP_COLS = ['id', 'media_asset_created_at', 'score', 'rating', 'media_asset_file_size',
             'is_deleted', 'is_banned', 'is_flagged', 'is_pending',
             'image_width', 'image_height', 'media_asset_variants',
             'tag_string_general', 'tag_string_character', 'tag_string_copyright']
CLEAN_COLS = ['id', 'media_asset_created_at', 'score', 'rating', 'media_asset_file_size',
              'tag_string_general', 'tag_string_character', 'tag_string_copyright', 'image_url']

def get_360_url(variants):
    if not isinstance(variants, str):
        return None
    try:
        for v in ast.literal_eval(f'[{variants}]'):
            if v.get('type') == '360x360':
                return v.get('url')
    except Exception:
        return None
    return None

def build_cleaned(cleaned_path):
    t0 = time.time()
    tmp = Path('data/_shards_tmp'); tmp.mkdir(exist_ok=True)
    schema = None; writer = None; total = kept = 0
    for i in range(N_SHARDS):
        shard = tmp / f'train-{i:05d}-of-00043.parquet'
        if not shard.exists():
            url = f'{BASE}/train-{i:05d}-of-00043.parquet'
            print(f'[{i+1}/43] downloading {url}', flush=True)
            urllib.request.urlretrieve(url, shard)
        t = pq.read_table(shard, columns=KEEP_COLS)
        c = {n: t.column(n).to_pylist() for n in KEEP_COLS}
        idx = []
        for r in range(len(c['id'])):
            if (not c['is_deleted'][r] and not c['is_banned'][r] and not c['is_flagged'][r]
                    and not c['is_pending'][r] and c['score'][r] >= 10
                    and 50 * 1024 <= (c['media_asset_file_size'][r] or 0) <= 20 * 1024 * 1024
                    and c['image_width'][r] >= 224 and c['image_height'][r] >= 224):
                u = get_360_url(c['media_asset_variants'][r])
                if u:
                    idx.append((r, u))
        total += len(c['id']); kept += len(idx)
        if idx:
            rows = {n: [c[n][r] for r, _ in idx] for n in CLEAN_COLS if n != 'image_url'}
            rows['image_url'] = [u for _, u in idx]
            chunk = pa.table({n: rows[n] for n in CLEAN_COLS})
            if writer is None:
                schema = chunk.schema
                writer = pq.ParquetWriter(cleaned_path, schema, compression='zstd')
            writer.write_table(chunk)
        print(f'[{i+1}/43] rows={len(c["id"]):,} kept_cumulative={kept:,} elapsed={time.time()-t0:.0f}s', flush=True)
        shard.unlink(missing_ok=True)
    if writer: writer.close()
    print(f'cleaned: {kept:,}/{total:,} rows -> {cleaned_path}')

def build_train(cleaned_path, val_path, out_path):
    t = pq.read_table(cleaned_path)
    c = {n: t.column(n).to_pylist() for n in t.column_names}
    rows = [r for r in range(len(c['id'])) if c['score'][r] > 50]
    def tags_of(r):
        out = []
        for col in ('tag_string_general', 'tag_string_character', 'tag_string_copyright'):
            v = c[col][r]
            if v: out.extend(v.split())
        return out
    all_tags = [tags_of(r) for r in rows]
    counter = Counter(tg for tags in all_tags for tg in tags)
    keep = {tg for tg, n in counter.items() if n >= 100}
    print(f'score>50 rows={len(rows):,} vocab kept {len(keep):,}/{len(counter):,}')
    sel = [rows[i] for i, tags in enumerate(all_tags)
           if sum(tg in keep for tg in tags) >= 2]
    pos = {r: i for i, r in enumerate(rows)}
    sel_tags = [[tg for tg in all_tags[pos[r]] if tg in keep] for r in sel]
    order = np.random.RandomState(42).permutation(len(sel))
    sel = [sel[i] for i in order]; sel_tags = [sel_tags[i] for i in order]
    val_ids_existing = pq.read_table(val_path, columns=['id']).column('id').to_pylist()
    val_set = set(val_ids_existing)
    reproduced_val = [c['id'][r] for r in sel[-100_000:]]
    print(f'reproduced-val vs existing-val: set_overlap={len(set(reproduced_val) & val_set):,}/100,000 exact_order_match={reproduced_val == val_ids_existing}')
    train_idx = [i for i, r in enumerate(sel[:-100_000]) if c['id'][r] not in val_set]
    print(f'train rows before val-exclusion={len(sel)-100_000:,} after={len(train_idx):,}')
    out = {n: [c[n][sel[i]] for i in train_idx] for n in CLEAN_COLS}
    out['tags'] = [sel_tags[i] for i in train_idx]
    out['image_path'] = [f"data/images/danbooru2025_train/{c['id'][sel[i]]}.jpg" for i in train_idx]
    table = pa.table(out)
    pq.write_table(table, out_path, compression='zstd')
    tc = Counter(tg for tags in out['tags'] for tg in tags)
    print(f'wrote {out_path}: {table.num_rows:,} rows, {len(tc):,} tags, rarest={min(tc.values())}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rebuild-cleaned', action='store_true')
    ap.add_argument('--cleaned', default='data/danbooru2025_cleaned.parquet')
    ap.add_argument('--val', default='data/danbooru2025_val.parquet')
    ap.add_argument('--out', default='data/danbooru2025_train.parquet')
    args = ap.parse_args()
    if args.rebuild_cleaned or not Path(args.cleaned).exists():
        build_cleaned(args.cleaned)
    else:
        print(f'reusing existing {args.cleaned}')
    build_train(args.cleaned, args.val, args.out)

if __name__ == '__main__':
    main()
