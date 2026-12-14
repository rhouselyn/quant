"""Recover direct B0 ranks and validate P6 fold identities. No training."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

from hybrid_persistent import BASE, O, OUT, P6, SEEDS, cached, publish, read, save, sha

SNAP = O/'dataset_v2/snapshots/BQ_F0_r2'
YEARS = (2010, 2014)
KEY = ['date','symbol']


def paths(seed):
    b = O/'rolling_anchor_rerank_v1' if seed == 42 else O/'rolling_anchor_seeds_v1'/f'seed{seed}'
    return b/'B0/vectors/train.json', P6/'P6_MUON_SQRELU'/f'seed{seed}'


def inputs():
    bm = O/'linear_seed_ensemble_v1/input_manifest.json'
    pm = P6/'oof_manifest.json'
    bh, ph = read(bm), read(pm)
    files = [bm, pm, BASE, *(SNAP/f for f in ('weekly.parquet','universe.csv','market_features.csv','manifest.json'))]
    for f in (BASE, SNAP/'weekly.parquet'):
        assert bh[str(f)] == sha(f), f
    for seed in SEEDS:
        b, p = paths(seed)
        src, lock = p/'oof_source.parquet', p/'validation_lock.json'
        assert bh[str(b)] == sha(b) and ph[str(src)] == sha(src) == read(lock)['input_hashes']['oof']
        files.extend([b, src, lock])
        for i, y in enumerate(YEARS):
            m = read(b)['models'][i]
            meta, scores = p/f'oof_{y}.json', p/f'oof_{y}.parquet'
            assert sha(meta) == ph[str(meta)] and sha(scores) == ph[str(scores)] == read(meta)['sha256']
            files.extend([meta, scores])
            run = p/f'encoder{y}/runs/research_P6_MUON_SQRELU_F0_s{seed}_a1'
            for r, hashes, suffix in ((Path(m['run']), m, '_sha256'), (run, read(meta)['identity'], '')):
                for k, file in [('checkpoint','epoch_8.pt'),('preprocessing','preprocessing.json'),('config','config.yaml')]:
                    assert sha(r/file) == hashes[k+suffix], r/file
                    files.append(r/file)
                cfg = yaml.safe_load((r/'config.yaml').read_text(encoding='utf8'))
                assert cfg['seed'] == seed and cfg['fit_cutoff'] == m['cutoff'] and int(m['cutoff'][:4]) == y
    return files


def check_p6(base):
    cols = ['amount','ret1','ret5','ret20','vol20','long_r','short_r','decision_at','label_available_at','fold_cutoff']
    for seed in SEEDS:
        _, p = paths(seed)
        f = pd.read_parquet(p/'oof_source.parquet').set_index(KEY).sort_index()
        pd.testing.assert_frame_equal(base[cols], f[cols], check_dtype=False, check_exact=True)
        assert f.encoder_score.notna().equals(base.score.notna())
        for y in YEARS:
            raw = pd.read_parquet(p/f'oof_{y}.parquet').set_index(KEY).sort_index()
            g = f.loc[f.fold_cutoff.dt.year.eq(y),'encoder_score'].dropna()
            assert raw.index.equals(g.index)
            np.testing.assert_array_equal(raw.encoder_score, g)
            assert list(g.index.levels[0].intersection(g.index.get_level_values(0)).strftime('%Y-%m-%d')) == read(p/f'oof_{y}.json')['identity']['days']
    print('P6 fold and feature checks passed')


def infer(model, data, cfg, days):
    import torch
    from quant_mvp.hierarchy_engine import make_batch
    dates, symbols = pd.DatetimeIndex(data[6]), pd.Index(data[7])
    rows = []
    with torch.inference_mode():
        for start in range(0, len(days), 4):
            ts = dates.get_indexer(days[start:start+4])
            assert (ts >= 0).all()
            _, z, score, _ = model(*make_batch(data, ts, cfg, 'cpu'))
            torch.testing.assert_close(model.score(z).squeeze(-1), score)
            for j, t in enumerate(ts):
                mask = data[4][t]
                rows.append(pd.DataFrame(dict(date=dates[t], symbol=symbols[mask], score=score[j,mask].numpy())))
            if start % 40 == 0:
                print(cfg['seed'], days[start], start, len(days), flush=True)
    return pd.concat(rows, ignore_index=True)


def main(stage):
    import torch
    from quant_mvp.financial_return import build_model
    from quant_mvp.hierarchy_data import arrays
    torch.set_num_threads(4)
    base = pd.read_parquet(BASE).set_index(KEY).sort_index()
    assert base.index.is_unique and (base.decision_at >= base.fold_cutoff).all()
    assert base.index.get_level_values('date').nunique() == 410
    smoke = stage == 'preflight'
    if smoke:
        check_p6(base)
    stats = []
    for i, year in enumerate(YEARS):
        ref = base.loc[base.fold_cutoff.dt.year.eq(year),'score'].dropna()
        days = ref.index.get_level_values(0).unique()
        if smoke:
            days = days[:4]
            ref = ref.loc[ref.index.get_level_values(0).isin(days)]
        for seed in SEEDS:
            run = Path(read(paths(seed)[0])['models'][i]['run'])
            cfg = yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
            cfg.update(cache_path=str(SNAP/'weekly.parquet'),market_path=str(SNAP/'market_features.csv'),
                       universe_path=str(SNAP/'universe.csv'),scores_only=True,
                       frozen_preprocessing=read(run/'preprocessing.json'))
            if seed == 42:
                data = arrays(cfg)
                template = cfg
            else:
                for key in ('feature_names','context_lengths','fit_cutoff','frozen_preprocessing','train_end'):
                    assert cfg[key] == template[key], key
            model = build_model(cfg, data[8], data[9]).to('cpu').eval()
            model.load_state_dict(torch.load(run/'epoch_8.pt',map_location='cpu',weights_only=True))
            model.requires_grad_(False)
            file = OUT/f'b0_{seed}_{year}.parquet'
            def compute():
                return infer(model, data, cfg, days)
            if smoke:
                got = compute()
                pd.testing.assert_frame_equal(got, compute(), check_exact=True)
            else:
                got = cached(file, compute)
            s = got.set_index(KEY).sort_index().score
            assert s.index.equals(ref.index) and np.isfinite(s).all()
            row = dict(seed=seed, year=year, rows=len(s), weeks=len(days))
            if seed == 42:
                error = float((s-ref).abs().max())
                print('seed42 maximum error',error)
                assert error <= 1e-4
                def top(v):
                    return v.groupby(level=0).rank(ascending=False,method='first') <= 20
                row.update(error=error, top20_swaps=int((top(s) != top(ref)).sum()//2))
            if not smoke:
                row.update(sha256=sha(file))
            stats.append(row)
            print(row, flush=True)
        del data
    save(OUT/f'{stage}.json', stats)


if __name__ == '__main__':
    if sys.argv[1] == 'publish':
        publish(Path(__file__), sys.argv[2], inputs, dict(preflight=['preflight.json'],
            restore=['restore.json']+[f'b0_{s}_{y}.parquet' for s in SEEDS for y in YEARS]),
            ['hybrid_benchmark_a001_validation','pure_hybrid_rosters_a001_history'],package=True)
    else:
        assert sys.argv[1] in ('preflight','restore')
        main(sys.argv[1])
