"""Run one already settled, frozen ROOT decision. Does not read target or outcome files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import root_week as week
import root_slim as slim


def read(p):
    return slim.parse(p.read_text(encoding='utf-8-sig'))


def verified(path,digest):
    with path.open('rb') as source:
        if hashlib.file_digest(source,'sha256').hexdigest()!=digest:
            raise ValueError('incorrect digest for '+path.name)
    return path


def inputs(root,date):
    if slim.as_day(date)>week.FINAL:
        raise ValueError('the archive only exposes settled examples through '+week.FINAL)
    archive = root/'docs/evidence/20261214_day_root'
    hashes = read(archive/'archive.json')
    manifest = read(verified(archive/'manifest.json',hashes['manifest.json']))
    summary = read(verified(archive/'summary.json',hashes['summary.json']))
    sessions = read(verified(archive/'sessions.json',hashes['sessions.json']))
    if hashes['sessions.json']!=summary['files']['sessions.json'] or date not in sessions:
        raise ValueError('not a frozen decision week')
    out = root/'outputs'
    folder = out/'day_root_v1'/manifest['attempt']
    lib = out/'december_book_v1/a002/old/builder/src'
    for f in ('root_session','root_week','historical_inputs','root_slim','root_jack'):
        verified(Path(__file__).resolve().with_name(f+'.py'),manifest['files'][str(folder/'source'/(f+'.py'))])
    for p in (lib/'quant_mvp').rglob('*.py'):
        verified(p,manifest['files'][str(p)])
    for s in week.S:
        for name in ('config.yaml','best.pt'):
            p = week.params(out,s)/name
            verified(p,manifest['files'][str(p)])
    observation = verified(folder/'sessions'/(date+'.npz'),sessions[date])
    data = week.load(observation)
    if data[0]['date']!=date:
        raise ValueError('slice date mismatch')
    return data,slim.weights(out/'root_kit_v1/a001/weights'),out,lib


def run(root,date,arm,include=False):
    if arm not in week.ARMS:
        raise ValueError('unsupported research rule')
    result = week.infer(*inputs(root,date))
    rows = result['targets'][arm]
    reply = dict(date=result['date'],arm=arm,active=result['active'],long=sum(r['weight'] for r in rows if r['side']==1),
                 short=sum(r['weight'] for r in rows if r['side']==-1),positions=len(rows))
    if result['active']:
        d,f = result['decision'],result['facts']
        reply.update(score=d['score'],main_long=d['main_long'],heads=d['heads'],flips=d['flips'],
                     slow_signed=f['slow_signed'],five=f['five'],twenty=f['twenty'],
                     loss=f['loss'],budget=f['budget'],protection=f['protect'][arm])
    if include:
        reply['targets'] = rows
    return reply


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--date',required=True)
    cli.add_argument('--arm',choices=week.ARMS,default='SPLIT')
    cli.add_argument('--positions',action='store_true',help='also print the historical weights')
    opts = cli.parse_args()
    try:
        answer = run(Path(__file__).resolve().parents[1],opts.date,opts.arm,opts.positions)
        print(json.dumps(answer,allow_nan=False,ensure_ascii=False,indent=2))
    except (KeyError,OSError,ValueError,RuntimeError,IndexError,TypeError) as exc:
        cli.error(str(exc))


if __name__=='__main__':
    main()
