"""Pure diagnostics for a fixed set of restarts. Never select a trial."""
import numpy as np
import pandas as pd

import paired_head_audit as paired

IDS = tuple(range(1,40))
SLOTS = ('selected','last')
FAMILIES = ('fresh','paired')
GROUP = ['slot','init','weeks','fee']


def assemble(tab):
    parts = []
    if set(tab.family)!=set(FAMILIES):
        raise ValueError('need true and shuffled training')
    for family in FAMILIES:
        u = tab[tab.family==family].set_index(GROUP,verify_integrity=True).sort_index()
        parts.append(u)
    actual,control = parts
    assert actual.index.equals(control.index)
    cols = [c for c in actual if c.startswith(('old_','new_'))]
    return actual.drop(columns=['family']).join(
        control[cols].add_prefix('shuffled_'),validate='one_to_one'
    ).assign(root_gain=actual.new_bp-control.new_bp,bce_gain=actual.old_bp-control.old_bp).reset_index()


def stats(v):
    values = np.asarray(v,float)
    assert np.isfinite(values).all() and len(values)==39
    return {key:float(np.quantile(values,p)) for key,p in [('lo',.05),('med',.5),('hi',.95)]}


def training(table,model):
    assert model in ('root','bce')
    m = model+'_gain'
    out = {}
    for n,g in table.groupby('weeks'):
        pivot = g.pivot(index='init',columns='fee',values=m)
        assert pivot.index.tolist()==list(IDS) and pivot.columns.tolist()==[10,30] and not pivot.isna().any().any()
        same = [int(k) for k,v in pivot.iterrows() if v.min()>1.e-10]
        delta = {str(f):stats(pivot[f]) for f in pivot}
        out[str(n)] = dict(passed=len(same)>=26 and all(x['med']>0. for x in delta.values()),
                           wins=same,distribution=delta)
    assert set(out)=={'153','255','295'}
    return dict(passed=all(q['passed'] for q in out.values()),windows=out)


def evaluate(evidence):
    if len(evidence)!=len(SLOTS)*3*2*39 or set(evidence.slot)!=set(SLOTS):
        raise ValueError('complete paired study required')
    details = {}
    for slot,g in evidence.groupby('slot'):
        q = paired.aggregate(g)
        details[slot] = dict(substitution=q,root=training(g,'root'),bce=training(g,'bce'))
    return details
