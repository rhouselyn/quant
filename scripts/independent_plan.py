"""From pre-trade long fractions to actual stock orders and exposure-matched controls."""
import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed


def allocate(phase,arms,r,active,shares,scenarios):
    days = active.index[active]
    assert scenarios.index.equals(days) and days.is_unique
    candidates = []
    for name in arms:
        f = pd.Series(np.asarray(shares[name],float),index=days)
        assert f.between(0.,1.).all()
        proposed = book.decision(name,active,f.reindex(active.index,fill_value=0.),'tail')
        reference = book.decision('MATCH_'+name,active,f.mean(),'tail')
        np.testing.assert_allclose(proposed.long_target.sum(),reference.long_target.sum(),atol=1.e-12,rtol=0)
        candidates.extend([proposed,reference])
    # All candidate allocations are fixed before loading the reference decisions.
    a = pd.concat([fixed.controls(phase)[0],*candidates],ignore_index=True)
    targets = [book.orders(r,v).assign(arm=k) for k,v in a.groupby('arm',sort=False)]
    return dict(allocation=a,intents=pd.concat(targets,ignore_index=True),
                scenarios=scenarios.rename_axis('date').reset_index())


def report(arms,frames):
    a = frames['allocation']
    g = a[a.long_target+a.short_target>0].pivot(index='date',columns='arm',values='short_target')
    return {name:dict(active=len(g),mean_short=float(g[name].mean()),
                full_short=int(g[name].eq(1.).sum()),any_short=int(g[name].gt(0.).sum()),
                split=int(g[name].between(0.,1.,inclusive='neither').sum()),
                changes=int(g[name].diff().iloc[1:].ne(0.).sum()),
                old_different=int(g[name].ne(g.BASE).sum())) for name in arms}
