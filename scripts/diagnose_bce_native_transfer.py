"""Read-only fixed-5% BCE diagnostics; no fitting, selection or new trading rules."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from attention_followup import LegPool

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT/'outputs/p6_linear_native_bce443_v1'
OUT = ROOT/'outputs/bce_native_transfer_diagnosis_v1'
SIGNAL = ROOT/'outputs/bce_final_audit_v1/complete_calendar_signals.csv'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def stats(logit, target):
    return dict(weeks=len(target), label_long=float(target.mean()),
        predict_long=float((logit>0).mean()), accuracy=float(((logit>0)==target).mean()),
        auc=float(roc_auc_score(target, logit)),
        bce=float(np.mean(np.logaddexp(0, logit)-target*logit)))


def main():
    torch.set_num_threads(4)
    lock=json.loads((PARENT/'validation_lock.json').read_text(encoding='utf8'))
    dates=json.loads((PARENT/'dates.json').read_text(encoding='utf8'))
    signals=pd.read_csv(PARENT/'signals.csv', parse_dates=['date'])
    sources=[Path(__file__), ROOT/'scripts/attention_followup.py',
        PARENT/'validation_lock.json', PARENT/'dates.json', PARENT/'signals.csv', SIGNAL]
    rows=[]; stored={}
    for family in ('native','old443'):
        arm=family+'_fixed5'
        with np.load(PARENT/f'{family}_s42_data.npz') as cache:
            targets={phase:(cache[key]>0).copy() for phase,key in
                (('train','y'),('validation','vy'),('test','hy'))}
        stored[family]=targets
        for phase,key in (('train','base'),('validation','vx'),('test','hx')):
            predictions=[]
            for seed in (42,43,44):
                row=next(r for r in lock['selections'] if r['arm']==arm and r['encoder_seed']==seed)
                path=Path(row['path']); assert sha(path)==lock['heads'][str(path)]
                data=PARENT/f'{family}_s{seed}_data.npz'; sources.extend((path,data))
                cp=torch.load(path,map_location='cpu',weights_only=True)
                head=LegPool(False).eval(); head.load_state_dict(cp['state'])
                with np.load(data) as cache, torch.inference_mode():
                    predictions.append(head((torch.from_numpy(cache[key])-cp['mu'])/cp['sd']).flatten().numpy())
            logit=np.mean(predictions,axis=0); target=targets[phase]
            assert len(target)==len(dates[phase])
            if phase!='train':
                ref=signals.loc[signals.phase.eq(phase)].set_index('date').reindex(pd.to_datetime(dates[phase]))[arm]
                np.testing.assert_allclose(logit,ref,rtol=0,atol=1e-6)
                np.testing.assert_array_equal(logit>0,ref.to_numpy()>0)
            rows.append(dict(family=family,phase=phase,**stats(logit,target)))
            if phase=='test': stored[family]['logit']=logit
    agreement=pd.DataFrame([dict(phase=phase, agreement=float(np.mean(stored['native'][phase]==stored['old443'][phase])))
        for phase in ('train','validation','test')])
    old=pd.read_csv(SIGNAL,parse_dates=['date']).set_index('date').reindex(pd.to_datetime(dates['test'])).fixed_5.to_numpy()
    assert np.isfinite(old).all()
    common=pd.DataFrame([dict(source=name,**stats(logit,stored['native']['test'])) for name,logit in
        (('old473_transferred',old),('old443_transferred',stored['old443']['logit']),('native443',stored['native']['logit']))])
    OUT.mkdir(parents=True,exist_ok=True)
    for name,frame in (('phase_stats',pd.DataFrame(rows)),('label_agreement',agreement),('same_new_target',common)):
        frame.to_csv(OUT/f'{name}.csv',index=False)
    (OUT/'complete.json').write_text(json.dumps(dict(status='complete',read_only=True,
        inputs={str(path):sha(path) for path in sorted(set(sources))},
        outputs={str(path):sha(path) for path in OUT.glob('*.csv')}),indent=2)+'\n',encoding='utf8')
    print(common.to_string(index=False))


if __name__=='__main__':
    main()
