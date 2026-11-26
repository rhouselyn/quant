import json
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from dataset_acceptance import acceptance, research_progress


def test_proxy_completion_requires_successful_job_and_published_artifacts(tmp_path):
    batch=tmp_path/'standard_v1'
    report=batch/'report_initial'
    report.mkdir(parents=True)
    state=batch/'queue/state'
    state.mkdir(parents=True)
    (state/'report_initial.json').write_text(json.dumps({'state':'done'}))
    for name in ('metrics.csv','paired.csv','weekly.parquet','yearly.csv','trade_events.parquet','report.md'):
        (report/name).write_text('fixture')
    (report/'summary.json').write_text(json.dumps({'members':{'B0':{}},'coverage':{'test':{'weeks':297}}}))
    pd.DataFrame([dict(phase='test',coverage_scope='full_calendar',weeks=297,portfolio='B0')]).to_csv(report/'metrics.csv',index=False)
    pd.DataFrame(columns=['date','phase','portfolio','net']).to_parquet(report/'weekly.parquet')
    pd.DataFrame(columns=['date','phase','portfolio','filled']).to_parquet(report/'trade_events.parquet')
    assert research_progress(tmp_path)['status']=='proxy_evaluated_strict_unverified'
    pd.DataFrame([dict(phase='test',coverage_scope='full_calendar',weeks=200,portfolio='B0')]).to_csv(report/'metrics.csv',index=False)
    assert research_progress(tmp_path)['status']=='not_verified'
    (report/'paired.csv').unlink()
    assert research_progress(tmp_path)['status']=='not_verified'


def test_new_acceptance_preserves_history_and_does_not_promote_software_gates(tmp_path):
    root=tmp_path/'evidence'; root.mkdir()
    data=tmp_path/'data'; data.mkdir()
    (root/'gates').mkdir()
    for name in ('G_CAUSAL','G_LEDGER'):
        (root/'gates'/f'{name}.json').write_text(json.dumps({'pass':False,'software_fixture_pass':True}))
    (root/'report.md').write_text('historical report')
    before={p:p.read_bytes() for p in (root/'gates').glob('*.json')}
    out=tmp_path/'acceptance'
    result=acceptance(root,data,out)
    assert result['status']=='INCOMPLETE'
    assert result['formal_return_experiment']=='strict_not_run'
    assert (root/'report.md').read_text()=='historical report'
    assert all(p.read_bytes()==value for p,value in before.items())
    assert (out/'acceptance.json').is_file()
