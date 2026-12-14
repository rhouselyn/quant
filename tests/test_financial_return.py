import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from quant_mvp.financial_return import (FinancialReturnModel, MIXTURE, NORMAL, VERSION,
    build_model, date_mean_nll, financial_statistics, log_density, training_anchors)
from quant_mvp.financial_scoring import (fuse_probability_epochs, fuse_probability_seeds,
    probability_diagnostics, validate_predictions)
from quant_mvp.hierarchy_data import MARKET_FEATURES, arrays
from quant_mvp import hierarchy_engine as engine
from test_training_resume import tiny_training, assert_tree_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import score_dataset_standard as scorer
from r1111_common import sha256


def config(**changes):
    return dict(model_type='financial_return_v1', temporal_encoder='attn', n_features=4,
                d_model=8, embedding_dim=8, n_layers=1, temporal_heads=2, dropout=0., seed=42,
                encoder_chunk_size=16, lookback=4, temporal_horizon=2, common_training_horizon=5,
                train_end=16, **changes)


def prep(cfg):
    rng = np.random.default_rng(3)
    y = rng.normal(0, .03, (24, 12)).astype('float32')
    mask = np.ones_like(y, dtype=bool)
    return dict(financial_return=financial_statistics(cfg, y, mask, mask,
                pd.date_range('2017-10-06', periods=24, freq='W-FRI')))


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('variant,expected', [('decomposed_state',7088),
    ('decomposed_no_mean_state',7088), ('flat_state',6928)])
def test_exact_parameter_budget(variant, expected):
    cfg = config(mean_variant=variant)
    cfg.update(d_model=128, embedding_dim=128, temporal_heads=4)
    model = build_model(cfg, np.arange(12)//6, prep(cfg))
    assert sum(p.numel() for n,p in model.named_parameters()
               if not n.startswith(('encoder.', 'final_norm.'))) == expected


def test_attention_sink_config_reaches_financial_encoder():
    cfg = config(attention_sink_token=True)
    model = build_model(cfg, np.arange(12)//6, prep(cfg))
    assert model.encoder.sink_token.shape == (1, 1, cfg['d_model'])


def test_market_history_causal_batch_and_frozen_adaln(tmp_path):
    t = 10
    cfg = config()
    data = (np.ones((15,12,4), dtype=np.float32), None, None,
            np.arange(90, dtype=np.float32).reshape(15,6), np.ones((15,12), dtype=bool))
    stats, ids = prep(cfg), np.arange(12)//6
    def model(**kw):
        torch.manual_seed(42)
        return build_model(dict(cfg, **kw), ids, stats).eval()
    # make_batch also accepts the standard no-daily data slots.
    data += (None,) * 7
    base_batch = engine.make_batch(data, [t], cfg, 'cpu')
    history_batch = engine.make_batch(data, [t], dict(cfg, market_history='gru'), 'cpu')
    torch.testing.assert_close(history_batch[2][0], torch.from_numpy(data[3][t-7:t+1]))
    gru = model(market_history='gru')
    checkpoint = tmp_path/'runs/parent/epoch_8.pt'
    checkpoint.parent.mkdir(parents=True)
    torch.save(gru.state_dict(), checkpoint)
    sidecar = tmp_path/'scores/parent/validation.json'
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps({'checkpoint_sha256':{'8':sha256(checkpoint)}}))
    frozen = dict(market_history_checkpoint=str(checkpoint))
    adaln = model(market_history='adaln', **frozen)
    terminal = model(market_history='gru', **frozen)
    params = ('market_head.2.weight', 'alpha_head.weight', 'market_gain')
    base = model()
    for m in (base, gru, adaln, terminal):
        with torch.no_grad():
            for name, p in m.named_parameters():
                if name in params:
                    p.fill_(.2)
    expected = base(*base_batch)['mu_log']
    for m in (model(market_history='summary'), gru, adaln, terminal):
        with torch.no_grad():
            for name, p in m.named_parameters():
                if name in params:
                    p.fill_(.2)
        got = m(*history_batch)['mu_log']
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        got.square().sum().backward()
        assert m.market_history_projection.weight.grad.abs().sum() > 0
    torch.testing.assert_close(adaln.market_gru(history_batch[2])[1], terminal.market_gru(history_batch[2])[1])
    assert all(p.grad is None and not p.requires_grad for p in adaln.market_gru.parameters())


def test_decomposition_mask_permutation_singleton_and_state():
    cfg = config()
    ids = np.array([0]*6+[1]*5+[9])
    model = build_model(cfg, ids, prep(cfg)).eval()
    with torch.no_grad():
        for p in (model.market_head[-1].weight, model.industry_head[-1].weight,
                  model.alpha_head.weight, model.market_gain, model.industry_gain, model.alpha_gain):
            p.normal_()
    x = torch.randn(3,12,4,4)
    mask = torch.ones(3,12,dtype=torch.bool)
    mask[1,6:]=False
    mask[2]=False
    x[~mask] = float('nan')
    market = torch.randn(3,6)
    result = model(x,None,market,mask)
    assert torch.isnan(result['mu_log'][~mask]).all()
    for t in (0,1):
        keep=mask[t]
        mu=result['mu_log'][t,keep]
        torch.testing.assert_close(mu, sum(result[k][t,keep] for k in ('market_log','industry_log','alpha_log')))
        torch.testing.assert_close(result['industry_log'][t,keep].mean(),mu.new_zeros(()),atol=1e-7,rtol=0)
        for group in result['effective_group'][t,keep].unique():
            group_mask=keep & result['effective_group'][t].eq(group)
            torch.testing.assert_close(result['alpha_log'][t,group_mask].mean(),mu.new_zeros(()),atol=1e-7,rtol=0)
    assert result['alpha_log'][0,-1] == 0
    changed=model(x,None,market+1,mask)
    assert not torch.allclose(result['alpha_log'][0,:6],changed['alpha_log'][0,:6])
    perm=torch.randperm(12)
    permuted=copy.deepcopy(model)
    permuted.industry_ids=model.industry_ids[perm]
    alternate=permuted(x[:,perm],None,market,mask[:,perm])
    torch.testing.assert_close(alternate['mu_log'],result['mu_log'][:,perm],equal_nan=True)
    with pytest.raises(ValueError,match='nonfinite'):
        model(x,None,market.fill_(float('nan')),mask)


def test_state_zero_initialization_and_two_step_gradients():
    cfg=config()
    state=build_model(cfg,np.arange(12)//6,prep(cfg))
    parent=build_model(dict(cfg,mean_variant='decomposed_no_mean_state'),np.arange(12)//6,prep(cfg))
    parent.load_state_dict(state.state_dict())
    x,market,mask=torch.randn(2,12,4,4),torch.randn(2,6),torch.ones(2,12,dtype=torch.bool)
    torch.testing.assert_close(state(x,None,market,mask)['mu_log'],parent(x,None,market,mask)['mu_log'])
    opt=torch.optim.AdamW(state.parameters(),lr=.01)
    target=torch.randn(2,12)*.1
    for _ in range(2):
        opt.zero_grad()
        loss=date_mean_nll(state(x,None,market,mask),target,mask)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in state.parameters() if p.grad is not None)
        opt.step()
    assert state.market_gain.grad.abs().sum()>0
    assert state.state_projection.weight.grad.abs().sum()>0
    assert state.encoder.input_proj[0].weight.grad.abs().sum()>0


@pytest.mark.parametrize('family',[NORMAL,MIXTURE])
def test_nll_reference_date_weight_jacobian_and_gradients(family):
    y=torch.tensor([[.01,.4,float('nan')],[-.02,float('nan'),float('nan')]],dtype=torch.float64)
    mu=torch.zeros_like(y,requires_grad=True)
    scale=torch.full_like(y,.05,requires_grad=True)
    keep=torch.isfinite(y)
    output=dict(mu_log=mu,scale_log=scale,available=torch.ones_like(keep))
    loss=date_mean_nll(output,y,keep,family)
    if family==NORMAL:
        reference=torch.distributions.Normal(mu[keep],scale[keep]*math.sqrt(1.8)).log_prob(y[keep])
    else:
        components=torch.distributions.Normal(mu[keep][:,None],scale[keep][:,None]*torch.tensor([1.,3.]))
        reference=torch.logsumexp(components.log_prob(y[keep][:,None])+torch.tensor([.9,.1],dtype=torch.float64).log(),-1)
    torch.testing.assert_close(loss,-(reference[:2].mean()+reference[2])/2)
    assert torch.autograd.gradcheck(lambda m,s:date_mean_nll(dict(output,mu_log=m,scale_log=s),y,keep,family),
                                   (mu,scale))
    ref=.034
    torch.testing.assert_close(log_density(y[keep]/ref,mu[keep]/ref,scale[keep]/ref,family)-math.log(ref),
                               log_density(y[keep],mu[keep],scale[keep],family))
    assert date_mean_nll(output,y,torch.zeros_like(keep),family) is None
    assert not torch.equal(loss,date_mean_nll(output,y.clamp(-.25,.25),keep,family))


def test_statistics_only_train_anchors_and_frozen_scores():
    cfg=config()
    rng=np.random.default_rng(1)
    y=rng.normal(size=(24,12)).astype('float32')
    keep=np.ones_like(y,dtype=bool)
    dates=pd.date_range('2010-01-01',periods=24,freq='W-FRI')
    first=financial_statistics(cfg,y,keep,keep,dates)
    assert len(first['train_dates'])==7
    y[16:]=1e5
    assert first==financial_statistics(cfg,y,keep,keep,dates)
    assert financial_statistics(dict(cfg,scores_only=True,frozen_preprocessing={'financial_return':first}),
                                None,None,None,None)==first
    with pytest.raises(ValueError,match='frozen'):
        financial_statistics(dict(cfg,scores_only=True),None,None,None,None)
    with pytest.raises(ValueError,match='incompatible'):
        build_model(dict(cfg,temporal_weight=.1),np.arange(12),prep(cfg))
    for option in (dict(time_half_life_years=5),dict(price_volume_quality='observed')):
        with pytest.raises(ValueError,match='D3/D4'):
            build_model(dict(cfg,**option),np.arange(12),prep(cfg))


def probability_frame():
    rows=[]
    for e,mu in [(1,-.02),(2,.04),(3,.01)]:
        for i in range(4):
            rows.append(dict(date=pd.Timestamp('2018-01-05'),symbol=f'S{i}',epoch=e,
                score=mu+i*.005,mu_log=mu+i*.005,scale_log=.03,available=True,effective_group=0,
                distribution_family=MIXTURE,distribution_version=VERSION,
                market_log=mu,industry_log=0.,alpha_log=i*.005))
    return pd.DataFrame(rows)


def test_density_fusion_moments_intervals_and_missing_member_rejection(tmp_path):
    frame=probability_frame()
    validate_predictions(frame)
    fused=fuse_probability_epochs(frame,[1,2,3],'P3')
    assert fused.mu_log.iloc[0]==pytest.approx(.01)
    assert fused.variance_log.iloc[0]==pytest.approx(1.8*.03**2+np.var([-.02,.04,.01]))
    assert len(fused.component_mu.iloc[0])==6
    ensemble=fuse_probability_seeds([fused,fused])
    np.testing.assert_allclose(ensemble.variance_log,fused.variance_log)
    labels=fused[['date','symbol']].assign(realized_return=fused.mu_log)
    obs,daily=probability_diagnostics(fused,labels)
    np.testing.assert_allclose(obs.pit,.5,atol=1e-10)
    assert daily.coverage90.iloc[0]==1 and (obs.width90>obs.width50).all()
    expected=np.mean([np.exp(m)*(.9*np.exp(.03**2/2)+.1*np.exp(9*.03**2/2))-1 for m in [-.02,.04,.01]])
    assert obs.expected_simple_return.iloc[0]==pytest.approx(expected)
    fused.to_parquet(tmp_path/'density.parquet',index=False)
    reread=pd.read_parquet(tmp_path/'density.parquet')
    np.testing.assert_allclose(probability_diagnostics(reread,labels)[0].nll,obs.nll)
    with pytest.raises(ValueError,match='candidates'):
        fuse_probability_epochs(frame.iloc[1:],[1,2,3])


@pytest.mark.parametrize('variant,family,objective',[
    ('decomposed_state',MIXTURE,'date_mean_nll'),('decomposed_state',NORMAL,'date_mean_nll'),
    ('decomposed_no_mean_state',NORMAL,'date_mean_nll'),('flat_state',NORMAL,'date_mean_nll'),
    ('decomposed_state',NORMAL,'faithful_mean_nll'),('decomposed_state',MIXTURE,'faithful_mean_nll'),
    ('decomposed_state',NORMAL,'faithful_group_pairs'),
    ('decomposed_state',NORMAL,'faithful_gap_pairs')])
def test_synthetic_training_and_probability_restore(tiny_training,tmp_path,monkeypatch,variant,family,objective):
    cfg,data=tiny_training
    pair = objective in ('faithful_group_pairs', 'faithful_gap_pairs')
    cfg=dict(cfg,model_type='financial_return_v1',mean_variant=variant,distribution_family=family,
             score_weight=0.,rankic_weight=0.,temporal_weight=0.,epochs=2,common_training_horizon=5,
             loss='faithful_mean_nll' if pair else objective,within_group_pair_weight=.1 if pair else 0.)
    if objective == 'faithful_gap_pairs':
        cfg['within_group_pair_gap_weighted'] = True
    cfg.pop('augmentation');cfg.pop('augmentation_groups')
    data[9]['financial_return']=financial_statistics(cfg,data[1],data[2],data[4],data[6])
    whole,resumed=tmp_path/'whole',tmp_path/'resumed'
    engine.train(cfg,whole,defer_test=True,device='cpu')
    save=engine.save_training_state
    def interrupt(*args,**kwargs):
        save(*args,**kwargs)
        if args[7]==1: raise RuntimeError('power interruption')
    monkeypatch.setattr(engine,'save_training_state',interrupt)
    with pytest.raises(RuntimeError,match='power'):
        engine.train(cfg,resumed,defer_test=True,device='cpu')
    monkeypatch.setattr(engine,'save_training_state',save)
    (resumed/'newest.pt').write_bytes(b'torn')
    (resumed/'validation_predictions.parquet').write_bytes(b'torn')
    engine.train(cfg,resumed,defer_test=True,resume=resumed,device='cpu')
    a=torch.load(whole/'training_state.pt',weights_only=True)
    b=torch.load(resumed/'training_state.pt',weights_only=True)
    for key in ('model','optimizer','teacher','best_model','torch_rng','numpy_rng','python_rng'):
        assert_tree_equal(a[key],b[key])
    assert a['teacher'] is None
    actual=pd.read_parquet(resumed/'validation_predictions.parquet')
    validate_predictions(actual,cfg)
    pd.testing.assert_frame_equal(actual,pd.read_parquet(whole/'validation_predictions.parquet'),check_exact=True)
    history=pd.read_csv(whole/'training_metrics.csv')
    assert np.isfinite(history.nll_loss).all() and np.isfinite(history.val_nll).all()
    if objective in ('faithful_mean_nll','faithful_group_pairs'):
        assert (history.mean_half_mse_standardized>=0).all()
        np.testing.assert_allclose(history.loss,history.training_objective_loss)
    assert history.temporal_loss.eq(0).all()
    assert scorer.financial_run_identity(whole,cfg,data[9])['score_semantics']==('residual_decision_log_scale' if cfg.get('decision_residual_head') else 'conditional_mean_log_return')
    corrupted=copy.deepcopy(data[9]);corrupted['financial_return']['s_ref']*=2
    with pytest.raises(ValueError,match='preprocessing'):
        scorer.financial_run_identity(whole,cfg,corrupted)


@pytest.mark.parametrize('objective,decision', [('date_mean_nll',False),('faithful_mean_nll',False),('faithful_mean_nll',True)])
def test_array_and_scoring_cli_use_frozen_statistics_without_label_access(tmp_path,objective,decision):
    import yaml
    import run_weekly_architecture as entry
    rng=np.random.default_rng(2)
    dates=pd.date_range('2017-09-08',periods=24,freq='W-FRI')
    symbols=[f'S{i:02}' for i in range(12)]
    frame=pd.MultiIndex.from_product([dates,symbols],names=['date','symbol']).to_frame(index=False)
    for k in ['a','b','c','d']: frame[k]=rng.normal(size=len(frame))
    frame['observed']=True
    frame.to_parquet(tmp_path/'weekly.parquet',index=False)
    labels=frame[['date','symbol']].assign(ret=rng.normal(0,.03,len(frame)),valid=True)
    labels['label_available_at']=(labels.date+pd.Timedelta(days=10)).dt.tz_localize('Asia/Shanghai')
    labels.to_parquet(tmp_path/'labels.parquet',index=False)
    pd.DataFrame({'date':dates}).to_parquet(tmp_path/'sessions.parquet',index=False)
    market=pd.DataFrame(rng.normal(size=(24,6)),columns=MARKET_FEATURES).assign(date=dates)
    market.to_csv(tmp_path/'market_features.csv',index=False)
    pd.DataFrame({'symbol':symbols,'industry_id':np.arange(12)//6}).to_csv(tmp_path/'universe.csv',index=False)
    cfg=config()
    if decision:
        cfg.update(decision_residual_head=True,decision_tail_weight=.1,within_group_pair_weight=.1)
    cfg.update(dataset_schema_version=2,loss=objective,feature_names=['a','b','c','d'],min_history_weeks=3,
        n_stocks=12,n_days=24,valid_end=24,epochs=1,batch_size=3,learning_rate=.001,weight_decay=1e-5,
        score_weight=0.,rankic_weight=0.,temporal_weight=0.,long_top_n=3,transaction_cost_bps=10,
        save_epoch_checkpoints=True,save_epoch_scores=False,torch_num_threads=1,
        fit_cutoff=dates[16].tz_localize('Asia/Shanghai').isoformat(),
        selection_at=(dates[-1]+pd.Timedelta(days=20)).tz_localize('Asia/Shanghai').isoformat(),
        universe_name='synthetic',industry_classification='synthetic')
    for key,name in dict(cache_path='weekly.parquet',labels_path='labels.parquet',
                         market_path='market_features.csv',universe_path='universe.csv').items():
        cfg[key]=str(tmp_path/name)
    cfg.update(snapshot_manifest=str(tmp_path/'manifest.json'),outer_start=cfg['selection_at'],
               source_sha256='synthetic-input-fixture')
    names=['weekly.parquet','labels.parquet','sessions.parquet','market_features.csv','universe.csv']
    (tmp_path/'manifest.json').write_text(json.dumps(dict(schema_version=2,snapshot_id='synthetic-training',
        end_exclusive=cfg['outer_start'],files={name:sha256(tmp_path/name) for name in names})))
    data=arrays(cfg)
    run=tmp_path/'run'
    batch=tmp_path/'batch';batch.mkdir()
    cfg_path=batch/'base_dev.yaml';cfg_path.write_text(yaml.safe_dump(cfg))
    entry.main(['train','--cfg',str(cfg_path),'--run',str(run),'--root',str(batch),
                '--dev-data',str(tmp_path),'--device','cpu'])
    assert pd.read_csv(batch/'trials.csv').state.eq('done').all()
    assert json.loads((run/'resources.json').read_text())['peak_cuda_mib']==0
    frozen=json.loads((run/'preprocessing.json').read_text())
    scoring_cfg=dict(cfg,scores_only=True,frozen_preprocessing=frozen,labels_path='does-not-exist.parquet')
    scoring=arrays(scoring_cfg)
    assert not scoring[2].any() and scoring[9]['financial_return']==data[9]['financial_return']
    np.testing.assert_array_equal(scoring[0],data[0])
    # Future market rows cannot change the prefix once scaling is frozen.
    market.loc[20:,MARKET_FEATURES]=1000.
    market.to_csv(tmp_path/'market_features.csv',index=False)
    altered=arrays(scoring_cfg)
    np.testing.assert_array_equal(altered[3][:20],scoring[3][:20])
    manifest=dict(schema_version=2,snapshot_id='synthetic',end_exclusive='2021-01-08T00:00:00+08:00',
                  files={name:sha256(tmp_path/name) for name in names})
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    out=tmp_path/'scores.parquet'
    scorer.main(['validation','--run',str(run),'--snapshot',str(tmp_path),'--out',str(out),'--device','cpu'])
    exported=pd.read_parquet(out)
    validate_predictions(exported,cfg)
    assert 'realized_return' not in exported and exported.epoch.eq(1).all()
    assert json.loads(out.with_suffix('.json').read_text())['fusion']=='raw_mean_density_mixture'
    market.loc[20,'market_ret1']=np.nan
    market.to_csv(tmp_path/'market_features.csv',index=False)
    bad=arrays(scoring_cfg)
    assert np.isnan(bad[3][20,0])
    model=build_model(cfg,bad[8],bad[9])
    with pytest.raises(ValueError,match='nonfinite market'):
        engine.predict(model,bad,cfg,20,21,torch.device('cpu'))


def test_locked_leg_fusion_and_evaluation_artifacts(tmp_path,monkeypatch):
    """Exercise selection, locked test scoring and evaluation on generated markets."""
    from types import SimpleNamespace
    import hashlib
    import yaml
    import evaluate_dataset_three_year as evaluation
    from quant_mvp.financial_return import distribution_metadata

    rng=np.random.default_rng(52)
    run=tmp_path/'research_P3_F0_s42_a1';run.mkdir()
    cfg=config(distribution_family=MIXTURE)
    cfg.update(epochs=5,seed=42)
    preprocessing=prep(cfg)
    (run/'config.yaml').write_text(yaml.safe_dump(cfg))
    (run/'preprocessing.json').write_text(json.dumps(preprocessing))
    metadata=distribution_metadata(cfg,preprocessing)
    (run/'distribution.json').write_text(json.dumps(metadata))
    for e in range(1,6): torch.save({'synthetic_epoch':e},run/f'epoch_{e}.pt')
    # This test exercises storage/selection contracts; the separate training test
    # supplies real model/optimizer states and checks their exact recovery.
    identity=[None]*10
    identity[9]=hashlib.sha256(json.dumps(preprocessing,sort_keys=True).encode()).hexdigest()
    torch.save(dict(completed_epochs=5,config_json=json.dumps(cfg),identity={'data':identity}),run/'training_state.pt')
    tape=tmp_path/'tape.parquet';eligibility=tmp_path/'eligibility.parquet'
    tapes=[];elig=[];manifests={};score_paths={};snapshots={}
    symbols=[f'{i:06}.SZ' for i in range(40)]
    for phase,start,cut in [('validation','2018-01-05','2021-01-08'),('test','2021-01-08','2021-06-01')]:
        directory=tmp_path/phase;directory.mkdir();snapshots[phase]=directory
        dates=pd.date_range(start,periods=16,freq='W-FRI')
        schedule=pd.DataFrame({'date':dates})
        schedule['decision_at']=(schedule.date+pd.Timedelta(hours=16)).dt.tz_localize('Asia/Shanghai')
        schedule['entry_at']=(schedule.date+pd.Timedelta(days=3,hours=9,minutes=30)).dt.tz_localize('Asia/Shanghai')
        schedule['exit_at']=schedule.entry_at+pd.Timedelta(days=7)
        schedule.to_parquet(directory/'sessions.parquet',index=False)
        labels=pd.MultiIndex.from_product([dates,symbols],names=['date','symbol']).to_frame(index=False)
        labels=labels.merge(schedule,on='date')
        labels['ret']=rng.normal(0,.025,len(labels))
        labels['valid']=True
        labels['label_available_at']=labels.exit_at.dt.normalize()+pd.Timedelta(hours=18)
        labels.to_parquet(directory/'labels.parquet',index=False)
        labels[['date','symbol']].assign(amount=np.tile(np.arange(1,41)*1e7,len(dates))).to_parquet(
            directory/'weekly.parquet',index=False)
        manifest=dict(quality_level='Q1',evidence_mode='latest_history',snapshot_id=phase,
            end_exclusive=cut+'T00:00:00+08:00',
            files={name:sha256(directory/name) for name in ('sessions.parquet','labels.parquet','weekly.parquet')})
        (directory/'manifest.json').write_text(json.dumps(manifest))
        manifests[phase]=manifest
        trading=pd.DatetimeIndex(sorted(set(schedule.entry_at.dt.tz_localize(None).dt.normalize())|
                                       set(schedule.exit_at.dt.tz_localize(None).dt.normalize())))
        tapes.append(pd.MultiIndex.from_product([trading,symbols],names=['date','symbol']).to_frame(index=False)
                     .assign(can_buy=True,can_sell=True))
        eframe=labels[['date','symbol']].assign(short_ok=True,venue='SZ',eligibility_known=True)
        eframe['short_snapshot']=(eframe.date-pd.Timedelta(days=1)).dt.tz_localize('Asia/Shanghai')
        elig.append(eframe)
        frames=[]
        for epoch in range(1,6):
            values=rng.normal(0,.005,len(labels))+.003*epoch
            frame=labels[['date','symbol']].assign(epoch=epoch,score=values,mu_log=values,scale_log=.025,
                market_log=values,industry_log=0.,alpha_log=0.,available=True,effective_group=0,
                distribution_family=MIXTURE,distribution_version=VERSION)
            frame['market_log']=frame.groupby('date').mu_log.transform('mean')
            frame['alpha_log']=frame.mu_log-frame.market_log
            frames.append(frame)
        scores=pd.concat(frames,ignore_index=True)
        path=tmp_path/f'{phase}_scores.parquet'
        scores.to_parquet(path,index=False);score_paths[phase]=path
        path.with_suffix('.json').write_text(json.dumps(dict(metadata,epochs=list(range(1,6)),
            checkpoint_sha256={str(e):sha256(run/f'epoch_{e}.pt') for e in range(1,6)},
            config_sha256=sha256(run/'config.yaml'),preprocessing_sha256=sha256(run/'preprocessing.json'),
            scores_sha256=sha256(path))))
    pd.concat(tapes).drop_duplicates(['date','symbol']).to_parquet(tape,index=False)
    pd.concat(elig).to_parquet(eligibility,index=False)
    selection=tmp_path/'selection'
    evaluation.select(SimpleNamespace(snapshot=snapshots['validation'],run=run,scores=score_paths['validation'],
                                     tape=tape,eligibility=eligibility,out=selection))
    lock_path=selection/'lock.json'
    lock=json.loads(lock_path.read_text(encoding='utf-8'))
    assert lock['fusion']=='raw_mean_density_mixture'
    # Test export only contains locked epochs, as the actual scorer enforces.
    test_scores=pd.read_parquet(score_paths['test'])
    test_scores.loc[test_scores.epoch.isin(lock['epochs'])].to_parquet(score_paths['test'],index=False)
    meta=json.loads(score_paths['test'].with_suffix('.json').read_text())
    meta.update(epochs=lock['epochs'],scores_sha256=sha256(score_paths['test']),
                checkpoint_sha256={str(e):sha256(run/f'epoch_{e}.pt') for e in lock['epochs']})
    score_paths['test'].with_suffix('.json').write_text(json.dumps(meta))
    out=tmp_path/'evaluation'
    evaluation.evaluate(SimpleNamespace(validation_snapshot=snapshots['validation'],snapshot=snapshots['test'],
        tape=tape,eligibility=eligibility,catalog=None,
        member=[(run,score_paths['validation'],lock_path,score_paths['test'])],out=out))
    for filename in ('probability_members.parquet','probability_observations.parquet',
                     'probability_daily.csv','probability_summary.csv','probability_risk_buckets.csv',
                     'legacy_z_diagnostic.csv','metrics.csv','summary.json'):
        assert (out/filename).is_file()
    fused=pd.read_parquet(out/'probability_members.parquet')
    assert set(fused.leg)=={'long','short'}
    for leg in ('long','short'):
        row=fused.loc[fused.phase.eq('validation')&fused.leg.eq(leg)].iloc[0]
        assert {int(s.split(':epoch_')[1].split(':')[0]) for s in row.component_member}==set(lock[f'{leg}_epochs'])
    bad=copy.deepcopy(meta);bad['fusion']='zscore'
    score_paths['test'].with_suffix('.json').write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='manifest'):
        scorer.verify_financial_scores(score_paths['test'],run,cfg,lock['epochs'])


def test_empty_supervision_skips_weight_decay(tiny_training,tmp_path,monkeypatch):
    cfg,data=tiny_training
    cfg=dict(cfg,model_type='financial_return_v1',score_weight=0.,rankic_weight=0.,temporal_weight=0.)
    cfg.pop('augmentation');cfg.pop('augmentation_groups')
    data[9]['financial_return']=financial_statistics(cfg,data[1],data[2],data[4],data[6])
    monkeypatch.setattr(engine,'date_mean_nll',lambda *args:None)
    calls=[]
    monkeypatch.setattr(torch.optim.AdamW,'step',lambda *args,**kwargs:calls.append(True))
    with pytest.raises(ValueError,match='no supervised optimizer steps'):
        engine.train(cfg,tmp_path/'empty',defer_test=True,device='cpu')
    assert calls==[]


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_synthetic_probability_forward_backward():
    cfg=config(activation_checkpointing=True)
    model=build_model(cfg,np.arange(12)//6,prep(cfg)).cuda()
    mask=torch.ones(2,12,dtype=torch.bool,device='cuda')
    output=model(torch.randn(2,12,4,4,device='cuda'),None,torch.randn(2,6,device='cuda'),mask)
    loss=date_mean_nll(output,torch.randn(2,12,device='cuda')*.02,mask)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
