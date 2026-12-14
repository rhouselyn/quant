"""Offline release from the signed portfolio roundtrip. Nothing is written into the frozen attempt."""
import argparse
from pathlib import Path
import io
import json
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd

from package_root_strategy import ROOT, load, dump, digest, pack, publish

EVIDENCE = ROOT/'docs/evidence/20261214_flow_supply'
DEST = EVIDENCE.with_name('20261214_flow_portable')
BUNDLE = 'ROOT_flow.zip'
GUIDE = """# 用成交额和收盘重做一周 FLOWSP

解压后在空目录运行，Python 3.10 及以上和 NumPy。样例为已结算历史周。没有联网、券源查询、订单或实盘接口。

    python -B root_flow.py --case protected_short.json --closes protected_short.npz --amounts protected_short_amount.npz --uniform 1
    python -B root_flow.py --case protected_short.json --closes protected_short.npz --amounts protected_short_amount.npz --fractions protected_short_limit.json
    python -B root_flow.py --case protected_short.json --closes protected_short.npz --amounts protected_short_amount.npz --uniform 0
    python -B root_flow.py --case last.json --closes last.npz --amounts last_amount.npz --uniform 0.5 --top 10
    python -B root_flow.py --case cash.json --uniform 0

第一条按足额计算，第二条只允许成交额较大的五只按计划做空，第三条主空时无券，全部留现。第四条为历史末周的半额情景，第五条是无交易资格的首个现金周。还可用 first 文件组检查最初一笔有效信号。_limit.json 是演示数据，所有 P6 成员都要明确 0 到 1 之间的可执行比例，就算此周不需要空头也要填全。统一比例也必须显式指定。

## 决策过程

- decision.heads 给出三个新方向头各自的多侧项、空侧项和截距，三项合为一个分差。三个分差平均为正时主多，否则主空。flips 是依次去掉一只方向输入时发生翻转的次数，omit 默认给出影响最大的五只，--top 取 0 至 50。这些量不是校准过的概率。使用旧编码器和早期 40/10 胜负标签训练的 ROOT，固定三步 100、14、81。无需旧 BCE 参数或输出。原验证用于选步，不能当独立检验。
- ranking 从近期成交额较高排到较低。P6 十只按近 20 个交易日原始成交额中位数排序，同值代码小的在前。前五只在空侧各占 12%，其余各占 8%。多头用 B0 现成的尾损权重。两个篮子都从当周 580 只股票的过去收盘重新计算冲击。
- 只有当慢趋势反对主方向才启用反侧保护。pulse 为下行冲击 5、20 日共同超限时的较小建议额，depth 用最近二十日尚未收复的跌幅，在 0 到 25% 按 1% 步长找回到预算内的最小比例，不可达则取损失最小时的最小比例。两者各半得到 facts.protection_before_supply。比例只用于组合目标，不能保证回撤上限。
- 原两侧目标为 full_long、full_short。空侧逐股按限制缩小，未用金额不转借。主多时多头同步减去相同金额，主空时多头按剩余空头总额的比例缩减。调整后的 long、short 是目标合计，net 多减空，gross 两者之和，cash 未用额度。targets 中的 side 为 1 做多、−1 做空，weight 为占初始净资产的正数。相同证券若分属两侧仍分开记录。真实执行、持有、滑点、费用和保证金均需另行核算。

## 替换样例输入

1. --case 接受 UTF-8 JSON。version 为 flow/1，market.date 标识信号周五，active 为布尔值。无资格时 market 只有这两项，through 和 features 均为 null。其余周还要传入 market.b0 的 20 只与权重、market.p6 的十个标识、market.trend 的慢趋势。through 是最后已知收盘日期，不晚于周五。features.symbols 是前 40 多、后 10 空的方向输入顺序。features.x42、x43、x44 分别是相应编码器输出及侧别符号构成的 50×129 数组，末列前 40 行取 1、后 10 行取 −1。禁止预置方向、风险、目标或额外名单。
2. --closes 为 NumPy 压缩的 NPZ，含 sessions（282 个交易日期）、symbols（580 个证券标识）、close（282×580 共同口径有效的后复权收盘，缺失 NaN）。用原始和后复权行情同时有效的历史值，程序内每列向前取值最多五个交易日，缺失收益以截面中位数补足。--amounts 是另一个 NPZ，含 sessions（收盘切片末 20 个日期）、symbols（P6 的十只）、amount（20×10 原始成交额，停牌为零，NaN 作零）。两个文件的日期和标识均为 Unicode，日期 YYYY-MM-DD，从早到晚。矩阵行列必须与对应文件中的日期和证券顺序严格对齐。无资格周不传 NPZ。
3. 估值口径、名单资格和输入的实际可得性由上游保证。此脚本不负责从原始交易所数据产生股票表示和 B0 / P6 名单。市场成交额不能替代逐只券源查询。所有输入均为历史研究用途。文件清单见 SHA256SUMS，三份模型加载时另做哈希检查。
"""


def package():
    hashes = load(EVIDENCE/'archive.json')
    for name,h in hashes.items():
        assert digest((EVIDENCE/name).read_bytes())==h
    m = load(EVIDENCE/'manifest.json')
    root = ROOT/'outputs/flow_supply_v1'/m['attempt']
    proof = load(EVIDENCE/'summary.json')
    items = {'README.md':GUIDE.encode('utf8')}
    for name in ('root_flow.py','root_pair.py','root_slim.py','root_jack.py','root_six.py',
                 'weights/s42.json','weights/s43.json','weights/s44.json'):
        p = (ROOT/'outputs/root_kit_v1/a001' if name.startswith('weights/') else root/'source')/name
        items[name] = p.read_bytes()
        assert digest(items[name])==m['files'][str(p)]
    for k,day in proof['examples'].items():
        names = [k+'.json',k+'_limit.json']
        if k!='cash':
            names.extend([k+'.npz',k+'_amount.npz'])
        for name in names:
            p = root/'samples'/name
            items[name] = p.read_bytes()
            assert digest(items[name])==proof['files'][str(p.relative_to(root))]
        assert json.loads(items[k+'.json'])['market']['date']==day<='2026-11-27'
    items['SHA256SUMS'] = ''.join(f'{digest(raw)}  {k}\n' for k,raw in sorted(items.items())).encode()
    targets = []
    for ph in ('validation','continuous'):
        p = root/f'{ph}_positions.parquet'
        assert digest(p.read_bytes())==proof['files'][p.name]
        targets.append(pd.read_parquet(p,filters=[('date','in',pd.to_datetime(list(proof['examples'].values())).tolist())]))
    return items,proof,pd.concat(targets,ignore_index=True)


def smoke(blob,files,proof,targets):
    trials,invalid = [],[]
    with tempfile.TemporaryDirectory(prefix='pair_offline_') as td:
        base = Path(td)
        with ZipFile(io.BytesIO(blob)) as z:
            assert z.testzip() is None and sorted(z.namelist())==sorted(files)
            for name in z.namelist():
                p = base/name
                assert p.resolve().is_relative_to(base.resolve())
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(z.read(name))
                assert p.read_bytes()==files[name]

        def test(k,scene,case=None,limit=None,amount=None,fail=None,extra=None):
            stem,arm = k,'FLOWSP'
            args = ['--case',case or stem+'.json']
            if k!='cash':
                args.extend(['--closes',k+'.npz','--amounts',amount or k+'_amount.npz'])
            if scene=='LIQUID':
                args.extend(['--fractions',limit or stem+'_limit.json'])
            else:
                args.extend(['--uniform',str(int(scene)/100.)])
            c = subprocess.run([sys.executable,'-B','root_flow.py',*args,*(extra or [])],cwd=base,
                    capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=60)
            if fail is not None:
                assert c.returncode!=0 and not c.stdout and b'Traceback' not in c.stderr,fail
                invalid.append(fail)
                return
            assert c.returncode==0,c.stderr[-300:]
            q = json.loads(c.stdout)
            day = proof['examples'][k]
            assert day==q['date'] and q['arm']==arm and q['active']==(k!='cash')
            ref = targets[targets.arm.eq(arm)&targets.scenario.eq(scene)&targets.date.eq(pd.Timestamp(day))]
            expected = {(r.side,r.symbol):r.target for r in ref.itertuples()}
            got = {(r['side'],r['symbol']):r['weight'] for r in q['targets']}
            assert len(got)==len(q['targets'])==len(ref) and set(got)==set(expected)
            err = max((abs(got[s]-v) for s,v in expected.items()),default=0.)
            assert err<=1.e-12 and abs(q['gross']+q['cash']-1.)<1.e-12
            assert q['net']*(q['full_long']-q['full_short'])>=-1.e-12
            if k=='protected_short' and scene=='0':
                assert q['full_short']>q['full_long']>0. and q['gross']==0.
            if q['active']:
                assert len(q['ranking'])==10 and [v['weight'] for v in q['ranking']]==[.12]*5+[.08]*5
                assert len(q['decision']['heads'])==3
                assert q['facts']['protect'][arm]==q['facts']['protection_before_supply']
            trials.append(dict(case=k,date=day,arm=arm,scenario=scene,positions=len(got),error=err,
                               gross=q['gross'],net=q['net']))

        for k in proof['examples']:
            test(k,'LIQUID')
            for scene in ('100','75','50','25','0'):
                test(k,scene)
        test('last','50',extra=['--top','10'])
        test('protected_short','100',extra=['--top','0'])

        def reject(key,mutate):
            q = load(base/'first.json')
            mutate(q)
            (base/'bad.json').write_bytes(dump(q))
            test('first','100',case='bad.json',fail=key)
        reject('future',lambda q:q.update(through='2030-01-01'))
        reject('t2',lambda q:q['market'].update(t2=q['market']['p6']))
        reject('precomputed_score',lambda q:q.update(score=.4))
        reject('precomputed_hedge',lambda q:q.update(hedge=.3))
        for key,x in [('negative',-1.),('over',1.1),('missing',None)]:
            data = load(base/'first_limit.json')
            label = next(iter(data))
            if x is None:
                del data[label]
            else:
                data[label] = x
            (base/'bad_limit.json').write_bytes(dump(data))
            test('first','LIQUID',limit='bad_limit.json',fail=key)
        for key in ('date','not_p6','negative_turnover','nan_infinity','extra_turnover'):
            with np.load(base/'first_amount.npz',allow_pickle=False) as src:
                data = {name:src[name] for name in src.files}
            if key=='date':
                data['sessions'][-1] = '2099-01-01'
            if key=='not_p6':
                data['symbols'][0] = 'bad'
            if key=='negative_turnover':
                data['amount'][5,1] = -1.
            if key=='nan_infinity':
                data['amount'][1,1] = np.inf
            if key=='extra_turnover':
                data['score'] = np.array([1.])
            np.savez_compressed(base/'bad_amount.npz',**data)
            test('first','100',amount='bad_amount.npz',fail=key)
        (base/'weights/s42.json').write_bytes(files['weights/s42.json']+b' ')
        test('last','100',fail='tampered_model')
    return trials,invalid


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    opts = cli.parse_args()
    if not __debug__:
        cli.error('assertions required')
    files,proof,targets = package()
    blob = pack(files)
    assert blob==pack(files)
    good,bad = smoke(blob,files,proof,targets)
    tests = dump(dict(sha256=digest(blob),members={k:digest(v) for k,v in files.items()},
                      cases=good,rejections=bad,max_target_error=max(r['error'] for r in good)))
    hashes = dump({BUNDLE:digest(blob),'checks.json':digest(tests)})
    for name,raw in [(BUNDLE,blob),('checks.json',tests),('archive.json',hashes)]:
        publish(DEST/name,raw,opts.check)
    print(BUNDLE,len(blob),digest(blob),len(good),'correct',len(bad),'rejected')
