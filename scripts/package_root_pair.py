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

EVIDENCE = ROOT/'docs/evidence/20261214_pair_kit'
DEST = EVIDENCE.with_name('20261214_pair_portable')
BUNDLE = 'ROOT_pair.zip'
GUIDE = """# 用历史收盘和逐只借券上限重做 ROOT

解压至空目录，用 Python 3.10 以上及 NumPy 1.26.4 或兼容版本。无需项目、网络、PyTorch 或旧 BCE 权重。以下是已结算历史周，程序不会下单。

## 先尝试一周

    python -B root_pair.py --case protected_short_six.json --closes protected_short.npz --arm PLAIN6 --uniform 1
    python -B root_pair.py --case protected_short_six.json --closes protected_short.npz --arm PLAIN6 --fractions protected_short_six_limit.json
    python -B root_pair.py --case protected_short_six.json --closes protected_short.npz --arm PLAIN6 --uniform 0
    python -B root_pair.py --case different.json --closes different.npz --arm SPLIT --fractions different_limit.json
    python -B root_pair.py --case last.json --closes last.npz --arm PULSE --uniform 0.5 --top 10
    python -B root_pair.py --case cash.json --arm JACK --uniform 0

- 前三条在同一个主空周演示足额、逐只受限、完全无券。当组合原来主空而无券时，保护多头也取消，全部留现。申请全部空单的情景须显式传 1，程序不承诺这些券可以买到。
- 同日可比两条路径。PLAIN6 用后缀 _six 的 JSON，只需一个 P6 空头名单。SPLIT、PULSE、UNION、DEPTH、JACK 用不带 _six 的 JSON，另用 T2。两组同日共用 NPZ，不要互换两种格式或混合日期。_limit 是按历史成交额分组的 0 或 1 模拟数据，仅作输入示例。可复制后为每个证券指定 [0,1] 内的比例。不得缺项或多项，即使本次恰好不做空也需完整列出。无资格周不传 NPZ。
- 除以上示例，还可以用 first_validation、first_test。protected_short 与 different 按规则恰好选到同一周，last 为 2026-11-27。样例及脚本校验码见 SHA256SUMS，权重也由推理脚本核对。

## 如何读结果

1. decision.heads 列出三个头的 long、short 和 bias，加总得各自分差 score。平均分差为正时主多，否则主空。ROOT 的三个训练步为 100、14、81。训练时用的名单是旧 40/10 代理，与实际持仓不同，score 没有胜率含义。flips 记录轮流删除一只股票后方向改变的次数。omit 默认列影响大的五只，--top 取 0 到 50。删股只做局部敏感度评估。
2. 买入篮子是 B0 的 20 个尾损权重，PLAIN6 的空侧是十只等权 P6。其余策略按 P6 与 T2 的分歧限制新增空头总额至该腿的十分之一。每周从 282 个交易日的收盘重做自己的 272 个历史冲击。在趋势不支持主方向时才允许保护。PULSE 即 XBOTH，取 5 日及 20 日下行压力共同超限时的较小保护值。DEPTH 根据近 20 日未收复跌幅每次试 1%，求回到预算的最小值，达不到时找损失最小的比例。SPLIT 和 PLAIN6 两项各取一半。UNION 取大值。JACK 还将保护下限抬至翻向占比。所有保护上限 25%。facts.protection_before_supply 是券量调整前的比例。
3. full_long、full_short 为原先两侧总额 L、S。每张空单乘以该证券可借比例，合计 A。主多时多头缩到 L−(S−A)，主空时缩到 L×A/S，内部多头比例不变。long、short 是最终两侧，gross 是合计，cash 是剩余，net 是多减空。targets 列出各证券的正目标 weight 和侧别 side（1 为多，−1 为空）。同一证券在两侧时按两张单处理。只限制名义目标，成交、日期错配、实际借券、手续费、价格冲击和盘中止损需另评估。

## 输入契约

- case 的 version 为 pair/1。market.date 是该周的星期五，active 为布尔值。无资格时 market 只有这两项，features 和 through 为 null。有资格时 market 还需 b0（20 个证券权重映射）、p6（10 个标识列表）、trend（扣压力借券费前的慢趋势），五策略版本另需 t2（10 个标识）。features.symbols 按 40 多、10 空排列，x42、x43、x44 分别是上游编码器的 50×129 数组，末列标记侧别 1 或 −1。不能用旧方向结论或保护值替代。
- closes 文件用 numpy.savez_compressed 保存三个数组。sessions 为按升序记录的 282 个唯一交易日期，symbols 为 580 个唯一标识，两者均用 Unicode。日期为 YYYY-MM-DD。close 为与行列严格对应的 282×580 后复权收盘，价格必须为正，停牌或无效用 NaN。已在上游完成原始及后复权行情的共同有效性过滤，不能送入包含未来报价的面板。through 等于末交易日且不晚于信号周五。程序在切片内前填最多五日，用当日横截面中位数补剩余缺失收益。交易日无遗漏、每列证券的真实身份及行情是否曾被修订，仍需数据提供方保证。
- 保留原训练成员及编码器输入和选模偏差。该工具验证从这些输入到逐股目标的复算。缺少独立未来样本和真实可借记录，不能由历史表现推断实际盈利。只供研究。
"""


def package():
    hashes = load(EVIDENCE/'archive.json')
    for name,h in hashes.items():
        assert digest((EVIDENCE/name).read_bytes())==h
    m = load(EVIDENCE/'manifest.json')
    root = ROOT/'outputs/pair_kit_v1'/m['attempt']
    proof = load(EVIDENCE/'summary.json')
    items = {'README.md':GUIDE.encode('utf8')}
    for name in ('root_pair.py','root_slim.py','root_jack.py','root_six.py',
                 'weights/s42.json','weights/s43.json','weights/s44.json'):
        p = (ROOT/'outputs/root_kit_v1/a001' if name.startswith('weights/') else root/'source')/name
        items[name] = p.read_bytes()
        assert digest(items[name])==m['files'][str(p)]
    for k,day in proof['samples'].items():
        names = [k+kind+ext for kind in ('','_six') for ext in ('.json','_limit.json')]
        if k!='cash':
            names.append(k+'.npz')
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
        targets.append(pd.read_parquet(p,filters=[('date','in',pd.to_datetime(list(proof['samples'].values())).tolist())]))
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

        def test(k,arm,scene,case=None,limit=None,fail=None,extra=None):
            stem = k+('_six' if arm=='PLAIN6' else '')
            args = ['--case',case or stem+'.json','--arm',arm]
            if k!='cash':
                args.extend(['--closes',k+'.npz'])
            if scene=='LIQUID':
                args.extend(['--fractions',limit or stem+'_limit.json'])
            else:
                args.extend(['--uniform',str(int(scene)/100.)])
            c = subprocess.run([sys.executable,'-B','root_pair.py',*args,*(extra or [])],cwd=base,
                    capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=60)
            if fail is not None:
                assert c.returncode!=0 and not c.stdout and b'Traceback' not in c.stderr,fail
                invalid.append(fail)
                return
            assert c.returncode==0,c.stderr[-300:]
            q = json.loads(c.stdout)
            day = proof['samples'][k]
            assert day==q['date'] and q['arm']==arm and q['active']==(k!='cash')
            ref = targets[targets.arm.eq(arm)&targets.scenario.eq(scene)&targets.date.eq(pd.Timestamp(day))]
            expected = {(r.side,r.symbol):r.target for r in ref.itertuples()}
            got = {(r['side'],r['symbol']):r['weight'] for r in q['targets']}
            assert len(got)==len(q['targets'])==len(ref) and set(got)==set(expected)
            err = max((abs(got[s]-v) for s,v in expected.items()),default=0.)
            assert err<=1.e-12 and abs(q['gross']+q['cash']-1.)<1.e-12
            assert q['net']*(q['full_long']-q['full_short'])>=-1.e-12
            if k=='protected_short' and scene=='0' and arm=='PLAIN6':
                assert q['full_short']>q['full_long']>0. and q['gross']==0.
            trials.append(dict(case=k,date=day,arm=arm,scenario=scene,positions=len(got),error=err,
                               gross=q['gross'],net=q['net']))

        for k in proof['samples']:
            for name in ('PLAIN6','SPLIT'):
                test(k,name,'LIQUID')
        for name in ('PLAIN6','SPLIT','JACK','DEPTH','PULSE','UNION'):
            test('last',name,'100')
        for scene in ('100','0','25','50','75'):
            test('protected_short','PLAIN6',scene)
        test('last','PULSE','50',extra=['--top','10'])
        test('cash','JACK','0')
        test('first_test','JACK','LIQUID')

        def reject(key,mutate):
            case = load(base/'first_test_six.json')
            mutate(case)
            (base/'changed.json').write_bytes(dump(case))
            test('first_test','PLAIN6','LIQUID',case='changed.json',fail=key)
        reject('future',lambda x:x.update(through='2028-01-14'))
        reject('unknown_symbol',lambda x:x['market']['p6'].__setitem__(0,'unknown'))
        reject('inserted_score',lambda x:x.update(prediction=.4))
        reject('invalid_weight',lambda x:x['market']['b0'].update({next(iter(x['market']['b0'])):2.}))
        reject('missing_p6',lambda x:x['market'].pop('p6'))
        for key,v in [('missing_limit',None),('over_limit',1.01),('string_limit','0.2'),('boolean_limit',False)]:
            sample = load(base/'first_test_six_limit.json')
            first = next(iter(sample))
            if v is None:
                del sample[first]
            else:
                sample[first] = v
            (base/'limit.json').write_bytes(dump(sample))
            test('first_test','PLAIN6','LIQUID',limit='limit.json',fail=key)
        sample = load(base/'first_test_six_limit.json')
        second = dump(sample)
        (base/'limit.json').write_bytes(b'{'+json.dumps(next(iter(sample))).encode()+b':0,'+second[1:])
        test('first_test','PLAIN6','LIQUID',limit='limit.json',fail='duplicate_limit')
        with np.load(base/'first_test.npz',allow_pickle=False) as z:
            panel = {key:z[key] for key in z.files}
        panel['close'] = panel['close'][:,:-1]
        np.savez_compressed(base/'first_test.npz',**panel)
        test('first_test','PLAIN6','100',fail='mismatched_price_matrix')
        (base/'weights/s44.json').write_bytes(files['weights/s44.json']+b' ')
        test('last','SPLIT','100',fail='tampered_model')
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
