"""Build and independently re-open the offline archive with fixed, historical examples."""
import argparse
from pathlib import Path
import io
import json
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from package_root_strategy import ROOT,load,dump,digest,compare,pack,publish

EVIDENCE = ROOT/'docs/evidence/20261214_reserve_kit'
DEST = EVIDENCE.with_name('20261214_reserve_portable')
BUNDLE = 'ROOT_offline.zip'
GUIDE = """# 在券量不足时复算一周的 ROOT 决策

## 先看缺券会怎样影响净方向

解压到空目录。需 Python 3.10 或更新版本与 NumPy，核验版本 1.26.4。在该目录中运行下列命令，无需 PyTorch、旧 BCE、项目文件或网络。所有例子都是已经结算的历史周。

    python -B root_offline.py --case protected_short.json --arm SPLIT --percent 100 --mode basic
    python -B root_offline.py --case protected_short.json --arm SPLIT --percent 0 --mode basic
    python -B root_offline.py --case protected_short.json --arm SPLIT --percent 0 --mode reserve
    python -B root_offline.py --case jack_extra.json --arm JACK --percent 50 --mode reserve --top 10

第一行给出足额时的目标。第二行只取消空侧，原来用于应对上涨风险的多头会独自留下，所以 reversed 为真。第三行将原计划净空、实际无券的组合全部留现。第四行演示在另一周按删股敏感性提高保护。也可用 cash、first_validation 和 first_test 的 JSON 复核无资格或起点。带 _result 后缀的是对照输出，包括供给为零时两种模式的结果，请勿当作输入。各样例的规则名称见结果文件中的 arm。

## 输出与仓位

- --percent 必填，取 0、25、50、75、100。p 为参数除以 100。假设所有空侧证券可借到原计划的同比例。--mode basic 将空头降到 pS，保持多头 L 不动。reserve 主多时将多头另减 (1−p)S，主空时两侧都乘 p。多空腿内部的原比例不变。两种方式都不拿借券所得再加仓。
- full_long、full_short 是足额原始目标，long、short 是调整后目标。gross 为总额，cash 是未用仓位，net 是多减空。reversed 表示调整后的净方向反号，neutral 只是净额接近零，可结合 gross 判断是否全现金。targets 给出正的资金权重 weight 和侧别 side（1 多，−1 空）。同一证券在两侧时分别记账。成交后的权重、净值、可借余量和保证金须另行处理。
- decision.heads 中 long、short、bias 的和为一个成员原始分数。ROOT 平均三个成员，正数主多，其余主空。这项有界分差损失保留同一 40/10 监督和早期股票编码器，不能直接当作当前 20/10 组合的胜率。decision.flips 是依次删除一个输入、其余成员重新平均后方向改变的总次数。omit 按影响绝对值排序，--top 取 0 到 50，只影响输出长度。
- B0 尾损调权多侧 20 只。主空或有空头保护时以 P6 的 10 只为基准，T2 新增证券合计不超过空头预算的 10%。保护只在扣入一周压力借券成本的慢趋势反对主方向时生效。facts.protection_before_supply 是券量调整前的保护比例，上限 25%。
- PULSE 同时检查近五日与二十日的下行均方根是否超过各自历史九成分位，取两者建议的较小值。它与 XBOTH 对应同一账户。DEPTH 检查近二十日尚未收复的跌幅，逐个百分点找出让历史损失回到预算内的最小保护额。若不可达，取损失最小时的最小比例。UNION 取两项较大值。SPLIT 各取一半。JACK 在有慢趋势冲突时还把保护下限提到翻转次数除以 50，最高四分之一。

## 输入与限制

输入 version 为 plain/1。market 包含 date、active。有资格时还需要 20 只股票及权重映射 b0，p6、t2 两个各 10 只的列表和 trend。features.symbols 依序列出 40 多、10 空的代理名单，x42、x43、x44 均为 50×129 数组，每行末位为 1 或 −1，其余为相应股票的编码器输出。shock 有 date、through、截至该日有序的 272 个交易日 sessions，以及按当周交易篮子重算的 long 和 short 损失序列，正数表示亏损。无资格时 features 和 shock 都为 null。不要混用其他名单或另一周的冲击。

程序只接受上述上游输入，不会读取行情、训练模型、估计实际券源或发送订单。历史成绩受选模、初值和费用假设影响，模式选择会改变风险及收益。检查文件时可对照 SHA256SUMS，权重另有脚本内哈希。仅限研究。
"""


def package():
    hashes = load(EVIDENCE/'archive.json')
    for name,value in hashes.items():
        assert digest((EVIDENCE/name).read_bytes())==value
    manifest = load(EVIDENCE/'manifest.json')
    root = ROOT/'outputs/reserve_kit_v1'/manifest['attempt']
    results = load(EVIDENCE/'summary.json')
    items = {'README.md':GUIDE.encode('utf8')}
    for file in ('root_offline.py','root_slim.py','root_jack.py'):
        p = root/'source'/file
        raw = p.read_bytes()
        assert digest(raw)==manifest['files'][str(p)]
        items[file] = raw
    for seed in (42,43,44):
        name = 'weights/s'+str(seed)+'.json'
        p = ROOT/'outputs/root_kit_v1/a001'/name
        items[name] = p.read_bytes()
        assert digest(items[name])==manifest['files'][str(p)]
    for k,day in results['samples'].items():
        for suffix in ('.json','_result.json'):
            key = k+suffix
            items[key] = (EVIDENCE/key).read_bytes()
            assert digest(items[key])==results['files'][key]==hashes[key]
        assert json.loads(items[k+'.json'])['market']['date']==day<='2026-11-27'
    assert set(results['samples'])=={'cash','first_validation','first_test','jack_extra','protected_short'}
    items['SHA256SUMS'] = ''.join(f'{digest(v)}  {k}\n' for k,v in sorted(items.items())).encode()
    return items,results


def smoke(payload,items,proof):
    trials = []
    with tempfile.TemporaryDirectory(prefix='quant_offline_') as folder:
        base = Path(folder)
        with ZipFile(io.BytesIO(payload)) as z:
            assert z.testzip() is None and sorted(z.namelist())==sorted(items)
            for k in z.namelist():
                p = base/k
                assert p.resolve().is_relative_to(base.resolve())
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(z.read(k))
                assert p.read_bytes()==items[k]

        def run(k,arm,mode,pct,ok):
            c = subprocess.run([sys.executable,'-B','root_offline.py','--case',k+'.json','--arm',arm,
                               '--mode',mode,'--percent',str(pct)],cwd=base,capture_output=True,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=90)
            if ok:
                assert c.returncode==0,c.stderr[-200:]
                return json.loads(c.stdout)
            assert c.returncode!=0 and not c.stdout and b'Traceback' not in c.stderr

        for k,day in proof['samples'].items():
            output = load(base/(k+'_result.json'))
            for mode,data in output.items():
                q = run(k,data['arm'],mode,0,True)
                compare(q,data)
                trials.append(dict(case=k,date=day,mode=mode,arm=data['arm'],reversed=q['reversed'],
                                   gross=q['gross'],net=q['net']))
        for k in ('PULSE','DEPTH','UNION','SPLIT','JACK'):
            q = run('first_test',k,'basic',100,True)
            assert abs(q['gross']-1.)<=1.e-12 and not q['reversed']
        q = run('jack_extra','JACK','reserve',50,True)
        assert not q['reversed'] and abs(q['short']-.5*q['full_short'])<=1.e-12
        run('first_test','SPLIT','reserve',33,False)
        run('first_test','SPLIT','auto',50,False)
        modified = dict(load(base/'first_test.json'),old_signal=1)
        (base/'modified.json').write_bytes(dump(modified))
        run('modified','SPLIT','reserve',50,False)
        (base/'weights/s43.json').write_bytes(items['weights/s43.json']+b' ')
        run('first_test','SPLIT','basic',50,False)
    return trials


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    opts = cli.parse_args()
    if not __debug__:
        cli.error('requires assertions')
    files,proof = package()
    blob = pack(files)
    assert blob==pack(files)
    runs = smoke(blob,files,proof)
    tests = dump(dict(sha256=digest(blob),members={k:digest(v) for k,v in files.items()},cases=runs,
                      invalid_percent=True,invalid_mode=True,unexpected_fields=True,tampering=True,
                      full_supply_rules=5,half_supply_jack=True))
    archive = dump({BUNDLE:digest(blob),'checks.json':digest(tests)})
    for filename,raw in [(BUNDLE,blob),('checks.json',tests),('archive.json',archive)]:
        publish(DEST/filename,raw,opts.check)
    print(BUNDLE,len(blob),digest(blob),'16 correct results, 4 intentional rejections')
