"""Summarize the archive, bridge, and research gates from persisted evidence."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import pandas as pd
import pyarrow.parquet as pq

from weekly_followup_queue import atomic_write_json
from audit_dataset_coverage import publish_coverage


def read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def archive_running(root):
    pid_path = root/'archive/sina_full.pid'
    if not pid_path.is_file():
        return False
    pid = int(pid_path.read_text(encoding='utf-8').strip())
    if sys.platform == 'win32':
        result = subprocess.run(
            ['powershell.exe', '-NoProfile', '-Command',
             f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"],
            check=True, capture_output=True, text=True)
        return 'ashare_dataset.py fetch' in result.stdout
    proc = Path(f'/proc/{pid}/cmdline')
    return proc.is_file() and b'ashare_dataset.py\x00fetch' in proc.read_bytes()


def research_progress(root):
    """A published proxy result does not certify the strict data/ledger gates."""
    batch = root/'standard_v1'
    state = read(batch/'queue/state/report_initial.json')
    report = batch/'report_initial'
    required = ('metrics.csv', 'paired.csv', 'weekly.parquet', 'yearly.csv',
                'trade_events.parquet', 'summary.json', 'report.md')
    missing = [name for name in required if not (report/name).is_file() or (report/name).stat().st_size == 0]
    summary = read(report/'summary.json')
    errors = []
    if not missing:
        try:
            metrics = pd.read_csv(report/'metrics.csv')
            for phase, coverage in summary.get('coverage', {}).items():
                rows = metrics[metrics.phase.eq(phase) & metrics.coverage_scope.eq('full_calendar')]
                if rows.empty or not rows.weeks.eq(coverage['weeks']).all():
                    errors.append(f'{phase}: metrics coverage differs')
                if not set(summary.get('members', {})).issubset(set(rows.portfolio)):
                    errors.append(f'{phase}: missing model metrics')
            for filename, required_columns in (
                ('weekly.parquet', {'date', 'phase', 'portfolio', 'net'}),
                ('trade_events.parquet', {'date', 'phase', 'portfolio', 'filled'}),
            ):
                if not required_columns.issubset(pq.read_schema(report/filename).names):
                    errors.append(f'{filename}: invalid schema')
        except (ValueError, OSError, KeyError, AttributeError) as exc:
            errors.append(str(exc))
    complete = (state.get('state') == 'done' and not missing
                and not errors and bool(summary.get('members')) and bool(summary.get('coverage')))
    return dict(status='proxy_evaluated_strict_unverified' if complete else 'not_verified',
                run_count=len(summary.get('members', {})), coverage=summary.get('coverage', {}),
                missing_outputs=missing, errors=errors, report=str(report/'report.md'),
                interpretation='Historical proxy evaluation; strict gates are assessed separately.')


def acceptance(root, data, out=None):
    out = root if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    db_path = data/'catalog.sqlite'
    counts = {}
    if db_path.is_file():
        with sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True) as connection:
            counts = dict(connection.execute(
                'SELECT status, COUNT(*) FROM ingest_job WHERE dataset=? GROUP BY status', ('daily',)
            ))
    rosters = []
    for manifest in (data/'roster').glob('*/manifest.json'):
        record = read(manifest)
        rosters.append({'id': manifest.parent.name, 'manifest': str(manifest),
                        'modified_ns': manifest.stat().st_mtime_ns,
                        'complete': record.get('complete_historical_coverage', False)})
    rosters.sort(key=lambda x: x['modified_ns'])
    releases = []
    for manifest in sorted((data/'manifests').glob('*.json')):
        record = read(manifest)
        coverage = record.get('coverage') or {}
        releases.append(dict(id=manifest.stem, manifest=str(manifest), status=record.get('status'),
                             quality=record.get('quality_level'), rows=coverage.get('rows'),
                             request_coverage=coverage.get('by_venue_status')))
    gates = {p.stem: read(p) for p in (root/'gates').glob('G_*.json')}
    trials = {p.stem: read(p).get('state') for p in (root/'queue/state').glob('*.json')
              if p.name != 'heartbeat.json'}
    trials.update({f'dated_smoke/{p.stem}': read(p).get('state')
                   for p in (root/'dated_smoke/queue/state').glob('*.json')
                   if p.name != 'heartbeat.json'})
    bridge = gates.get('G_BRIDGE', {})
    ca = gates.get('G_CAUSAL', {})
    ledger = gates.get('G_LEDGER', {})
    al = read(root/'allocation/AL1/comparison.json')
    analysis = read(root/'eval/v4_raw_joint_vs_cash_CSI300/factor_attribution.json')
    archive_report = read(root/'archive/finish_status.json')
    archive_in_progress = not archive_report and archive_running(root)
    coverage_path = 'archive/coverage_stage_628/coverage.csv'
    ranked = [release for release in releases if release['request_coverage']]
    release = max(ranked, key=lambda x: x['rows'] or 0) if ranked else None
    if release:
        candidate_path = f"archive/coverage_{release['id']}/coverage.csv"
        if (root/candidate_path).is_file():
            coverage_path = candidate_path
    if archive_report and gates.get('G_ARCHIVE'):
        archive_gate = gates['G_ARCHIVE']
        archive_gate['postprocess'] = archive_report
        archive_gate['reasons'] = [
            reason for reason in archive_gate.get('reasons', [])
            if reason != 'Full-roster requests are still running.'
        ]
        final_release = data/'manifests'/f'{archive_report.get("release")}.json'
        if final_release.is_file():
            archive_gate['latest_coverage'] = read(final_release).get('coverage')
            output = root/'archive'/f'coverage_{final_release.stem}'
            if not output.exists():
                try:
                    publish_coverage(data, final_release.stem, output)
                except (ValueError, OSError) as exc:
                    archive_gate['coverage_error'] = str(exc)
            if (output/'coverage.csv').is_file():
                coverage_path = (output/'coverage.csv').relative_to(root).as_posix()
        # A new acceptance snapshot must not rewrite historical gate evidence.
    progress = research_progress(root)
    archive_completion = read(root/'archive_completion_v1/summary.json')
    status_root = root/'archive_completion_v1/secondary_status'
    if (root/'archive_completion_v1/secondary_status_ohlcv/queue_manifest.json').is_file():
        status_root = root/'archive_completion_v1/secondary_status_ohlcv'
    actions = read(root/'action_completion_v2/summary.json') or read(root/'action_completion_v1/summary.json')
    ledger_reasons = list(ledger.get('strict_reasons', []))
    if actions:
        ledger_reasons = [reason for reason in ledger_reasons if '103 adjustment-discontinuity' not in reason]
        ledger_reasons.append(
            f"Latest action supplement: {actions.get('vendor_matched_candidates')} vendor matches; "
            f"{actions.get('issuer_verified_candidates')} issuer-verified candidates; "
            f"{actions.get('missing_issuer_evidence_candidates')} still missing issuer evidence. "
            "Vendor matching is not a strict ledger pass.")
    result = dict(
        updated_at=datetime.now().astimezone().isoformat(), status='INCOMPLETE',
        archive=dict(rosters=rosters, releases=releases, catalog_counts=counts,
                     progress_log=str(root/'archive/sina_full.log'),
                     postprocess_log=str(root/'archive/sina_finish.log'),
                     in_progress=archive_in_progress, completion=archive_report),
        gates={name: item.get('pass') for name, item in gates.items()},
        snapshot_prefix=bridge, gpu_job_states=trials,
        formal_return_experiment='strict_not_run', research_evaluation=progress,
        completed_checks=dict(historical_registry_test_count=read(root/'registry/tests.json').get('passed'),
                              latest_software_and_ledger_audit=read(root/'pipeline_completion_v1/software_and_ledger_audit.json')),
        reasons=list(ca.get('reasons', [])) + ledger_reasons,
        al1=al.get('status', 'INCOMPLETE'), al1_coverage=al.get('available_coverage'),
        market_beta_diagnostic=analysis,
        scaling='not_triggered',
        files={
            'old_v4_reproduction': 'legacy_v4/metrics.json',
            'archive_progress': 'archive/S1.md',
            'archive_coverage': coverage_path,
            'ranking_probe': 'eval/ridge_Q1_F0/summary.csv',
            'long_only_proxy_bridge': 'ledger_diagnostic_cent/summary.csv',
            'industry_coverage': 'industry/shenwan_local/coverage.csv',
            'cash_comparison_proxy': 'eval/v4_raw_joint_vs_cash/metrics.json',
            'capacity_borrow_proxy': 'eval/v4_capacity_borrow_proxy/summary.csv',
            'market_beta_proxy': 'eval/v4_raw_joint_vs_cash_CSI300/factor_attribution.json',
            'AL1_legacy_diagnostic': 'eval/AL1_legacy_proxy/comparison.json',
            'AL1_formal_precheck': 'allocation/AL1/comparison.json',
        },
    )
    result['archive_completion'] = archive_completion
    result['archive_price_recovery'] = read(root/'archive_completion_v1/sz_alias_recovery.json')
    result['secondary_status'] = dict(directory=str(status_root), progress=read(status_root/'progress.json'),
                                      result=read(status_root/'result.json'),
                                      finish=read(status_root/'finish_status.json'))
    result['action_completion'] = actions
    result['action_release'] = read(root/'pipeline_completion_v1/action_release.json')
    result['archived_checkpoint_evaluation'] = dict(
        report=str(root/'p64_recheck_v1/report/report.md'),
        scoring_audit=read(root/'p64_recheck_v1/scoring_acceptance.json'),
        summary=read(root/'p64_recheck_v1/report/summary.json'))
    result['external_data_requests'] = (read(root/'pipeline_completion_v1/external_data_requests_v2.json')
                                        or read(root/'pipeline_completion_v1/external_data_requests.json'))
    result['gaps'] = [
        dict(id='archive', status='passed' if gates.get('G_ARCHIVE', {}).get('pass') is True else 'unresolved',
             evidence=str(root/'archive_completion_v1/summary.json'),
             required='Verified lifecycle, aliases and coverage for the declared published universe; source-backed missing-history classification.'),
        dict(id='causal', status='passed' if ca.get('pass') is True else 'blocked_data',
             evidence=str(root/'gates/G_CAUSAL.json'),
             required='Historical universe including delisted names, as-of industry/fundamental revisions and auditable adjustment history.',
             reasons=ca.get('reasons', [])),
        dict(id='ledger', status='passed' if ledger.get('pass') is True else 'blocked_data',
             evidence=str(root/'gates/G_LEDGER.json'),
             required='Issuer corporate actions, historical execution/reference prices and broker locate/fee/recall data; reconcile daily account.',
             reasons=ledger_reasons),
        dict(id='research', status=progress['status'], evidence=progress['report'],
             required='Separate proxy evidence from strict return claims; use matched cohorts and validation-only selection.'),
        dict(id='remaining_data_experiments', status='deferred_data_gate',
             required='D1 full-universe; D3 missingness; D4/D5 weighting; further augmentation and AL1 only under their registered gates.'),
        dict(id='scaling', status='not_triggered',
             required='A qualifying dataset and validation-supported candidate before size/compute sweeps.'),
    ]
    atomic_write_json(out/'acceptance.json', result)
    if archive_in_progress:
        state = '后台正在续传，结束后运行审计和发布。'
    elif archive_report:
        state = f'归档后处理状态 {archive_report["status"]}，发布版本 {archive_report.get("release")}。'
    else:
        state = '下载进程未运行，待核对最终发布状态。'
    gate_lines = '\n'.join(f'- {name} = {item.get("pass")}' for name, item in sorted(gates.items()))
    labels = dict(old_v4_reproduction='旧 v4 复现', archive_progress='归档与续跑命令',
                  archive_coverage='分市场、板块及年份的覆盖',
                  ranking_probe='线性排序诊断', long_only_proxy_bridge='长腿原价账本诊断',
                  industry_coverage='行业按年覆盖', cash_comparison_proxy='多空与现金对照',
                  capacity_borrow_proxy='容量与券费敏感性',
                  market_beta_proxy='沪深 300 β 归因', AL1_legacy_diagnostic='旧配比信号诊断',
                  AL1_formal_precheck='AL1 正式拟合预检')
    links = '\n'.join(f'- [{labels[key]}]({path})' for key, path in result['files'].items() if (root/path).is_file())
    reasons = '\n'.join(f'- {reason}' for reason in result['reasons'])
    archive_text = ''
    if release:
        published = sum(count for key, count in release['request_coverage'].items()
                        if key.endswith('/DECODED'))
        archive_text = f"最新阶段版本 {release['id']} 已发布 {published:,} 只证券、{release['rows']:,} 条日线。"
    if archive_completion:
        archive_text = (f"本轮生命周期版本 {archive_completion['release']}，"
                        f"保留 {archive_completion['coverage']['received_rows']:,} 条原价日线；"
                        "独立交易状态补证进度另列于 acceptance.json 的 secondary_status。")
    recovery = result['archive_price_recovery']
    if recovery:
        archive_text += (f" 后续旧码补录版本 {recovery['release']} 新增"
                         f" {recovery['added_valid_bars']:,} 条；旧版保留。")
    research_text = (f"已有 {progress['run_count']} 个模型完成历史代理评估，"
                     f"覆盖 {progress['coverage']}。严格收益验收仍未通过。"
                     if progress['status'] == 'proxy_evaluated_strict_unverified'
                     else '尚未核实完整研究报告；不能只凭文件存在认定完成。')
    report = f"""# 数据集 v2 执行记录

更新时间 {result['updated_at']}。总验收状态 INCOMPLETE。

{state} {archive_text} 当前目录的任务计数为 {counts}。计数包含不同名录迭代的任务，逐证券覆盖以发布清单为准。

{gate_lines}

旧 v4 在旧口径下逐项精确复现。新 580 股桥接通过 {bridge.get('shared_panel_rows', 0):,} 条特征前缀和 {bridge.get('mature_label_prefix_rows', 0):,} 条成熟标签一致性核验。GPU 任务 {len(trials)} 条，完成 {sum(v == 'done' for v in trials.values())} 条，均为训练及评分冒烟检查。

{research_text} AL1 正式预检状态为 {result['al1']}，规模实验尚未触发。当前实证缺口如下。

{reasons}

{links}

归档进程结束后，后处理脚本发布通过结构核验的分区，并刷新本页及 acceptance.json。正式收益实验还需要完整权益及执行数据和可按决策时点验证的研究快照。
"""
    if out != root:
        report += '\n原始证据根目录：' + str(root) + '\n'
        # Existing artifact links were written relative to the evidence root.
        import os
        for path in result['files'].values():
            report = report.replace(f']({path})', f']({Path(os.path.relpath(root/path, out)).as_posix()})')
    tmp = out/'report.md.partial'
    tmp.write_text(report, encoding='utf-8')
    tmp.replace(out/'report.md')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data/ashare_v2'))
    parser.add_argument('--out', type=Path, help='new acceptance snapshot directory; preserves existing reports and gates')
    args = parser.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    result = acceptance(args.root.resolve(), args.data.resolve(), args.out.resolve() if args.out else None)
    print(json.dumps({'status': result['status'], 'gates': result['gates'],
                      'catalog_counts': result['archive']['catalog_counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
