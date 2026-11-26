"""Run CPU evaluations as soon as serial GPU jobs finish."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'outputs/weekly_followup_v1'
DATA = 'outputs/weekly_architecture_v1/dev_data'


def wait_and_run(job_id, commands):
    state_path = BATCH / 'queue/state' / f'{job_id}.json'
    while True:
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding='utf-8')).get('state')
            if state in ('done', 'failed', 'BLOCKED'):
                break
        time.sleep(15)
    if state != 'done':
        return f'{job_id}: {state}'
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
    for command in commands:
        if '--out' in command:
            output = ROOT / command[command.index('--out') + 1]
            if (output / 'metrics.json').is_file() and any(
                    (output / name).is_file() for name in ('weekly.parquet','weekly_ic.csv')):
                continue
        log = BATCH/'logs'/f'{job_id}_cpu.log'
        with log.open('a', encoding='utf-8') as handle:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            return f'{job_id}: CPU evaluation failed ({result.returncode})'
    return f'{job_id}: CPU evaluation completed'


def main():
    tasks = {}
    for name in ('industry', 'market'):
        job_id = f'CS_{name}_s42_a3'
        commands = []
        for parent in ('B0', 'CS'):
            commands.append(['python', '-u', 'scripts/followup_compare.py',
                '--candidate', f'outputs/weekly_followup_v1/runs/{job_id}',
                '--control', f'outputs/weekly_architecture_v1/runs/{parent}_s42',
                '--data', DATA, '--sessions', 'outputs/weekly_followup_v1/cache/open_sessions.parquet',
                '--out', f'outputs/weekly_followup_v1/eval/{job_id}_vs_{parent}_v2'])
        tasks[job_id] = commands
    tasks['H2_s42_a1'] = [['python', '-u', 'scripts/followup_compare.py',
        '--candidate', 'outputs/weekly_followup_v1/runs/H2_s42_a1',
        '--control', 'outputs/weekly_architecture_v1/runs/B0_s42',
        '--data', DATA, '--sessions', 'outputs/weekly_followup_v1/cache/open_sessions.parquet',
        '--out', 'outputs/weekly_followup_v1/eval/H2_s42_a1_vs_B0_v2'],
        ['python','-u','scripts/followup_h2_diagnostics.py',
         '--run','outputs/weekly_followup_v1/runs/H2_s42_a1',
         '--labels','outputs/weekly_followup_v1/cache/week2_open_labels_v2.parquet',
         '--data',DATA,'--out','outputs/weekly_followup_v1/eval/H2_s42_a1_week2']]
    job_id = 'CS_industry_s43_a1'
    tasks[job_id] = [['python','-u','scripts/followup_compare.py',
        '--candidate',f'outputs/weekly_followup_v1/runs/{job_id}',
        '--control',f'outputs/weekly_architecture_v1/runs/{parent}_s43',
        '--seed','43','--epochs','1','2','3','--data',DATA,
        '--sessions','outputs/weekly_followup_v1/cache/open_sessions.parquet',
        '--out',f'outputs/weekly_followup_v1/eval/{job_id}_vs_{parent}_v2']
        for parent in ('B0','CS')]
    tasks[job_id].append(['python','-u','scripts/followup_seed_ensemble.py'])
    for seed, epochs in [(43,['1','2','3']),(44,['5','6','7'])]:
        job_id = f'CS_market_s{seed}_a1'
        tasks[job_id] = [['python','-u','scripts/followup_compare.py',
            '--candidate',f'outputs/weekly_followup_v1/runs/{job_id}',
            '--control',f'outputs/weekly_architecture_v1/runs/{parent}_s{seed}',
            '--seed',str(seed),'--epochs',*epochs,'--data',DATA,
            '--sessions','outputs/weekly_followup_v1/cache/open_sessions.parquet',
            '--out',f'outputs/weekly_followup_v1/eval/{job_id}_vs_{parent}_v2']
            for parent in ('B0','CS')]
        if seed==44:
            tasks[job_id].append(['python','-u','scripts/followup_seed_ensemble.py',
                                  '--arm','market','--seeds','42','43','44'])
    tasks['R50_export_B0_s42_e3_a1'] = [['python', '-u', 'scripts/followup_r50.py',
        '--embeddings', 'outputs/weekly_followup_v1/cache/B0_s42_e3_embeddings.parquet',
        '--data', DATA, '--sessions', 'outputs/weekly_followup_v1/cache/open_sessions.parquet',
        '--out', 'outputs/weekly_followup_v1/eval/R50_B0_s42_v2']]
    day = 'outputs/weekly_followup_v1/runs/DAY8_frozen_s42_a1'
    tasks['DAY8_frozen_s42_a1'] = [
        ['python', '-u', 'scripts/followup_compare.py', '--candidate', f'{day}/{candidate}',
         '--control', f'{day}/{control}', '--data', DATA,
         '--sessions', 'outputs/weekly_followup_v1/cache/open_sessions.parquet',
         '--long-only',
         '--out', f'outputs/weekly_followup_v1/eval/{candidate}_vs_{control}_v2']
        for candidate, control in [('DAY8','BASE'),('WRES8','BASE'),('DAY8','WRES8')]]
    tasks['P64_s44_history_a1'] = [['python', '-u', 'scripts/followup_replay_baselines.py',
        '--sessions', 'outputs/weekly_followup_v1/cache/open_sessions.parquet',
        '--baseline', 'v3',
        '--out', 'outputs/weekly_followup_v1/eval/corrected_baselines_P64_v4']]
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [pool.submit(wait_and_run, job_id, commands) for job_id, commands in tasks.items()]
        results = [future.result() for future in futures]
    (BATCH/'registry/cpu_monitor_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('\n'.join(results), flush=True)


if __name__ == '__main__':
    main()
