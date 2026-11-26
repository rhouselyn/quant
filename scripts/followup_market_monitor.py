"""Run CPU comparisons when the appended market-summary seeds finish."""
from concurrent.futures import ThreadPoolExecutor
import json
from followup_cpu_monitor import BATCH, DATA, wait_and_run


def run_and_record(job_id,commands):
    result=wait_and_run(job_id,commands)
    path=BATCH/'registry'/f'{job_id}_cpu_status.json'
    path.write_text(json.dumps({'result':result},indent=2),encoding='utf-8')
    return result


def main():
    tasks={}
    for seed,epochs in [(43,['1','2','3']),(44,['5','6','7'])]:
        job_id=f'CS_market_s{seed}_a1'
        tasks[job_id]=[['python','-u','scripts/followup_compare.py',
            '--candidate',f'outputs/weekly_followup_v1/runs/{job_id}',
            '--control',f'outputs/weekly_architecture_v1/runs/{parent}_s{seed}',
            '--seed',str(seed),'--epochs',*epochs,'--data',DATA,
            '--sessions','outputs/weekly_followup_v1/cache/open_sessions.parquet',
            '--out',f'outputs/weekly_followup_v1/eval/{job_id}_vs_{parent}_v2']
            for parent in ('B0','CS')]
        if seed==44:
            tasks[job_id].append(['python','-u','scripts/followup_seed_ensemble.py',
                                  '--arm','market','--seeds','42','43','44'])
            tasks[job_id].append(['python','-u','scripts/followup_market_promote.py'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run_and_record,job,commands) for job,commands in tasks.items()]
        for future in futures:
            print(future.result(),flush=True)


if __name__=='__main__':
    main()
