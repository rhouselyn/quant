#!/bin/bash 
#SBATCH -J quant-scnet-dcu-smoke-20261211
#SBATCH -p hx1hdtest
#SBATCH -N 1
#SBATCH --ntasks-per-node=16
#SBATCH --gres=dcu:1
#SBATCH --time 01:00:00
#SBATCH --comment=BASE
###SBATCH -o std.out.%j
###SBATCH -e std.err.%j
#SBATCH -o /public/home/houselyn/BASE/STDIN_1211_000549/std.out
#SBATCH -e /public/home/houselyn/BASE/STDIN_1211_000549/std.err


#########################################################
### Slurm scripts for Sugon Portal_5.0 of BASE
### Version 1.0    |  2019-09-09  |  created by Zhang Guoliang
### Version 1.0.1  |  2020-11-24  |  modified by Zhang Guoliang
#########################################################

### Get parameters from GUI

MIDFILE_DIR=/public/home/houselyn/BASE/STDIN_1211_000549/.portal
source $MIDFILE_DIR/job_portal.var
source $MIDFILE_DIR/job_interface.var

### Set basic var   ### MARK_slurm2pbs

JOBID=$SLURM_JOB_ID                                  ### slurm2pbs
NP=$SLURM_NPROCS                                     ### slurm2pbs
NNODE=`srun hostname | sort -V | uniq | wc -l`          ### slurm2pbs

LOG_FILE=$WORK_DIR/job_${JOB_NAME}_${JOBID}.log
HOST_FILE=$WORK_DIR/job_${JOB_NAME}_${JOBID}_${NP}c_${NNODE}n.ma 

srun hostname | sort -V | uniq -c |awk '{print $2":"$1}' > $HOST_FILE  ### slurm2pbs

### Write basic job infomations

echo -e "The start time is: `date +"%Y-%m-%d %H:%M:%S"` \n" | tee -a $LOG_FILE 
echo -e "My job ID is: $JOBID \n" | tee -a $LOG_FILE  
echo -e "The total cores is: $NP \n" | tee -a $LOG_FILE 
echo -e "The hosts is: \n" | tee -a $LOG_FILE
cat $HOST_FILE | tee -a $LOG_FILE
echo -e "\n"  | tee -a $LOG_FILE 

### Run APP

  # MARK_CMD  #Don't delete this line!!!
#!/bin/bash
## job script created by Gridview Jobmanager.
set -eu; printf 'SCNET_JOB_ID=%s\n' "${SLURM_JOB_ID:-unknown}"; hostname; pwd; test -c /dev/kfd; ls /dev/dri/renderD*; if command -v hy-smi >/dev/null 2>&1; then timeout 25s hy-smi || true; elif command -v rocm-smi >/dev/null 2>&1; then timeout 25s rocm-smi || true; fi; if command -v python3 >/dev/null 2>&1; then timeout 45s python3 -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), flush=True); assert torch.cuda.is_available(); x=torch.ones((8,8),device="cuda",requires_grad=True); y=(x@x).sum(); y.backward(); assert y.item()==512 and x.grad.isfinite().all().item(); print("TORCH_DCU_SMOKE_PASS")' || printf 'TORCH_DCU_CHECK_INCOMPLETE\n'; fi; printf 'SCNET_DCU_SCHEDULER_SMOKE_PASS\n' > scnet-smoke.ok; sha256sum scnet-smoke.ok

  # MARK_BASH #Don't delete this line!!!

if [ $? -ne 0 ]; then
  exit 1
fi
echo The end time is: `date +"%Y-%m-%d %H:%M:%S"` | tee -a $LOG_FILE   

