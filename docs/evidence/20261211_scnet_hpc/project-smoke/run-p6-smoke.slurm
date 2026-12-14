#!/bin/bash -l
#SBATCH --job-name=quant-p6-bw-smoke
#SBATCH --partition=hx1hdtest
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --gres=dcu:1
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
umask 077

env_dir=${1:?environment path}
bundle=${2:?frozen P6 bundle path}
cd -- "${SLURM_SUBMIT_DIR:?submit from the attempt directory}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
module load compiler/dtk/25.04.2
environment_manifest="$PWD/environment.sha256"
(cd "$env_dir" && sha256sum -c "$environment_manifest")
sha256sum -c source.sha256
python="$env_dir/bin/python"

mkdir result
exec 9>result/lock
flock -n 9
trap 'rc=$?; kill "$heartbeat" 2>/dev/null || :; wait "$heartbeat" 2>/dev/null || :; printf "%s\n" "$rc" > result/exit_code.tmp; mv result/exit_code.tmp result/exit_code' EXIT
(
  exec 9>&-
  while :; do
    date -Is > result/heartbeat.tmp
    mv result/heartbeat.tmp result/heartbeat
    sleep 15
  done
) &
heartbeat=$!

phase() {
  printf '%s %s\n' "$(date -Is)" "$1" | tee -a result/progress.log
  "$python" -P -u verify-p6-resume.py "$1" "$bundle" "$PWD/result"
}
phase preflight
phase continuous
phase first
cp -- result/resumed/training_state.pt result/interrupted-epoch1.pt.tmp
mv -- result/interrupted-epoch1.pt.tmp result/interrupted-epoch1.pt
phase resume
phase verify
sha256sum result/{verification.json,interrupted-epoch1.pt,continuous/training_state.pt,resumed/training_state.pt} > result/artifacts.sha256
printf 'done %s\n' "$(date -Is)" >> result/progress.log
