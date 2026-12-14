#!/usr/bin/env bash
set -euo pipefail
umask 077

env_dir=${1:?specify a new environment path}
base=/public/software/apps/anaconda3/2023.09/bin/python
wheel=torch-2.5.1+das.opt1.dtk25042-cp311-cp311-manylinux_2_28_x86_64.whl
url=https://download.sourcefind.cn:65024/directlink/4/pytorch/DAS1.7/$wheel
mkdir -p -- "$(dirname "$env_dir")"
mkdir -- "$env_dir"
status="$env_dir/install.status"
trap 'rc=$?; printf "exit=%s %s\n" "$rc" "$(date -Is)" > "$status.tmp"; mv -- "$status.tmp" "$status"' EXIT
printf 'running %s\n' "$(date -Is)" > "$status"

"$base" -c 'import sys; assert sys.version_info[:2] == (3, 11); print(sys.version)'
module load compiler/dtk/25.04.2
module list
"$base" -m venv "$env_dir"
python="$env_dir/bin/python"
curl --fail --location --retry 2 --connect-timeout 20 --max-time 900 \
  --output "$env_dir/$wheel.part" "$url"
test "$(stat -c %s "$env_dir/$wheel.part")" = 524008970
mv -- "$env_dir/$wheel.part" "$env_dir/$wheel"
(cd "$env_dir" && sha256sum "$wheel" > torch-wheel.sha256)
"$python" -m pip install --disable-pip-version-check --no-cache-dir --timeout 30 \
  --index-url https://pypi.org/simple "$env_dir/$wheel" \
  numpy==1.26.4 pandas==2.2.3 scipy==1.14.1 pyarrow==18.1.0 PyYAML==6.0.2
"$python" -m pip freeze > "$env_dir/requirements.lock.txt"
bash "$(dirname "$0")/check-bw-env.sh" "$env_dir" "$env_dir/environment.sha256"
