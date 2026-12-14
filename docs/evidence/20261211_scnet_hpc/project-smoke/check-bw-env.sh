#!/usr/bin/env bash
set -euo pipefail
env_dir=${1:?environment path}
receipt=${2:?absolute output checksum path}
module load compiler/dtk/25.04.2
python="$env_dir/bin/python"
"$python" -m pip check
cmp "$env_dir/requirements.lock.txt" <("$python" -m pip freeze)
"$python" - <<'PY'
from importlib.metadata import version
import pandas, pyarrow, scipy, torch, yaml

assert version("torch") == "2.5.1+das.opt1.dtk25042"
assert torch.__version__.split("+")[0] == "2.5.1" and torch.version.hip
assert scipy.__version__ == "1.14.1"
assert pandas.Series([1, 2, 3]).corr(pandas.Series([1, 2, 3]), method="spearman") > 0.99
print(version("torch"), torch.version.hip)
PY
(cd "$env_dir" && sha256sum -c torch-wheel.sha256 &&
  sha256sum requirements.lock.txt torch-wheel.sha256) | tail -n 2 > "$receipt.tmp"
mv -- "$receipt.tmp" "$receipt"
printf 'SCNET_ENV_READY\n'
