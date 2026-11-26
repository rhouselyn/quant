import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_dataset_standard import members
from r1111_common import sha256


def test_test_scoring_requires_unchanged_selected_checkpoints(tmp_path):
    for name in ('config.yaml', 'preprocessing.json', 'epoch_2.pt', 'epoch_3.pt', 'epoch_4.pt'):
        (tmp_path/name).write_text(name)
    assert members(tmp_path, {'epochs': 12}, None) == list(range(1, 13))
    lock = dict(epochs=[2, 3, 4], config_sha256=sha256(tmp_path/'config.yaml'),
                preprocessing_sha256=sha256(tmp_path/'preprocessing.json'),
                checkpoint_sha256={str(e): sha256(tmp_path/f'epoch_{e}.pt') for e in (2,3,4)})
    path = tmp_path/'lock.json'
    path.write_text(json.dumps(lock))
    assert members(tmp_path, {'epochs': 12}, path) == [2,3,4]
    (tmp_path/'epoch_3.pt').write_text('changed')
    with pytest.raises(ValueError, match='checkpoint changed'):
        members(tmp_path, {'epochs': 12}, path)
