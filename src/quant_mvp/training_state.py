"""Atomic epoch-boundary checkpoints; weight-only files are never a resume state."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_parquet_save(frame, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    frame.to_parquet(temporary, index=False)
    with temporary.open('rb+') as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def training_identity(cfg, data, device):
    def array_hash(value):
        if value is None or isinstance(value, dict):
            payload = json.dumps(value, sort_keys=True, default=str).encode('utf-8')
        else:
            array = np.asarray(value)
            if array.dtype.hasobject:
                array = array.astype(str)
            payload = (str(array.dtype) + str(array.shape)).encode() + np.ascontiguousarray(array).tobytes()
        return hashlib.sha256(payload).hexdigest()

    def file_hash(path):
        with Path(path).open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                digest.update(chunk)
            return digest.hexdigest()

    # These labels are loaded by the engine outside arrays().
    auxiliary = {key: file_hash(cfg[key]) for key in ('nextweek_label_path', 'week2_label_path', 'snapshot_manifest')
                 if cfg.get(key)}
    return dict(data=[array_hash(value) for value in data], auxiliary=auxiliary,
                source={p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                runtime=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                             device=str(device), threads=torch.get_num_threads(),
                             cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                             gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                                 if device.type == 'cuda' else [],
                             deterministic=torch.are_deterministic_algorithms_enabled(),
                             cudnn_deterministic=torch.backends.cudnn.deterministic,
                             cudnn_benchmark=torch.backends.cudnn.benchmark,
                             matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                             cudnn_tf32=torch.backends.cudnn.allow_tf32))


def load_training_state(path, cfg, identity):
    path = Path(path)
    if not path.is_file():
        raise ValueError('Exact resume requires training_state.pt; old weight-only checkpoints cannot resume')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('schema_version') != 1:
        raise ValueError('Unsupported training state schema')
    previous = json.loads(state['config_json'])
    if {k: v for k, v in previous.items() if k != 'epochs'} != {k: v for k, v in cfg.items() if k != 'epochs'}:
        raise ValueError('Resume config differs (only an increased epochs budget is allowed)')
    if cfg['epochs'] < max(previous['epochs'], state['completed_epochs']):
        raise ValueError('Resume cannot reduce the epoch budget')
    if state['identity'] != identity:
        raise ValueError('Resume data, source or runtime differs from the saved training state')
    return state


def require_committed_epochs(run, epochs):
    """Old read-only weight archives remain supported; new runs require a committed state."""
    path = Path(run)/'training_state.pt'
    if not path.exists():
        if (Path(run)/'config.initial.yaml').exists():
            raise ValueError('New run has no committed training epoch')
        return
    completed = torch.load(path, map_location='cpu', weights_only=True)['completed_epochs']
    if any(epoch > completed for epoch in epochs):
        raise ValueError(f'Requested epoch is not committed: last complete epoch is {completed}')


def save_training_state(path, cfg, identity, model, optimizer, teacher, generator,
                        epoch, best, best_epoch, history, best_model):
    numpy_rng = np.random.get_state()
    state = dict(schema_version=1, completed_epochs=epoch, config_json=json.dumps(cfg), identity=identity,
                 model=model.state_dict(), optimizer=optimizer.state_dict(),
                 teacher=teacher.state_dict() if teacher is not None else None,
                 requires_grad={name: p.requires_grad for name, p in model.named_parameters()},
                 best=best, best_epoch=best_epoch, best_model=best_model,
                 history_json=json.dumps(history, default=lambda value: value.item()),
                 python_rng=random.getstate(), numpy_rng=(numpy_rng[0], torch.from_numpy(numpy_rng[1].astype('int64')),
                                                         *numpy_rng[2:]),
                 torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
                 augmentation_rng=generator.get_state() if generator is not None else None)
    atomic_torch_save(state, path)


def restore_training_state(state, model, optimizer, teacher, generator):
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(state['requires_grad'][name])
    if (teacher is None) != (state['teacher'] is None) or (generator is None) != (state['augmentation_rng'] is None):
        raise ValueError('Resume teacher or augmentation configuration differs')
    if teacher is not None:
        teacher.load_state_dict(state['teacher'])
    if generator is not None:
        generator.set_state(state['augmentation_rng'])
    random.setstate(state['python_rng'])
    numpy_rng = state['numpy_rng']
    np.random.set_state((numpy_rng[0], numpy_rng[1].numpy().astype('uint32'), *numpy_rng[2:]))
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
