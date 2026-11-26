"""Deterministic original-pass batches, partitioned only at validation endpoints."""
import json
from pathlib import Path

import numpy as np


def plan_for(indices,seed,native_epochs=8,matched_blocks=8,block_updates=48,batch_size=16):
    indices=np.asarray(indices,dtype=np.int64);per_pass=(len(indices)+batch_size-1)//batch_size
    natural=[per_pass*k for k in range(1,native_epochs+1)]
    matched=[block_updates*k for k in range(1,matched_blocks+1)]
    stop=max(natural[-1],matched[-1]);stream=[];origins=[];pass_no=0
    while len(stream)<stop:
        perm=np.random.default_rng(seed+pass_no).permutation(indices)
        for j,start in enumerate(range(0,len(perm),batch_size)):
            if len(stream)==stop:break
            stream.append(perm[start:start+batch_size].tolist());origins.append(dict(pass_index=pass_no,batch_in_pass=j))
        pass_no+=1
    segments=[];start=0
    for probe,end in enumerate(sorted(set(natural+matched)),1):
        segments.append(dict(probe=probe,start_step=start,end_step=end,batches=stream[start:end],native_epoch=natural.index(end)+1 if end in natural else None,matched_stage=matched.index(end)+1 if end in matched else None));start=end
    return dict(seed=seed,registered_indices=indices.tolist(),batches_per_native_pass=per_pass,native_epochs=native_epochs,matched_blocks=matched_blocks,block_updates=block_updates,native_end_steps=natural,matched_end_steps=matched,total_updates=stop,batches=stream,batch_origins=origins,segments=segments)


def segment_batches(cfg,indices,probe_index):
    plan=json.loads(Path(cfg['factor_schedule_path']).read_text(encoding='utf8'))
    assert plan['registered_indices']==np.asarray(indices,dtype=np.int64).tolist()
    return plan['segments'][probe_index]['batches']


def scheduled_offsets(batches):
    offset=0
    for batch in batches:
        yield offset,list(batch)
        offset+=len(batch)
