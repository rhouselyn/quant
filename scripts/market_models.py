"""Load the three vintage model packages in isolation, predict only the requested stocks and week."""
from importlib import import_module, util
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

import root_week as week
import long_tail as tail
import stock_origin as policy


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def checked(p,signature):
    if digest(p)!=signature:
        raise ValueError(f'identity changed: {p.name}')
    return p


def isolated(folder,alias,name):
    """Avoid depending on global sys.path when older experiments use different code."""
    folder = Path(folder).resolve()/'quant_mvp'
    main = folder/'__init__.py'
    key = '_market_'+alias
    if key not in sys.modules:
        spec = util.spec_from_file_location(key,main,submodule_search_locations=[str(folder)])
        module = util.module_from_spec(spec)
        sys.modules[key] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[key]
            raise
    if Path(sys.modules[key].__file__).resolve()!=main:
        raise RuntimeError('conflicting model packages')
    lib = import_module(key+'.'+name)
    if Path(lib.__file__).resolve()!=folder/(name+'.py'):
        raise RuntimeError('wrong model version')
    return lib


def torch_file(path):
    return torch.load(path,map_location='cpu',weights_only=True)


class Banks:
    def __init__(self,root,info,second=True,strict=True):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        self.root = root
        self.o = root/'outputs'
        self.info = info
        self.sides = ('B0','P6','T2') if second else ('B0','P6')
        self.models = {}
        self.nets = tail.models(root/info['tail'])
        self.weights = week.slim.weights(root/info['root'])
        self.heads = {}
        for k in self.sides[1:]:
            self.heads[k] = {s:torch_file(root/info[k][str(s)]['head'])['short'] for s in policy.SEEDS}
        if strict:
            self.load_weights()

    def load_weights(self):
        old = isolated(self.root/self.info['libraries']['proxy'],'proxy','hierarchy')
        self.encoders = {}
        for s in week.S:
            model = old.HierarchicalRanker(week.config(self.o,s),np.asarray(self.info['industries'],np.int64))
            model.load_state_dict(torch_file(week.params(self.o,s)/'best.pt'),strict=True)
            self.encoders[s] = model.cpu().eval()
        for k in self.sides:
            key = 'rank' if k!='T2' else 'other'
            lib = isolated(self.root/self.info['libraries'][key],key,'financial_return')
            group = []
            for s in policy.SEEDS:
                row = self.info[k][str(s)]
                run = self.root/row['run']
                cfg = yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8-sig'))
                prep = read(run/'preprocessing.json')
                if not (cfg['lookback']==40 and cfg['matched_lookbacks']==[20,40,80] and cfg['train_end']==939
                        and cfg['feature_names']==week.h.FEATURES and prep['symbols']==self.info['names']
                        and cfg['seed']==s):
                    raise ValueError('different rank model')
                nets = []
                for e in row['epochs']:
                    model = lib.build_model(cfg,np.array(prep['industry_ids'],dtype=np.int64),prep)
                    model.load_state_dict(torch_file(run/f'epoch_{e}.pt'),strict=True)
                    nets.append(model.cpu().eval())
                group.append(nets)
            self.models[k] = group

    def scores(self,x,m,valid,key):
        side = 'B0' if key=='B0' else 'P6'
        return np.stack([[policy.scores(model,x,m,valid,side) for model in group] for group in self.models[key]])

    def rescore(self,item,active):
        x,m = item['stock'],item['market']
        fields = {k:self.scores(x,m,item['mask'],k) for k in self.sides if active or k=='B0'}
        proxy = [week.forward(self.encoders[s],x,m,item['proxy_mask']) for s in week.S]
        return dict(**fields,z=np.stack([z for z,v in proxy]),score=np.stack([v for z,v in proxy]))
