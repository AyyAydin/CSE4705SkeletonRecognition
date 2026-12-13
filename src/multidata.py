"""Lazy NTU preprocessing; official xsub test, subject-disjoint internal validation."""
import pickle,re
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,Subset,TensorDataset

class NTU(Dataset):
    def __init__(self, rows, frames=64):
        self.rows=rows; self.frames=frames
        self.labels=np.array([int(r['label']) for r in rows],dtype=np.int64)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        k=np.asarray(self.rows[i]['keypoint'],dtype=np.float32)[:2]
        if k.ndim!=4 or k.shape[2:]!=(25,3) or k.shape[1]==0: raise ValueError(f'Bad NTU shape: {k.shape}')
        k=np.nan_to_num(k,nan=0.,posinf=0.,neginf=0.)
        # Uniform sampling, preserving inter-person relative positions.
        k=k[:,np.linspace(0,k.shape[1]-1,self.frames).round().astype(int)].copy()
        valid=np.any(k!=0,axis=(2,3)); roots=k[0,valid[0],0]
        center=roots.mean(0) if len(roots) else np.zeros(3,dtype=np.float32)
        k=(k-center)*valid[:,:,None,None]
        lengths=np.linalg.norm(k[:,:,20]-k[:,:,0],axis=-1)[valid]
        scale=max(float(np.median(lengths)) if len(lengths) else 1.,.01)
        k/=scale
        if len(k)==1: k=np.concatenate([k,np.zeros_like(k)],axis=0)
        return torch.from_numpy(np.ascontiguousarray(k.transpose(3,1,2,0))),int(self.labels[i])

def load_data(name,seed=42,limit=0,trust=False):
    if name=='utd':
        with np.load('data/processed/utd_mhad.npz') as d:
            sets=[TensorDataset(torch.from_numpy(d['X_'+s]).float(),torch.from_numpy(d['y_'+s]).long()) for s in ('train','val','test')]
        classes,joints=27,20
    else:
        if not trust: raise ValueError('Only load a trusted pickle: pass --trust-pickle after verifying its origin.')
        path=Path('data/ntu')/(name+'_3d.pkl')
        with path.open('rb') as f: data=pickle.load(f)
        split=data['split']; train_ids=set(split['xsub_train']); test_ids=set(split['xsub_val'])
        assert not train_ids & test_ids
        def ident(r): return r.get('frame_dir',r.get('filename'))
        def subject(r): return int(re.search(r'P(\d{3})',ident(r)).group(1))
        train=[r for r in data['annotations'] if ident(r) in train_ids]; test=[r for r in data['annotations'] if ident(r) in test_ids]
        if not train or not test: raise ValueError('Official split IDs did not match annotations')
        subs=sorted({subject(r) for r in train}); assert not set(subs)&{subject(r) for r in test}
        val_sub=set(np.random.default_rng(seed).choice(subs,max(1,round(.15*len(subs))),replace=False))
        sets=[NTU([r for r in train if subject(r) not in val_sub]),NTU([r for r in train if subject(r) in val_sub]),NTU(test)]
        classes,joints=int(name[3:]),25
        print('Validation subjects:',sorted(val_sub),flush=True)
    if limit:
        rng=np.random.default_rng(seed); sets=[Subset(s,rng.permutation(len(s))[:min(limit,len(s))].tolist()) for s in sets]
    return (*sets,classes,joints)

def labels(ds):
    if isinstance(ds,Subset): return labels(ds.dataset)[ds.indices]
    if isinstance(ds,TensorDataset): return ds.tensors[1].numpy()
    return ds.labels
