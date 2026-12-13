"""Matched label budgets, shared backbone, optional contrastive ablations."""
import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from stgcn import STGCN
from simclr import SimCLR, SkeletonAugmentation, NTXentLoss
from multidata import load_data, labels
from torch.utils.data import Subset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

class Augment(SkeletonAugmentation):
    def __init__(self, omit='none'):
        super().__init__(); self.omit=omit
    def __call__(self,x):
        for name,p in [('temporal_crop',.8),('random_rotation',.8),('coordinate_jitter',.5),('joint_masking',.5)]:
            if name != self.omit and torch.rand(()).item()<p: x=getattr(self,name)(x)
        return x

def supcon(a,b,y,t=.5):
    z=torch.cat([a,b]); labels=y.repeat(2); logits=z@z.T/t
    diagonal=torch.eye(len(z),device=z.device,dtype=torch.bool)
    positive=labels[:,None].eq(labels[None,:]) & ~diagonal
    logp=logits-torch.logsumexp(logits.masked_fill(diagonal,-torch.inf),dim=1,keepdim=True)
    return -((logp*positive).sum(1)/positive.sum(1)).mean()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=30); p.add_argument('--classifier-epochs',type=int,default=30); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--seed',type=int,default=42); p.add_argument('--methods',nargs='+',choices=['supervised','simclr','moco','supcon'],default=['supervised','simclr','moco','supcon']); p.add_argument('--ablation',action='store_true'); p.add_argument('--output',default='results/expanded'); p.add_argument("--dataset",choices=["utd","ntu60","ntu120"],default="utd"); p.add_argument("--trust-pickle",action="store_true"); p.add_argument("--limit",type=int,default=0); p.add_argument("--fractions",type=float,nargs="+",default=[.01,.1,1.]); a=p.parse_args()
    assert a.epochs>0 and a.classifier_epochs>0 and a.batch_size>=2
    torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device,flush=True)
    train,valset,testset,classes,joints=load_data(a.dataset,a.seed,a.limit,a.trust_pickle)
    y=labels(train); out=Path(a.output if a.output!='results/expanded' or a.dataset=='utd' else 'results/'+a.dataset); out.mkdir(parents=True,exist_ok=True)
    def loader(ds,shuffle=False): return DataLoader(ds,batch_size=a.batch_size,shuffle=shuffle,num_workers=0,pin_memory=device.type=='cuda')
    val,test=loader(valset),loader(testset)
    def evaluate(net,dl,device):
        net.eval(); yt=[]; yp=[]; loss=0.
        with torch.inference_mode():
            for x,t in dl:
                logits=net(x.to(device)); loss+=F.cross_entropy(logits,t.to(device),reduction='sum').item(); yt.extend(t.tolist()); yp.extend(logits.argmax(1).cpu().tolist())
        return dict(loss=loss/len(yt),accuracy=accuracy_score(yt,yp),macro_f1=f1_score(yt,yp,labels=list(range(classes)),average='macro',zero_division=0),confusion=confusion_matrix(yt,yp,labels=list(range(classes))).tolist())
    rng=np.random.default_rng(a.seed); order=rng.permutation(len(y)); budgets={f:order[:max(1,round(len(y)*f))] for f in a.fractions}
    assert all(0<f<=1 for f in a.fractions)
    print(a.dataset, 'train/val/test:',len(train),len(valset),len(testset),flush=True)
    results={'dataset':a.dataset,'limit_per_split':a.limit,'split_sizes':[len(train),len(valset),len(testset)],'seed':a.seed,'epochs':a.epochs,'classifier_epochs':a.classifier_epochs,'runs':[],'pretrain_loss':{},'label_indices':{str(k):v.tolist() for k,v in budgets.items()}}
    if any(len(ids)<2 for ids in budgets.values()) and "supcon" in a.methods: raise ValueError("SupCon requires at least two labeled examples; increase limit or fraction.")
    def save(): (out/'metrics.json').write_text(json.dumps(results,indent=2))
    def pretrain(method,ids,key,omit='none'):
        torch.manual_seed(a.seed); model=SimCLR(num_joints=joints).to(device); opt=torch.optim.Adam(model.parameters(),lr=.001); aug=Augment(omit); history=[]
        if method=='moco':
            momentum=copy.deepcopy(model).eval(); momentum.requires_grad_(False); queue=F.normalize(torch.randn(256,64,device=device),dim=1)
        for ep in range(a.epochs):
            model.train(); losses=[]
            for x,t in loader(Subset(train,ids.tolist()),True):
                if len(x)<2: continue
                x,t=x.to(device),t.to(device); present=x.abs().sum(dim=(1,2,3),keepdim=True).gt(0); v1,v2=aug(x)*present,aug(x)*present; z1=model(v1); opt.zero_grad()
                if method=='moco':
                    with torch.no_grad():
                        for q,k in zip(model.parameters(),momentum.parameters()): k.mul_(.99).add_(q,alpha=.01)
                        for q,k in zip(model.buffers(),momentum.buffers()): k.copy_(q)
                        z2=momentum(v2)
                    logits=torch.cat([(z1*z2).sum(1,keepdim=True),z1@queue.T],1)/.5
                    loss=F.cross_entropy(logits,torch.zeros(len(x),dtype=torch.long,device=device))
                else:
                    z2=model(v2); loss=supcon(z1,z2,t) if method=='supcon' else NTXentLoss()(z1,z2)
                loss.backward(); opt.step(); losses.append(loss.item())
                if method=='moco': queue=torch.cat([queue,z2.detach()])[-256:]
            history.append(float(np.mean(losses))); print(key,ep+1,history[-1],flush=True)
        results['pretrain_loss'][key]=history; save(); return copy.deepcopy(model.encoder.state_dict())
    def classify(method,f,ids,encoder=None,omit='none'):
        torch.manual_seed(a.seed); net=STGCN(num_classes=classes,num_joints=joints).to(device)
        if encoder is not None: net.encoder.load_state_dict(encoder)
        opt=torch.optim.Adam(net.parameters(),lr=.001); best=-1
        for ep in range(a.classifier_epochs):
            net.train()
            for x,t in loader(Subset(train,ids.tolist()),True):
                opt.zero_grad(); loss=F.cross_entropy(net(x.to(device)),t.to(device)); loss.backward(); opt.step()
            m=evaluate(net,val,device)
            if m['accuracy']>best: best=m['accuracy']; state=copy.deepcopy(net.state_dict()); bestval=m; be=ep+1
        net.load_state_dict(state); name=f'{method}_{f}_{omit}'; row=dict(method=method,fraction=f,labels=len(ids),classes_seen=int(len(np.unique(y[ids]))),omitted_augmentation=omit,best_epoch=be,validation=bestval,test=evaluate(net,test,device),checkpoint=name+'.pt'); results['runs'].append(row); torch.save({'model_state_dict':state},out/(name+'.pt')); save(); print(name, "test accuracy:",row["test"]["accuracy"], "macro-F1:",row["test"]["macro_f1"],flush=True)
    for method in a.methods:
        encoder=pretrain(method,order,method) if method in ['simclr','moco'] else None
        for f,ids in budgets.items():
            # SupCon only sees labels permitted by this budget.
            enc=pretrain(method,ids,f'supcon_{f}') if method=='supcon' and len(ids)>=2 else encoder
            classify(method,f,ids,enc)
    if a.ablation:
        if .1 not in budgets: raise ValueError('Ablation requires --fractions to include 0.1')
        for omit in ['temporal_crop','random_rotation','coordinate_jitter','joint_masking']:
            enc=pretrain('simclr',order,'ablation_'+omit,omit); classify('simclr',.1,budgets[.1],enc,omit)
if __name__=='__main__': main()
