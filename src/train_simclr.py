import argparse, json, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from simclr import SimCLR, SkeletonAugmentation, NTXentLoss
from stgcn import STGCN
from train_supervised import evaluate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=30); p.add_argument('--classifier-epochs',type=int,default=30); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',default='results/comparison'); a=p.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(4); rng=np.random.default_rng(a.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); d=np.load('data/processed/utd_mhad.npz'); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    X,y=[torch.from_numpy(d[k]) for k in ('X_train','y_train')]
    def loader(split): return DataLoader(TensorDataset(torch.from_numpy(d['X_'+split]),torch.from_numpy(d['y_'+split])),batch_size=a.batch_size)
    val,test=loader('val'),loader('test'); model=SimCLR().to(device); aug=SkeletonAugmentation(); lossfn=NTXentLoss(); opt=torch.optim.Adam(model.parameters(),lr=.001); history=[]
    for epoch in range(a.epochs):
        model.train(); losses=[]
        for (x,) in DataLoader(TensorDataset(X),batch_size=a.batch_size,shuffle=True):
            if len(x)<2: continue
            x=x.to(device); opt.zero_grad(); loss=lossfn(model(aug(x)),model(aug(x))); loss.backward(); opt.step(); losses.append(loss.item())
        history.append(float(np.mean(losses))); print('Pretrain',epoch+1,history[-1],flush=True)
    torch.save(model.encoder.state_dict(),out/'encoder.pt'); results={'pretrain_loss':history,'seed':a.seed,'pretrain_epochs':a.epochs,'classifier_epochs':a.classifier_epochs,'runs':[]}
    for fraction in (.1,1.):
        ids=np.concatenate([rng.permutation(np.where(y.numpy()==c)[0])[:max(1,round(int((y==c).sum())*fraction))] for c in range(27)])
        for method in ('supervised','simclr_finetune'):
            torch.manual_seed(a.seed); net=STGCN().to(device)
            if method=='simclr_finetune': net.encoder.load_state_dict(model.encoder.state_dict())
            opt=torch.optim.Adam(net.parameters(),lr=.001); best=-1; state=None
            for epoch in range(a.classifier_epochs):
                net.train()
                for x,t in DataLoader(TensorDataset(X[ids],y[ids]),batch_size=a.batch_size,shuffle=True):
                    opt.zero_grad(); loss=nn.functional.cross_entropy(net(x.to(device)),t.to(device)); loss.backward(); opt.step()
                m=evaluate(net,val,device)
                if m['accuracy']>best: best=m['accuracy']; state=copy.deepcopy(net.state_dict()); bestval=m; be=epoch+1
            net.load_state_dict(state); row=dict(method=method,fraction=fraction,labels=len(ids),best_epoch=be,validation=bestval,test=evaluate(net,test,device)); results['runs'].append(row); torch.save({'model_state_dict':state},out/f'{method}_{fraction}.pt'); (out/'metrics.json').write_text(json.dumps(results,indent=2)); print(row,flush=True)
if __name__=='__main__': main()
