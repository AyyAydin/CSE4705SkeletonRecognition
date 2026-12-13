import json
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from stgcn import STGCN
from pathlib import Path

def main():
    torch.set_num_threads(4); d=np.load('data/processed/utd_mhad.npz'); m=STGCN(); m.load_state_dict(torch.load('results/best_stgcn.pt',map_location='cpu',weights_only=True)['model_state_dict']); m.eval(); out={}
    for s in ['val','test']:
        y=d['y_'+s]; probs=[]
        with torch.inference_mode():
            for (x,) in DataLoader(TensorDataset(torch.from_numpy(d['X_'+s])),batch_size=32): probs.append(m(x).softmax(1).numpy())
        probs=np.concatenate(probs); pred=probs.argmax(1); cm=confusion_matrix(y,pred,labels=range(27)); out[s]={'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=range(27),average='macro',zero_division=0),'correct':int((y==pred).sum()),'n':len(y),'confusion':cm.tolist()}; np.savez('results/'+s+'_predictions.npz',probs=probs,labels=y)
    Path('results/final_baseline.json').write_text(json.dumps(out,indent=2)); print({s:{k:v for k,v in r.items() if k!='confusion'} for s,r in out.items()})
if __name__=='__main__': main()
