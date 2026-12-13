"""Live inference with original baseline and any available comparison checkpoints."""
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider,Button
from stgcn import STGCN,BONES,NTU_BONES
from multidata import load_data
import argparse

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['utd','ntu60','ntu120'],default='utd'); p.add_argument('--trust-pickle',action='store_true'); p.add_argument('--limit',type=int,default=0); p.add_argument('--seed',type=int,default=42); p.add_argument('--results'); a=p.parse_args(); torch.set_num_threads(2); _,_,test,classes,joints=load_data(a.dataset,a.seed,a.limit,a.trust_pickle); models={}; root=Path(a.results or ('results/expanded' if a.dataset=='utd' else 'results/'+a.dataset)); bones=BONES if joints==20 else NTU_BONES
    paths={'30-epoch baseline':Path('results/best_stgcn.pt')} if a.dataset=='utd' else {} 
    for method in ['supervised','simclr','moco','supcon']:
        full=root/f'{method}_1.0_none.pt'; smoke=Path(f'results/smoke/{method}_1.0_none.pt')
        if full.exists(): paths[method+' (expanded)']=full
        elif a.dataset=='utd' and smoke.exists(): paths[method+' (1-epoch smoke)']=smoke
    for name,path in paths.items():
        model=STGCN(classes,joints); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model_state_dict']); models[name]=model.eval()
    fig=plt.figure(figsize=(13,7)); ax=fig.add_subplot(121,projection='3d'); panel=fig.add_subplot(122); fig.subplots_adjust(bottom=.22); state={'i':min(4,len(test)-1),'f':0,'play':True}
    def draw():
        i,f=state['i'],state['f']; x,_=test[i]; ax.clear()
        for m in range(x.shape[-1]):
            pts=x[:,f,:,m].T.numpy()
            if not np.any(pts): continue
            ax.scatter(*pts.T); 
            for u,v in bones: ax.plot(*pts[[u,v]].T,color='teal' if m==0 else 'orange')
        r=max(1.5,float(x.abs().max())); ax.set(xlim=(-r,r),ylim=(-r,r),zlim=(-r,r),title=f'{a.dataset} | Test sequence {i+1} | frame {f+1}/64'); ax.view_init(elev=15,azim=-90,vertical_axis='y'); fig.canvas.draw_idle()
    def predict():
        i=state['i']; x,y=test[i]; panel.clear(); panel.axis('off'); rows=[]
        with torch.inference_mode():
            for name,model in models.items():
                p=model(x.unsqueeze(0)).softmax(1)[0]; j=int(p.argmax()); rows.append([name,str(j+1),f'{float(p[j]):.1%}', 'Correct' if j==y else 'Wrong'])
        panel.set_title(f'Ground truth: Action {int(y)+1}'); table=panel.table(cellText=rows or [['No checkpoint','—','—','—']],colLabels=['Model','Action','Score','Result'],loc='center',colWidths=[.48,.15,.17,.2]); table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1,2); draw()
    def select(v): state.update(i=int(v),f=0); predict()
    slider=Slider(fig.add_axes([.2,.11,.6,.04]),'Sequence',0,len(test)-1,valinit=state['i'],valstep=1); slider.on_changed(select)
    button=Button(fig.add_axes([.4,.035,.2,.05]),'Play / Pause'); button.on_clicked(lambda _:state.update(play=not state['play']))
    def tick():
        if state['play']: state['f']=(state['f']+1)%64; draw()
    timer=fig.canvas.new_timer(interval=100); timer.add_callback(tick); predict(); timer.start(); plt.show()
if __name__=='__main__': main()
