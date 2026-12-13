"""Interactive inference on real held-out skeleton sequences."""
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
from stgcn import STGCN,BONES

def main():
    torch.set_num_threads(2); d=np.load('data/processed/utd_mhad.npz'); X,y=d['X_test'],d['y_test']; model=STGCN(); model.load_state_dict(torch.load('results/best_stgcn.pt',map_location='cpu',weights_only=True)['model_state_dict']); model.eval()
    fig=plt.figure(figsize=(11,6)); ax=fig.add_subplot(121,projection='3d'); bar=fig.add_subplot(122); fig.subplots_adjust(bottom=.23); state={'index':0,'frame':0,'playing':True}
    def draw():
        i=state['index']; f=state['frame']; pts=X[i,:,f,:,0].T; ax.clear(); ax.scatter(*pts.T,c='teal');
        for a,b in BONES: ax.plot(*pts[[a,b]].T,color='navy')
        radius=max(1.5,float(np.abs(X[i]).max())); ax.set(xlim=(-radius,radius),ylim=(-radius,radius),zlim=(-radius,radius),title=f'Test sequence {i+1} | frame {f+1}/64'); ax.view_init(elev=15,azim=-90,vertical_axis='y'); fig.canvas.draw_idle()
    def predict():
        i=state['index'];
        with torch.inference_mode(): p=model(torch.from_numpy(X[i:i+1])).softmax(1)[0].numpy()
        ids=p.argsort()[-5:]; bar.clear(); bar.barh([f'Action {j+1}' for j in ids],p[ids],color=['teal' if j==y[i] else 'steelblue' for j in ids]); bar.set(xlim=(0,1),xlabel='Softmax score',title=f'True: Action {y[i]+1} | Predicted: Action {p.argmax()+1}'); fig.suptitle('ST-GCN • live inference on held-out subjects'); draw()
    def select(v): state['index']=int(v); state['frame']=0; predict()
    slider=Slider(fig.add_axes([.2,.12,.6,.04]),'Sequence',0,len(X)-1,valinit=0,valstep=1); slider.on_changed(select)
    btn=Button(fig.add_axes([.4,.035,.2,.05]),'Play / Pause'); btn.on_clicked(lambda _:state.update(playing=not state['playing']))
    def tick():
        if state['playing']: state['frame']=(state['frame']+1)%64; draw()
    timer=fig.canvas.new_timer(interval=100); timer.add_callback(tick); predict(); timer.start(); plt.show()
if __name__=='__main__': main()
