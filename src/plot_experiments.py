import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--results',default='results/expanded'); a=p.parse_args(); root=Path(a.results); d=json.loads((root/'metrics.json').read_text()); rows=d['runs']
for metric in ['accuracy','macro_f1']:
    fig,ax=plt.subplots(figsize=(8,5))
    for method in sorted({r['method'] for r in rows}):
        rs=sorted([r for r in rows if r['method']==method and r['omitted_augmentation']=='none'],key=lambda r:r['fraction']); ax.plot([str(round(r['fraction']*100))+'%' for r in rs],[100*r['test'][metric] for r in rs],marker='o',label=method)
    ax.set(xlabel='Nominal label budget',ylabel=metric+' (%)',ylim=(0,100)); ax.legend(); fig.tight_layout(); fig.savefig(root/(metric+'.png'),dpi=160); plt.close(fig)
rs=[r for r in rows if r['method']=='simclr' and r['fraction']==.1]
if len(rs)>1:
    fig,ax=plt.subplots(figsize=(8,5)); ax.barh([r['omitted_augmentation'] for r in rs],[100*r['test']['accuracy'] for r in rs]); ax.set(xlabel='Test accuracy (%)',title='Leave-one-augmentation-out'); fig.tight_layout(); fig.savefig(root/'ablation.png',dpi=160); plt.close(fig)
for r in rows:
    if r['fraction']!=1 or r['omitted_augmentation']!='none' or 'confusion' not in r['test']: continue
    fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(r['test']['confusion'],cmap='Blues'); fig.colorbar(im,ax=ax); ax.set(title=r['method']+' test confusion matrix',xlabel='Predicted class (zero-based)',ylabel='Actual class (zero-based)'); fig.tight_layout(); fig.savefig(root/(r['method']+'_confusion.png'),dpi=160); plt.close(fig)
