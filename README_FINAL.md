# CSE 4705 final presentation package
Run all commands from this folder. Python 3.10–3.12 recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch numpy scipy scikit-learn matplotlib
python src/evaluate.py
python src/demo.py
```
Alternatively, open `demo.html` directly in a browser (offline cached actual predictions). No Python required. The Python demo performs live inference on the selected stored sequence; neither demo uses a live camera.

Full comparison (GPU recommended; defaults 30 pretraining and 30 classifier epochs):
```powershell
python src/train_simclr.py --epochs 30 --classifier-epochs 30 --output results/comparison
```
The included pilot used `--epochs 3 --classifier-epochs 3 --output results/pilot`. It uses one training example per class (27 total, 8.36% of 323) for the nominal 10% setting; full labels are 323. Both methods use identical subsets and classifier epoch budgets; SimCLR receives extra unlabeled training. Only training subjects enter pretraining, validation selects checkpoints, test is used for final reporting. One seed (42), not a statistically conclusive comparison. The original 30-epoch checkpoint is a separate experiment. Existing original baseline metrics are preserved. No full 30-epoch SimCLR run is included.
