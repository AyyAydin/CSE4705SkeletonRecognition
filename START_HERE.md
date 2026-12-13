# CSE 4705 — all three datasets
Run commands from CSE4705_Project. Keep your original project backup.

1. Install dependencies: `python -m pip install torch numpy scipy scikit-learn matplotlib pandas tqdm`
2. Check CUDA: `python -c "import torch; print(torch.cuda.is_available())"`
3. Put official, trusted `ntu60_3d.pkl` and `ntu120_3d.pkl` under `data/ntu/`. The flag `--trust-pickle` explicitly permits Python pickle deserialization, which can execute code. Antivirus checks are not guarantees. Files are not bundled. The loader holds raw annotations in RAM; only resampling is lazy. Close other apps if memory is tight.
4. Full UTD: `python src/run_experiments.py --dataset utd --epochs 30 --classifier-epochs 30 --ablation`
5. NTU60 pilot: `python src/run_experiments.py --dataset ntu60 --trust-pickle --limit 1000 --epochs 3 --classifier-epochs 3 --methods supervised simclr --output results/ntu60_pilot`
6. Full NTU60: `python src/run_experiments.py --dataset ntu60 --trust-pickle --epochs 30 --classifier-epochs 30 --batch-size 16`
7. Full NTU120: same command with `--dataset ntu120`.
8. Plots: `python src/plot_experiments.py --results results/ntu60` (or results/expanded, results/ntu120, results/ntu60_pilot).
9. Demo: `python src/demo_compare.py --dataset utd` or `python src/demo_compare.py --dataset ntu60 --trust-pickle` (requires full-label checkpoints for predictions; for pilot add `--limit 1000 --results results/ntu60_pilot`). Browser demo.html is UTD only, cached original model predictions.

All methods use the lightweight original ST-GCN, not the official full-size MMAction2 model. NTU uses 25 joints, two person slots, 64 frames, root centering, torso scale, official cross-subject train/test membership with an internal validation split by training subject. The official xsub_val membership serves as test. UTD retains original splits. Label subsets are nested seeded random selections, not guaranteed class-balanced. SupCon uses only labels in its budget; SimCLR and MoCo use all training samples without labels in the objective. Report actual labels and classes seen. Ablation is leave-one-out at 10% labels. Pilot limits randomly cap each split, so pilot results are NOT full benchmark results. Use separate output folders to avoid overwriting earlier experiments. One seed is not a statistically robust comparison. Do not tune against test metrics.

Verified: real UTD subset one-epoch runs and synthetic NTU-format one-epoch runs for all four methods; synthetic NTU60 demo inference initialized headlessly. Actual NTU files, full runs and GUI interaction not verified here. No NTU results are bundled. Existing UTD checkpoint and previous preliminary results preserved.
