# NHẬT KÝ THỰC NGHIỆM (EXPERIMENT LOG)

_Tự động sinh từ `reports\experiment_log.csv` — 7 thí nghiệm._

| Thời gian | Loại | Part | Run | Commit | Optim | LR | Momentum | WD | Batch | Crop | Epochs/Trials | Best MAE | Best MSE | Checkpoint/Output |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-27 22:10:50 | train | B | real_run_partB_v1 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 8 | 0.5 | 10 | 83.472 | 113.381 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_B\real_run_partB_v1\model_best.pth.tar |
| 2026-11-27 23:51:20 | train | A | real_run_partA_v1 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 1 | 0.5 | 8 | 386.365 | 526.49 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_A\real_run_partA_v1\model_best.pth.tar |
| 2026-11-28 00:22:44 | tune | B | real_tune_partB_v1 | c97b3bc | sgd | 6.358358856676244e-07 | 0.9420494351134859 | 1.0994335574766187e-05 | 1 | 0.6409729556485984 | 4 trials x 1 epochs | 82.733 |  | D:\Deep leaning\crowd-counting-csrnet\configs\part_B_best_hparams.json |
| 2026-11-28 08:20:30 | train | B | real_run_partB_v2 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 8 | 0.5 | 40 | 82.889 | 112.376 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_B\real_run_partB_v2\model_best.pth.tar |
| 2026-11-28 12:01:26 | train | A | real_run_partA_v2 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 1 | 0.5 | 30 | 385.123 | 522.223 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_A\real_run_partA_v2\model_best.pth.tar |
| 2026-11-28 18:59:38 | train | B | real_run_partB_v3 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 8 | 0.5 | 55 | 82.889 | 112.376 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_B\real_run_partB_v2\model_best.pth.tar |
| 2026-11-28 19:56:32 | train | A | real_run_partA_v3 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 1 | 0.5 | 50 | 371.652 | 526.19 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_A\real_run_partA_v3\model_best.pth.tar |
