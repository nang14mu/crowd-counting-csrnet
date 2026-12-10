# NHẬT KÝ THỰC NGHIỆM (EXPERIMENT LOG)

_Tự động sinh từ `reports\experiment_log.csv` — 12 thí nghiệm._

| Thời gian | Loại | Part | Run | Commit | Optim | LR | Momentum | WD | Batch | Crop | Epochs/Trials | Best MAE | Best MSE | Checkpoint/Output |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-27 22:10:50 | train | B | real_run_partB_v1 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 8 | 0.5 | 10 | 83.472 | 113.381 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_B\real_run_partB_v1\model_best.pth.tar |
| 2026-11-27 23:51:20 | train | A | real_run_partA_v1 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 1 | 0.5 | 8 | 386.365 | 526.49 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_A\real_run_partA_v1\model_best.pth.tar |
| 2026-11-28 00:22:44 | tune | B | real_tune_partB_v1 | c97b3bc | sgd | 6.358358856676244e-07 | 0.9420494351134859 | 1.0994335574766187e-05 | 1 | 0.6409729556485984 | 4 trials x 1 epochs | 82.733 |  | D:\Deep leaning\crowd-counting-csrnet\configs\part_B_best_hparams.json |
| 2026-11-28 08:20:30 | train | B | real_run_partB_v2 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 8 | 0.5 | 40 | 82.889 | 112.376 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_B\real_run_partB_v2\model_best.pth.tar |
| 2026-11-28 12:01:26 | train | A | real_run_partA_v2 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 1 | 0.5 | 30 | 385.123 | 522.223 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_A\real_run_partA_v2\model_best.pth.tar |
| 2026-11-28 18:59:38 | train | B | real_run_partB_v3 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 8 | 0.5 | 55 | 82.889 | 112.376 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_B\real_run_partB_v2\model_best.pth.tar |
| 2026-11-28 19:56:32 | train | A | real_run_partA_v3 | c97b3bc | sgd | 1e-07 | 0.95 | 0.0005 | 1 | 0.5 | 50 | 371.652 | 526.19 | D:\Deep leaning\crowd-counting-csrnet\checkpoints\part_A\real_run_partA_v3\model_best.pth.tar |
| 2026-12-09 22:54:46 | train | B | exp_b4_lr1e-5 | 2b3c5e7 | adam | 1e-05 | 0.95 | 0.0 | 4 | 0.5 | 12 | 16.732 | 24.815 | D:\datasets_dl\exp\exp_b4_lr1e-5\model_best.pth.tar |
| 2026-12-09 23:02:56 | train | B | exp_b1_lr1e-6 | 2b3c5e7 | adam | 1e-06 | 0.95 | 0.0 | 1 | 0.5 | 12 | 22.81 | 36.961 | D:\datasets_dl\exp\exp_b1_lr1e-6\model_best.pth.tar |
| 2026-12-09 23:11:33 | train | B | exp_b1_lr1e-6_cnt0.01 | 2b3c5e7 | adam | 1e-06 | 0.95 | 0.0 | 1 | 0.5 | 12 | 21.733 | 34.8 | D:\datasets_dl\exp\exp_b1_lr1e-6_cnt0.01\model_best.pth.tar |
| 2026-12-10 00:16:06 | train | B | local_v3 | 2b3c5e7 | adam | 1e-06 | 0.95 | 0.0 | 1 | 0.5 | 100 | 10.81 | 17.893 | D:\kì 1 năm 4\h\Crowd-counting-csrnet\checkpoints\part_B\local_v3\model_best.pth.tar |
| 2026-12-10 09:56:55 | train | A | local_v4 | a12c0c5 | adam | 1e-06 | 0.95 | 0.0 | 1 | 0.5 | 100 | 79.842 | 124.884 | D:\kì 1 năm 4\h\Crowd-counting-csrnet\checkpoints\part_A\local_v4\model_best.pth.tar |
