# crowd-counting-csrnet

CSRNet (CVPR 2018) cho bài toán Crowd Counting trên ShanghaiTech Part A/B.
Pipeline dữ liệu (EDA, sinh density map, chia train/val/test) nằm ở
`eda_dataset.ipynb` / `preprocess_dataset.ipynb` — xem [implementation_guide.md](implementation_guide.md).
Phần này mô tả code mô hình, huấn luyện và tối ưu siêu tham số trong `src/`.

## Cài đặt

```powershell
python -m pip install -r requirements.txt
```

## Kiến trúc mô hình

[src/model.py](src/model.py): `CSRNet` = frontend VGG-16 (10 conv layers đầu,
pretrained ImageNet) + backend 6 dilated conv (dilation=2) + conv 1x1 đầu ra.
Input `(B, 3, H, W)` -> output `(B, 1, H/8, W/8)`, khớp với density map
`.h5` sinh ở bước tiền xử lý.

## Huấn luyện

```powershell
python -m src.train --config configs/part_b.yaml   # train thử Part B trước (hội tụ nhanh)
python -m src.train --config configs/part_a.yaml   # Part A, batch_size=1, nhiều epoch hơn
```

`configs/part_a.yaml` và `configs/part_b.yaml` chứa cấu hình đã kiểm chứng
(xem mục "Kết quả"): Adam `lr=1e-6`, không clip gradient, `weight_decay=0`,
`count_loss_weight=0.01`, `batch_size=1`, ReduceLROnPlateau. Có thể override
từng tham số qua CLI, ví dụ `--lr`, `--batch-size`, `--epochs`,
`--resume <checkpoint>` (tiếp tục cả optimizer/lr) hoặc
`--init-weights <checkpoint>` (chỉ lấy trọng số, lr/scheduler khởi động lại).

Mỗi lần chạy có một `--run-name` riêng (mặc định: timestamp), lưu dưới
`checkpoints/part_{A,B}/<run-name>/` gồm: `resolved_config.yaml` (toàn bộ
siêu tham số đã dùng), `train_log.csv` (loss/MAE/MSE từng epoch),
`checkpoint.pth.tar` (để resume) và `model_best.pth.tar`
(`epoch`, `best_prec1`, `state_dict`, `optimizer_state_dict`) — cập nhật
mỗi khi MAE val cải thiện. Loss không hữu hạn (NaN/Inf) sẽ dừng training
ngay thay vì âm thầm hỏng checkpoint.

Khi chạy xong, một dòng tổng kết (part, run-name, toàn bộ hyperparameter,
best MAE/MSE, đường dẫn checkpoint) được ghi vào **nhật ký thực nghiệm**
dùng chung cho mọi lần train/tune: `reports/experiment_log.csv` +
bản Markdown tự sinh `reports/EXPERIMENT_LOG.md` (để đưa thẳng vào báo cáo
bàn giao, cạnh `reports/DATA_EDA_REPORT.md`). Có thể render lại thủ công:

```powershell
python -m src.experiment_log
```

## Đánh giá trên tập test

```powershell
python -m src.evaluate --part A --checkpoint checkpoints/part_A/model_best.pth.tar
python -m src.evaluate --part B --checkpoint checkpoints/part_B/model_best.pth.tar
```

So kết quả MAE/MSE với ngưỡng nghiệm thu trong `evals/benchmark_spec.json`
(Part A: MAE≤68.0/MSE≤115.0, Part B: MAE≤11.5/MSE≤18.0).

## Kết quả

| Part | Run | MAE test | MSE (RMSE) test | Ngưỡng nghiệm thu |
|---|---|---|---|---|
| A | `real_run_partA_v3` (cũ) | ≈ 372 (val) | — | MAE ≤ 68, MSE ≤ 115 |
| A | **`local_v3`** | **93.73** | 139.82 | chưa đạt |
| A | `local_v4` (warm restart từ `local_v3`) | 94.07 | 138.65 | chưa đạt |
| B | `real_run_partB_v2` (cũ) | ≈ 83 (val) | — | MAE ≤ 11.5, MSE ≤ 18 |
| B | **`local_v3`** | **12.71** | 20.24 | gần đạt (val MAE 10.81) |

Diễn giải nhanh: Part B (trung bình ≈124 người/ảnh) sai trung vị ≈ 8%/ảnh;
Part A (≈433 người/ảnh, tối đa >2000) sai lớn hơn và có xu hướng đếm thừa
(lệch trung bình +31 người).

Những gì đã thử (chi tiết trong `reports/EXPERIMENT_LOG.md`):

- Run cũ không học vì SGD `lr=1e-7` + `clip_grad_norm=10` giới hạn mỗi bước
  cập nhật ở mức ~1e-6 (thí nghiệm ảnh giả: 2/40 người sau 150 bước, so với
  37/40 khi bỏ clip và dùng Adam).
- Adam `lr=1e-5`: học nhanh nhưng tổng số người dao động mạnh giữa các epoch
  (val MAE Part B 17–108). Tăng batch lên 4 không hết dao động; `weight_decay`
  1e-4 hay 0 cho kết quả giống hệt nhau.
- Adam `lr=1e-6` + count loss 0.01 ổn định hơn rõ; ReduceLROnPlateau hạ lr
  dần đưa Part B xuống val MAE 10.81.
- Part A: tập val chỉ 30 ảnh nên MAE val nhiễu, lr bị hạ sớm; warm restart
  (`local_v4`) cải thiện val (84.8 → 79.8) nhưng không cải thiện test.

Hướng cải thiện tiếp nếu còn thời gian: train Part A lâu hơn (bài báo gốc dùng
400 epoch), augmentation theo tỉ lệ (scale), dùng tập val lớn hơn để
scheduler/chọn checkpoint ít nhiễu hơn.

## Train lại trên Google Colab

Mở [colab_train.ipynb](colab_train.ipynb) trên Colab (Runtime → T4 GPU) và chạy
lần lượt các cell: notebook clone repo, tải `tthien/shanghaitech` từ Kaggle (cần
`kaggle.json`), sinh density map bằng `python -m src.preprocess`, train Part B
rồi Part A (checkpoint lưu trên Google Drive, tự resume nếu bị ngắt), đánh giá
trên tập test và tải về file zip `checkpoints/` + `reports/`. Giải nén zip vào
thư mục dự án là demo dùng được ngay.

`src/preprocess.py` sinh `.h5` theo đúng công thức của `preprocess_dataset.ipynb`
nhưng nhanh hơn nhiều (mỗi đầu người chỉ cộng một patch Gaussian nhỏ) và bảo
toàn chính xác số người (sum-pool 8×8).

## Demo đếm người

Giao diện web (Streamlit): tải ảnh lên, chọn model Part A / Part B, xem số
người ước lượng và heatmap bản đồ mật độ.

```powershell
python -m pip install streamlit
streamlit run demo/app.py
```

Hoặc dùng dòng lệnh cho một ảnh:

```powershell
python -m src.predict --part A --image path/to/img.jpg --save-overlay overlay.jpg
```

Demo tự liệt kê mọi `checkpoints/part_{A,B}/<run>/model_best.pth.tar`; run nào
đã chạy `src.evaluate --dump-predictions` (có `test_predictions.json`) được xếp
trước theo MAE test thấp nhất, và demo chỉ dùng run đứng đầu (model tốt nhất,
tên run và MAE test hiện ở sidebar). Checkpoint không nằm trong git (quá lớn): lấy `checkpoints/part_A/local_v3/`
và `checkpoints/part_B/local_v3/` từ máy đã train. Ảnh lớn được thu nhỏ để cạnh dài tối đa
1024px (chỉnh được trong sidebar / `--max-side`). Part A phù hợp ảnh đám
đông dày đặc, Part B phù hợp ảnh đường phố thưa hơn.

## Tối ưu siêu tham số (Optuna)

```powershell
python -m src.tune --part B --n-trials 30 --epochs-per-trial 8
python -m src.tune --part A --n-trials 20 --epochs-per-trial 5 --max-train-images 80
```

Tìm kiếm `lr`, `momentum`, `weight_decay`, `crop_ratio` (và `batch_size` cho
Part B) để tối thiểu hoá MAE trên tập val, dùng TPE sampler + median pruner
để bỏ sớm các trial phân kỳ. Kết quả ghi vào
`configs/part_{A,B}_best_hparams.json`, dùng để cập nhật lại
`configs/part_a.yaml` / `part_b.yaml` trước khi chạy full training. Mỗi study
cũng tự thêm một dòng vào `reports/experiment_log.csv` / `EXPERIMENT_LOG.md`
giống như training, nên lịch sử tuning và các lần train full đều nằm chung
một nhật ký.