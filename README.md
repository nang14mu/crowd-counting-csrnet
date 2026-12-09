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

`configs/part_a.yaml` và `configs/part_b.yaml` chứa siêu tham số mặc định
(SGD, lr=1e-7, momentum=0.95, weight_decay=5e-4) theo khuyến nghị tại
`reports/DATA_EDA_REPORT.md` mục 6. Có thể override từng tham số qua CLI,
ví dụ `--lr`, `--batch-size`, `--epochs`, `--resume <checkpoint>`.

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

## Train lại trên Google Colab

Các run `real_run_*` cũ không học được (val MAE Part A ≈ 372, Part B ≈ 83): cấu
hình SGD `lr=1e-7` kèm `clip_grad_norm=10` giới hạn mỗi bước cập nhật ở mức
~1e-6. Cấu hình mới trong `configs/part_{a,b}.yaml` dùng Adam `lr=1e-5`, không
clip gradient, `batch_size=1`, giảm lr khi MAE val chững lại.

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

Demo tự liệt kê mọi `checkpoints/part_{A,B}/<run>/model_best.pth.tar` và mặc
định chọn run mới nhất (đổi được trong sidebar). Ảnh lớn được thu nhỏ để cạnh dài tối đa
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