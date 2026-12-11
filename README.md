# crowd-counting-csrnet

Bài tập lớn môn Học sâu: phân tích và xây dựng mô hình học sâu đếm số người
trong đám đông (crowd counting) bằng CSRNet trên bộ dữ liệu ShanghaiTech Part A/B.

## Cấu trúc

| Thư mục / tệp | Nội dung |
|---|---|
| `eda_dataset.ipynb` | Phân tích khám phá dữ liệu |
| `part_{A,B}_{train,val,test}.json` | Danh sách ảnh của từng tập |
| `src/preprocess.py` | Sinh bản đồ mật độ `.h5` từ nhãn `.mat` |
| `src/dataset.py` | Đọc ảnh + bản đồ mật độ, cắt ngẫu nhiên, lật ngang |
| `src/model.py` | CSRNet: frontend VGG-16 + backend 6 lớp dilated conv |
| `src/train.py`, `configs/part_{a,b}.yaml` | Huấn luyện và cấu hình |
| `src/evaluate.py` | Đánh giá MAE / MSE trên tập test |
| `src/predict.py`, `demo/app.py` | Suy luận và ứng dụng demo Streamlit |
| `reports/` | Báo cáo và hình |

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dữ liệu ShanghaiTech đặt tại `Crowd_Counting_ShanghaiTech/ShanghaiTech/`, sau đó:

```powershell
python -m src.preprocess
```

## Huấn luyện và đánh giá

```powershell
python -m src.train --config configs/part_b.yaml --run-name local_v3
python -m src.train --config configs/part_a.yaml --run-name local_v3
python -m src.evaluate --part B --checkpoint checkpoints/part_B/local_v3/model_best.pth.tar --dump-predictions checkpoints/part_B/local_v3/test_predictions.json
```

Cấu hình: Adam `lr=1e-6`, `weight_decay=0`, `batch_size=1`,
count loss `0.01`, giảm lr ×0,5 sau 10 epoch MAE val không cải thiện.

## Kết quả (mô hình dùng trong demo)

| Part | MAE test | MSE test | Ngưỡng nghiệm thu |
|---|---|---|---|
| A | 93,73 | 139,82 | MAE ≤ 68, MSE ≤ 115 |
| B | 12,71 | 20,24 | MAE ≤ 11,5, MSE ≤ 18 |

## Demo

```powershell
.\.venv\Scripts\python.exe -m streamlit run demo/app.py
```

Mở http://localhost:8501, chọn Part A (cảnh rất đông) hoặc Part B (đường phố),
tải ảnh lên để xem số người ước lượng và bản đồ mật độ. Dòng lệnh cho một ảnh:

```powershell
python -m src.predict --part B --image path/to/img.jpg --save-overlay overlay.jpg
```

Checkpoint không nằm trong git (quá lớn): demo cần
`checkpoints/part_A/local_v3/` và `checkpoints/part_B/local_v3/`
(gồm `model_best.pth.tar` và `test_predictions.json`) chép từ máy đã train.
