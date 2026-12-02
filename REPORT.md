# TrafficVision

## 1. Ý tưởng

TrafficVision là ứng dụng nhận diện và đếm ô tô, người đi bộ và xe đạp từ ảnh giao thông bằng mô hình YOLO26n.

Ứng dụng hướng tới người nghiên cứu thị giác máy tính và kỹ sư phát triển hệ thống phân tích giao thông bằng camera.

Tiêu chí đánh giá khả năng sử dụng gồm mAP50, Recall và Counting MAE trên tập dữ liệu chưa sử dụng để huấn luyện.

## 2. Dữ liệu (data card)

Dữ liệu được lấy từ KITTI Raw Dataset. Ảnh được ghi hình tại Đức vào tháng 9 năm 2011, sử dụng camera màu `image_02`.

Từ kho dữ liệu gồm 6.824 ảnh thuộc 26 drive, lựa chọn 250 ảnh phục vụ bài lab.

Nguồn: https://www.cvlibs.net/datasets/kitti/raw_data.php

| Tập dữ liệu | Số ảnh | Car | Person | Bicycle |
|---|---:|---:|---:|---:|
| Train | 175 | 664 | 434 | 146 |
| Validation | 40 | 69 | 127 | 28 |
| Test | 35 | 84 | 54 | 17 |
| Tổng | 250 | 817 | 615 | 191 |

Sử dụng YOLO26n pretrained để gán nhãn tự động, sau đó kiểm tra và chỉnh sửa bằng công cụ OpenCV. Toàn bộ 250 ảnh được đánh dấu đã kiểm tra. Thời gian gán nhãn không được đo riêng.

Dữ liệu được chia theo drive với tỷ lệ 70% train, 16% validation và 14% test. Kết quả kiểm tra không phát hiện drive hoặc ảnh trùng giữa các tập.

Dữ liệu được tải từ nguồn công khai, không tự ghi hình. Việc sử dụng và phân phối cần tuân thủ điều khoản của KITTI. Ứng dụng không thực hiện nhận dạng danh tính hoặc đọc biển số xe. Chưa thực hiện làm mờ khuôn mặt và biển số.

Bằng chứng: `dataset/manifest.csv`, `dataset/summary.json` và `dataset/reviewed.json`.

## 3. Model và train

Sử dụng mô hình YOLO26n cho bài toán Object Detection với ba lớp: car, person và bicycle. Mô hình được lựa chọn vì có kích thước nhỏ, tốc độ xử lý nhanh và phù hợp với tài nguyên GPU laptop.

| Thông số | Cấu hình |
|---|---|
| Model | YOLO26n |
| Pretrained weights | yolo26n.pt |
| GPU | NVIDIA RTX 4050 Laptop 6 GB |
| Python | 3.11.9 |
| PyTorch | 2.11.0+cu128 |
| Ultralytics | 8.4.225 |
| Image size | 640 |
| Batch size | 8 |
| Epoch tối đa | 30 |
| Epoch thực tế | 11 |
| Best epoch | 1 |
| Patience | 10 |
| Seed | 42 |

Huấn luyện trên máy cá nhân bằng CUDA trong khoảng 3 phút 14 giây. Quá trình huấn luyện dừng sớm tại epoch 11 do metric lựa chọn checkpoint không cải thiện.

Kết quả validation:

| Metric | Giá trị |
|---|---:|
| Precision | 0.815 |
| Recall | 0.674 |
| mAP50 | 0.817 |
| mAP50-95 | 0.571 |

Log huấn luyện: `docs/train-log.csv`.

Cấu hình huấn luyện: `docs/train-config.yaml`.

Trọng số cuối cùng: `models/final.pt`.

![Training results](docs/results.png)

## 4. Đo trung thực

Kết quả test: mAP50 = 0.7519

Đánh giá trên 35 ảnh test với tổng cộng 155 đối tượng được gán nhãn. Confidence threshold được chọn trên tập validation là 0.3 cho bài toán đếm. Chỉ số mAP được tính theo quy trình đánh giá của Ultralytics.

| Metric | Kết quả |
|---|---:|
| Precision | 0.6639 |
| Recall | 0.7710 |
| mAP50 | 0.7519 |
| mAP50-95 | 0.5007 |
| Counting MAE | 2.0571 |
| Exact count accuracy | 17.14% |
| Mean latency | 20.13 ms |

Kết quả theo từng lớp:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Car | 0.599 | 0.869 | 0.806 | 0.574 |
| Person | 0.882 | 0.828 | 0.924 | 0.683 |
| Bicycle | 0.511 | 0.616 | 0.526 | 0.245 |

Log đánh giá: `docs/test-metrics.txt`.

Chi tiết dự đoán: `docs/test-predictions.csv`.

**Phân tích lỗi 1:**

![Error 1](docs/errors/error_1.jpg)

Car: 0 → 3; Person: 5 → 4; Bicycle: 2 → 4.

Tổng sai số là 6. Mô hình nhận diện nhầm phương tiện giống xe máy thành ô tô và xuất hiện các bounding box xe đạp chồng lấn trong vùng thiếu sáng.

**Phân tích lỗi 2:**

![Error 2](docs/errors/error_2.jpg)

Car: 1 → 4; Person: 5 → 4; Bicycle: 1 → 0.

Tổng sai số là 5. Mô hình đếm thừa ô tô, bỏ sót người và xe đạp. Đối tượng nhỏ và vùng bóng tối có thể ảnh hưởng đến khả năng nhận diện.

**Phân tích lỗi 3:**

![Error 3](docs/errors/error_3.jpg)

Car: 1 → 5.

Tổng sai số là 4. Mô hình nhận diện nhầm bụi cây ven đường thành ô tô, thể hiện lỗi nhận diện nhầm vật thể nền.

**Phân tích lỗi 4:**

![Error 4](docs/errors/error_4.jpg)

Car: 7 → 10; Person: 1 → 0; Bicycle: 1 → 1.

Tổng sai số là 4. Mô hình nhận diện nhầm một số vật thể ven đường thành ô tô và bỏ sót người tại giao lộ.

**Phân tích lỗi 5:**

![Error 5](docs/errors/error_5.jpg)

Car: 0 → 4; Person: 2 → 2; Bicycle: 0 → 0.

Tổng sai số là 4. Xuất hiện bounding box chồng lấn trên xe van và biển báo bị nhận diện nhầm thành người.

Trong năm trường hợp trên, lớp Car chiếm 17/23 sai số tuyệt đối. Một số nguyên nhân vẫn cần kiểm chứng bằng cách đối chiếu trực tiếp bounding box ground truth với kết quả dự đoán.

Chi tiết các trường hợp lỗi: `docs/errors/cases.json`.

## 5. App

Ứng dụng TrafficVision được xây dựng bằng Streamlit, cho phép người dùng tải ảnh lên hoặc lựa chọn ảnh từ dataset.

Ứng dụng sử dụng kết quả nhận diện để đếm số lượng ô tô, người và xe đạp, hiển thị bounding box, bảng thống kê, biểu đồ và thời gian xử lý.

Khi phát hiện người hoặc xe đạp, ứng dụng hiển thị cảnh báo để người dùng chú ý đến các đối tượng trong ảnh.

Demo: `docs/demo/app-screenshot.jpg`

![TrafficVision App](docs/demo/app-screenshot.jpg)

![Detection result](docs/demo/trafficvision-demo.jpg)

## 6. Thử nghiệm thêm (tuỳ chọn)

So sánh mô hình YOLO26n pretrained zero-shot với mô hình YOLO26n fine-tuned trên cùng tập test gồm 35 ảnh.

Cả hai sử dụng image size 640 và cùng GPU. Confidence threshold của từng mô hình được lựa chọn riêng trên tập validation trước khi đánh giá test.

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| Confidence | 0.2 | 0.3 |
| Counting MAE | 0.2000 | 2.0571 |
| Exact count accuracy | 80.00% | 17.14% |
| MAE Car | 0.1143 | 1.5143 |
| MAE Person | 0.0571 | 0.3143 |
| MAE Bicycle | 0.0286 | 0.2286 |
| Mean latency | 19.44 ms | 20.13 ms |

Kết quả lựa chọn confidence của mô hình fine-tuned trên validation:

| Confidence | Counting MAE |
|---|---:|
| 0.15 | 5.875 |
| 0.20 | 4.275 |
| 0.25 | 3.000 |
| 0.30 | 2.275 |
| 0.40 | 2.275 |
| 0.50 | 2.300 |

Kết quả cho thấy fine-tuning chưa cải thiện khả năng đếm so với mô hình pretrained. Nguyên nhân có thể liên quan đến kích thước dataset nhỏ, chất lượng nhãn và việc sử dụng chính mô hình pretrained để tạo nhãn sơ bộ.

Chưa đo mAP của baseline nên chỉ so sánh hai mô hình về khả năng đếm và thời gian xử lý.

Log thử nghiệm: `docs/validation-thresholds.json`, `docs/baseline-validation.json` và `docs/test-metrics.txt`.

## 7. Hạn chế và bước tiếp

Mô hình còn gặp khó khăn khi nhận diện đối tượng nhỏ, bị che khuất, thiếu sáng hoặc xuất hiện trong bối cảnh giao thông phức tạp.

Dataset có kích thước nhỏ và số lượng đối tượng Bicycle thấp hơn các lớp còn lại. Nhãn test được khởi tạo bằng mô hình pretrained nên có nguy cơ thiên lệch khi so sánh baseline với fine-tuned.

Nếu có thêm một tuần, sẽ thực hiện:

- Kiểm tra lại nhãn độc lập với mô hình pretrained.
- Bổ sung dữ liệu xe đạp và các trường hợp dễ nhận diện nhầm.
- Cải thiện chất lượng bounding box và cân bằng dữ liệu.
- Thử nghiệm cấu hình fine-tuning khác trên validation.
- Đánh giá trên tập test độc lập mới.
- Mở rộng ứng dụng sang xử lý video giao thông.

Ứng dụng hiện chỉ phục vụ mục đích thử nghiệm và học tập, không sử dụng trực tiếp trong hệ thống điều khiển xe hoặc quyết định an toàn giao thông.

## 8. Cách chạy lại

Thực hiện từ thư mục gốc repo với Python 3.11 và môi trường PyTorch hỗ trợ CUDA.

Cài đặt thư viện:

```powershell
python -m pip install -r requirements.txt
```

Kiểm tra CUDA:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

Tải pretrained weights:

```powershell
python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')"
```

Nguồn dữ liệu:

https://www.cvlibs.net/datasets/kitti/raw_data.php

Dữ liệu KITTI gốc được đặt tại `C:/dataset` trên máy thực nghiệm. Danh sách ảnh được tuyển chọn và phân chia nằm trong `dataset/manifest.csv`.

Chuẩn bị dữ liệu:

```powershell
python src/prepare_dataset.py
python src/auto_label.py
```

Nếu tạo nhãn mới, kiểm tra lần lượt các tập train, val và test:

```powershell
python src/review_labels.py
```

Kiểm tra dataset:

```powershell
python src/check_dataset.py
```

Huấn luyện:

```powershell
python src/train.py
```

Đánh giá:

```powershell
python src/evaluate.py
```

Chạy ứng dụng:

```powershell
python -m streamlit run src/app.py
```

Truy cập http://localhost:8501 để sử dụng ứng dụng.

Các đường dẫn chính:

- Dataset: `dataset/data.yaml`.
- Manifest: `dataset/manifest.csv`.
- Images: `dataset/images/`.
- Labels: `dataset/labels/`.
- Pretrained weights: `yolo26n.pt`.
- Fine-tuned weights: `models/final.pt`.
- Confidence threshold: `models/conf.txt`.
- Training log: `docs/train-log.csv`.
- Test metrics: `docs/test-metrics.txt`.
- Demo: `docs/demo/`.

Ảnh KITTI gốc không được đưa vào Git. Khi cần huấn luyện lại, tải các drive tương ứng từ nguồn KITTI và khôi phục ảnh theo manifest.

Kiểm tra bài nộp:

```powershell
python verify.py
```