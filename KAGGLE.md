# Kaggle – hướng dẫn

Bật GPU và Internet. Giải nén ZIP, cd vào thư mục project.

1. `!nvidia-smi`
2. `!pip install -r requirements.txt`
3. Cung cấp ba JSONL gốc trong `data/raw` (juliet, bigvul, nvd; trường code, label, language). Script tải dữ liệu hiện dùng nguồn thay thế chưa xác minh; không tự động chạy trong pipeline.
4. `!bash scripts/run_pipeline.sh`

`outputs/` chứa Table II–V tính từ dữ liệu và dự đoán thật; Table III có thêm CSV mean/SD, Table V có SD. Table IV kế thừa Table III. `artifacts/models/` chứa trọng số mới. `paper_tables/` chứa bảng tham chiếu độc lập, có SOURCE.txt. Không ép giá trị và không tạo dao động giả.

Chưa chạy trên GPU Kaggle; kiểm tra tương thích thư viện và nguồn dữ liệu. 30 lượt training có thể vượt giới hạn phiên và dung lượng.
