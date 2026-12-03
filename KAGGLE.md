# Kaggle
Bật GPU và Internet; giải nén ZIP, cd vào thư mục dự án.

1. `!nvidia-smi`
2. `!pip install -r requirements.txt`
3. `!bash scripts/run_pipeline.sh`

Nguồn: Juliet GitHub arichardson (commit được khóa trong data/source_cache/juliet.commit ở lần tải đầu); Big-Vul Drive ID do người dùng cung cấp (CSV func_before/vul, có thể nằm trong ZIP); NVD thay thế bằng SecVulEval revision fbd4f1dc37c9a4653fad4ebd048e3f408602e444, không phải tập gốc 28.524 mẫu. Devign không thuộc Table II–V của CĐ2 nên không được tải. Không tự cập nhật hoặc nhân bản dữ liệu. Giữ data/raw/sources.json và data/source_cache giữa các phiên để tái sử dụng snapshot. Big-Vul chưa xác minh định dạng file Drive thực tế; nếu không đúng CSV/ZIP, script báo lỗi. Juliet chỉ lấy hàm good/bad có tên rõ ràng, số lượng có thể khác bài báo; ngôn ngữ Big-Vul không xác định dùng parser C++.

outputs/ chứa kết quả thực nghiệm thực tế; paper_tables/ chứa các bảng tham chiếu gốc (export độc lập). Không ép chỉ số. Table III, V tính mean và SD; IV kế thừa III. Ngưỡng ±0.01 dùng để so sánh, không dùng để sinh số liệu.

Chưa chạy GPU hay tải toàn bộ dữ liệu; nhánh DFG của bản trước chưa được hoàn thiện trong bản cập nhật nguồn dữ liệu này. 30 lượt huấn luyện có thể vượt giới hạn Kaggle.
