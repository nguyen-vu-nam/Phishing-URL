TẬP KIỂM THỬ ĐỘC LẬP PHISHING URL
Ngày thu thập: 26/12/2026
2000 URL (1000 legitimate/0, 1000 phishing/1).

Kiểm tra chống trùng lặp:
- Đối chiếu 758.882 dòng từ 4 bộ gốc và benign_urls.csv bổ sung.
- Không trùng URL chuẩn hóa hoặc nhóm registered domain với dữ liệu có nhãn đã dùng train.
- Nhóm tên miền được xác định bằng tldextract với Public Suffix List gồm private suffix, giống pipeline V3.
- Không giao nhau giữa nhóm domain an toàn và phishing trong test.
- Không tính 1 triệu tên miền Tranco không nhãn vào tập train có nhãn; đó là thông tin rank độc lập cho đặc trưng.
- Loại cả nhóm URL phishing đã được kiểm tra thủ công trước đó.

Nguồn:
- Phishing: OpenPhish Community Feed, các snapshot công khai theo commit GitHub. Không truy cập website phishing.
  https://github.com/openphish/public_feed
  https://www.openphish.com/phishing_feeds.html
- An toàn dự kiến: website trường đại học và tổ chức .gov được ghi trong danh mục công khai, sitemap hoặc liên kết thực từ homepage.
  https://github.com/Hipo/university-domains-list
  https://github.com/cisagov/dotgov-data
- 1000 URL an toàn có nguồn quan sát công khai (sitemap, liên kết homepage hoặc homepage phản hồi); 0 URL là trang chủ được công bố trong danh mục trường học, chưa kiểm tra trực tiếp.
- Có 950 URL an toàn có Path nội dung hoặc Query. Tập an toàn thiên về tổ chức giáo dục và chính phủ, không đại diện cho toàn bộ Internet.
- Nhãn phishing theo feed và nhãn an toàn theo nguồn công khai đều không phải chứng nhận an toàn tuyệt đối. Không kiểm tra nội dung hay mã độc.
- Đây là tập test độc lập, KHÔNG gộp vào tập train, KHÔNG dùng để chọn ngưỡng rồi báo cáo lại trên chính tập này.

Cách chạy trên máy Windows:
1. Giải nén thư mục evaluation/ vào thư mục gốc url_phising/ (cùng cấp train/).
2. Đã có train/model.pkl do chính bạn train V3.
3. Chạy: python evaluation/evaluate.py
   Tuỳ chọn: python evaluation/evaluate.py --model train/model.pkl
4. Kết quả: test_predictions.csv, evaluation_metrics.json, confusion_matrix.csv.
   File code chỉ chạy model trên chuỗi URL. Tuyệt đối không truy cập URL phishing trong CSV.
