BỘ DỮ LIỆU BỔ SUNG NHẬN DIỆN PHISHING URL
Ngày thu thập: 25/12/2026

1. benign_urls.csv
28,752 URL công khai được gắn nhãn dự kiến legitimate (0), từ 60 tổ chức / 90 hostname.
Nguồn: sitemap công khai của website chính thức, homepage trả về HTTP 200 (có thể qua chuyển hướng nội bộ), và chỉ mục Common Crawl (URL đã được chỉ mục ghi nhận HTTP 200).
Đường dẫn thực, không sinh URL giả. Đây là nhãn suy định, không phải chứng nhận an toàn; không truy cập từng URL trang con hoặc kiểm tra mã độc.
Path khác rỗng hoặc /: 28,696; có Query: 499; dài từ 80 ký tự: 12,277.
Đã loại URL trùng trong nguồn mới và URL trùng với dữ liệu gốc, kể cả URL có nhãn phishing/mâu thuẫn. So khớp bảo thủ theo hostname, port, path, query, bỏ protocol và fragment.

2. provenance.csv
Nguồn gốc từng mẫu, tên miền tổ chức, phương thức thu thập và độ tin cậy của nhãn.

3. popular_domains_unlabelled.csv
1,000,000 tên miền theo Tranco. Đây chỉ là danh sách phổ biến (có cả CDN, hạ tầng, nền tảng nội dung người dùng); KHÔNG tự gán nhãn 0, KHÔNG đưa trực tiếp vào tập huấn luyện, KHÔNG coi là allowlist.
Nguồn: https://tranco-list.eu/top-1m.csv.zip
Last-Modified: 24/12/2026 22:21:16 UTC; SHA-256: 62cbf5f758d753614b42dac7163b9f11d71b452e30a9622a9194bdb3228fd803
Tham khảo phương pháp: https://tranco-list.eu/methodology
Tranco: Victor Le Pochat và cộng sự. Xem điều khoản/giấy phép nguồn trước khi phân phối lại.

4. site_candidates.csv
Các tổ chức được chọn và có mẫu thu thập được; dùng khảo sát tín hiệu uy tín, không tự động bảo đảm an toàn toàn miền.
5. collection_report.json: báo cáo số lượng, nguồn, lỗi thu thập, trùng lặp.
6. collector/ : mã nguồn thu thập và xử lý (đường dẫn có thể cần điều chỉnh khi chạy máy khác).

Cách dùng khi train:
- Gộp benign_urls.csv với bộ gốc sau chuẩn hóa nhãn; giữ provenance để theo dõi nguồn.
- Chia tập theo registered domain trước khi fit; tránh các URL cùng tên miền xuất hiện cả Train và Test.
- Kiểm tra các nhóm URL dài, URL có path, query và các nguồn độc lập. Không chọn ngưỡng theo tập Test.
- Hệ thống Random Forest học toàn bộ 4 nhóm đặc trưng; SHAP giải thích đóng góp theo nhóm, không coi đóng góp SHAP là xác suất độc lập.
- Không sử dụng danh sách Tranco như nhãn đầu ra hay quy tắc bỏ qua kiểm tra. Cần xác minh tên miền và các trường hợp mâu thuẫn trước khi dùng làm allowlist.

Chỉ chọn một số website lớn và giới hạn số URL trên mỗi tổ chức; không thể thu toàn bộ trang web công khai của Internet. Một số sitemap hoặc homepage không truy cập được; chi tiết trong báo cáo. Chưa huấn luyện model.
