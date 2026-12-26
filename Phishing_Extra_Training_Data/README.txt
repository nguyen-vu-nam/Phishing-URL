BỘ DỮ LIỆU URL BỔ SUNG - TRAIN PHISHING DETECTOR
Ngày thu thập: 26/12/2026 (giờ Việt Nam).

1. File data/extra_urls.csv
   - 26.453 URL: 15.717 legitimate (label=0), 10.736 phishing (label=1).
   - url,label,source được read_data.py đọc; các cột còn lại ghi nguồn, tổ chức,
     quốc gia (nếu có), group tên miền, cơ sở gán nhãn và thời điểm.
   - Không có URL tạo giả; không đổi HTTP thành HTTPS hoặc ngược lại để tạo mẫu.
     Chỉ chuẩn hóa đường dẫn gốc của URL công khai và bỏ fragment.
   - Đã lọc trùng theo khóa URL chuẩn hóa với 758.882 dòng dữ liệu gốc + bộ
     bổ sung cũ; loại toàn bộ 1.057 nhóm tên miền từ bộ test 2.000 URL cũ.
   - Mỗi nhóm tên miền tối đa 65 URL legitimate và 15 URL phishing bổ sung.
   - Không sử dụng thứ hạng Tranco để tự gán nhãn.

2. Nguồn và mức độ tin cậy:
   * PhishTank: 10.736 URL HTTPS, nguồn ghi verified=yes và online=yes tại
     snapshot dữ liệu. Không truy cập những URL phishing để xác minh.
     Nguồn: https://phishtank.org/developer_info.php
     Snapshot: https://data.phishtank.com/data/online-valid.csv.gz
     Giấy phép bản dữ liệu dẫn xuất PhishTank: CC BY-SA 2.5.
     https://phishtank.org/terms.php
     https://creativecommons.org/licenses/by-sa/2.5/
     Attribution: PhishTank (OpenDNS/Cisco, cộng đồng PhishTank).
     Thay đổi: lọc HTTPS, loại trùng/nhóm test, chọn tối đa 15 URL mỗi nhóm,
     bỏ URL nghi có thông tin cá nhân hoặc thông tin xác thực, thêm nhãn và metadata.
   * ROR Research Organization Registry: release v2.17, 14/12/2026,
     DOI https://doi.org/10.5281/zenodo.25205091, metadata CC0 1.0.
     https://ror.readme.io/docs/data-dump
     9.243 URL công bố trong danh bạ chính thức; 745 URL được tìm thấy trong
     liên kết homepage chính thức, 6 URL homepage nhận HTTP 200.
     URL danh bạ là nhãn hợp pháp suy định từ nguồn, chưa xác minh từng trang.
     Link từ homepage không được mở từng link, có thể đã thay đổi/hỏng.
   * GSA Site Scanning: 5.723 URL thuộc danh sách website chính phủ công khai,
     scan thành công HTTP 200 với URL cuối cùng hoặc metadata/cùng domain.
     https://open.gsa.gov/api/site-scanning-api/
     https://api.gsa.gov/technology/site-scanning/data/site-scanning-live-filtered-latest.csv
     4.103 URL cuối cùng có HTTP 200; 1.305 URL đích ban đầu cùng domain;
     184 canonical URLs và 131 URL metadata Open Graph do nguồn công bố.

   Nhãn legitimate không có nghĩa đã được kiểm tra malware hoặc đảm bảo an toàn
   tuyệt đối. Không mở các URL trong dataset; chỉ sử dụng chuỗi URL để train.
   Số liệu bổ sung các nhóm cấu trúc có thể chồng lấn.

3. Sử dụng với V5 (giữ nguyên filter_data.py, train.py và evaluate.py):
   Giải nén vào thư mục url_phising, ghi đè train/read_data.py.
   Dữ liệu mới ở data/extra_urls.csv; loader sẽ tự đọc nếu có.
   Chạy:
     python train/read_data.py
     python train/filter_data.py
     python train/train.py
     python evaluation/evaluate.py
   Có thể chỉ định file khác: python train/read_data.py --extra-data <path>
   Không đổi ngưỡng hoặc chọn model dựa vào kết quả bộ test 2.000 mẫu đã xem.
   Dùng bộ test đó để so sánh hồi quy; đánh giá cuối cùng cần tập test độc lập mới.

4. collection_report.json: báo cáo số lượng, cấu trúc, nguồn và kiểm tra trùng.
   Dữ liệu ROR bổ sung được chọn có mục tiêu, không phải mẫu ngẫu nhiên toàn
   bộ web ngoài thực tế. Chưa train và chưa biết mức thay đổi accuracy.
