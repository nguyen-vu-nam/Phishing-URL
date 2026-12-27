# thiết lập môi trường chạy
bước đầu : cài môi trường 
    - cài đặt môi trường , tối thiểu phải là py 3.12 .
    - sau đó chạy lệnh :  python -m pip install -r requirements.txt , để cài đặt các thư viện cần thiết.
bước 2 :  train model
    - khi đã cài xong thư viện, truy cập thư mục train 
    - chạy lần lượt :
        + read_data.py :  Đọc 3 bộ dữ liệu, tổng hợp URL và chuẩn hóa nhãn 0/1. Xuất raw_urls.csv.
        + filter_data.py : Làm sạch dữ liệu, loại trùng, phân tách URL và trích xuất đặc trưng. Xuất features.csv.
        + train.py : Chia Train/Validation/Test, huấn luyện Random Forest, đánh giá và giải thích bằng SHAP. Xuất model.pkl.
        + optimize_threshold.py : Tối ưu hai ngưỡng phân loại 3 mức trên Validation, cập nhật model.pkl mà không cần huấn luyện lại.

    - sau khi chạy đủ 4 file trên , sẽ ra được kết quả cuối cùng là model.pkl

# hướng dẫn chạy 
1. Tải model
    - Sử dụng cloudpickle để tải model:

    import cloudpickle

        with open("train/model.pkl", "rb") as f:
            model = cloudpickle.load(f)
2. Tham số đầu vào
    - Model nhận một danh sách URL dạng chuỗi : url = "https://chatgpt.com/" , Truyền vào model dưới dạng [url].

3. Các hàm dự đoán và giá trị trả về
    - Hàm : model.predict([url]) _ Giá trị trả về : [0] là an toàn, [1] là phishing.
    - Hàm : model.predict_proba([url]) _ Giá trị trả về : Mảng hai điểm dự đoán: [[an toàn, phishing]].
    - Hàm : model.predict_risk([url]) _ Giá trị trả về : An toàn, chưa đủ an toàn hoặc nguy hiểm.

    - Ví dụ kết quả giả định:
    model.predict_proba([url])
    # [[0.92, 0.08]]

    Tương ứng với điểm an toàn 92% và điểm phishing 8%.
    
4. Ngưỡng phân loại

    - Ví dụ ngưỡng mặc định của model sau khi tối ưu (có thể thay đổi khi train lại):
    - Điểm phishing : Dưới 24,10% _ Kết quả : An toàn.
    - Điểm phishing : Từ 24,10% đến dưới 67,30% _ Kết quả : Chưa đủ an toàn.
    - Điểm phishing : Từ 67,30% trở lên _ Kết quả : Nguy hiểm – Phishing.
    - optimize_threshold.py:  sử dụng thuật toán Grid Search (tìm kiếm trên lưới) tự động tìm kiếm hàng nghìn cặp ngưỡng ,vhương trình tạo khoảng 1.001 giá trị ngưỡng từ 0 đến 1, với bước xấp xỉ 0,001.
    - Các ngưỡng trên đã được lưu trong model nên không cần viết lại điều kiện phân loại.

    - Có thể truyền thêm hai tham số at và ps vào model.predict_risk() để đặt ngưỡng riêng theo đơn vị phần trăm:
        + at: ngưỡng an toàn.
        + ps: ngưỡng nguy hiểm.

    - Nếu không truyền at và ps, hoặc cả hai đều là None, model sử dụng ngưỡng mặc định đã lưu sau khi chạy optimize_threshold.py.

        result = model.predict_risk([url])[0]

    - Nếu muốn dùng ngưỡng riêng, ví dụ:

        at = 40
        ps = 70
        result = model.predict_risk([url], at=at, ps=ps)[0]

        + Điểm phishing từ 0% đến 40%: An toàn.
        + Điểm phishing trên 40% đến dưới 70%: Chưa đủ an toàn.
        + Điểm phishing từ 70% đến 100%: Nguy hiểm – Phishing.

    - Phải truyền cả hai tham số và đảm bảo 0 <= at < ps <= 100.
    - Ngưỡng riêng chỉ áp dụng cho lần gọi hàm, không thay đổi model.pkl, điểm dự đoán hay ngưỡng mặc định. Không cần train lại khi thay đổi at và ps.

5. Code sử dụng hoàn chỉnh 
    - được viết tronng test.py
    - Không cần tự tách URL, trích xuất đặc trưng hay xử lý ngưỡng. Toàn bộ quá trình đã được tích hợp trong model.pkl.


* Lưu ý: điểm dự đoán không phải xác suất an toàn tuyệt đối của website.