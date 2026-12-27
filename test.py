import cloudpickle

# Không truyền ngưỡng riêng: model dùng ngưỡng đã lưu sau optimize_threshold.py.
# Muốn ghi đè chỉ cho lượt chạy này, đặt cả hai, ví dụ at = 40; ps = 70.
at = 30
ps = 70

if (at is None) != (ps is None):
    raise ValueError("Phải đặt cả at và ps, hoặc để cả hai là None.")

with open("train/model.pkl", "rb") as f:
    model = cloudpickle.load(f)

while True:
    url = input("\nNhập URL (exit để thoát): ").strip()
    if url.lower() == "exit":
        break

    try:
        phishing_index = list(model.classes_).index(1)
        score = float(model.predict_proba([url])[0, phishing_index])
        result = model.predict_risk([url], at=at, ps=ps)[0]

        print(f"Điểm an toàn: {100 - score * 100:.2f}%")
        print(f"Điểm phishing: {score * 100:.2f}%")
        print(f"Kết quả: {result}")
    except Exception as e:
        print("Lỗi:", e)
