import cloudpickle

with open("train/model.pkl", "rb") as f:
    model = cloudpickle.load(f)

while True:

    url = input("\nNhập URL (exit để thoát): ").strip()

    if url.lower() == "exit":
        break

    try:
        score = model.predict_proba([url])[0, 1]
        result = model.predict_risk([url])[0]

        print(f"Điểm an toàn: {100 - score * 100:.2f}%")
        print(f"Điểm phishing: {score * 100:.2f}%")
        print(f"Kết quả: {result}")

    except Exception as e:
        print("Lỗi:", e)