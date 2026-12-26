from pathlib import Path
import argparse
import json

import cloudpickle
import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

RISK_NAMES = [
    "AN TOÀN",
    "CHƯA ĐỦ AN TOÀN",
    "NGUY HIỂM - PHISHING"
]


def divide(a, b):
    return a / b if b else None


def percent(value):
    return f"{value:.2%}" if value is not None else "N/A"


def assess_model(binary, risk):
    n_safe = risk["actual_legitimate"]
    n_phish = risk["actual_phishing"]
    correct_safe = risk["legitimate_safe"]
    correct_danger = risk["phishing_danger"]

    lines = [
        "",
        "=" * 60,
        "ĐÁNH GIÁ TỔNG THỂ MODEL",
        "=" * 60,
        "",
        "--- ĐÁNH GIÁ NHỊ PHÂN ---",
        f"Accuracy: {percent(binary['accuracy'])}",
        f"Precision phishing: {percent(binary['precision_phishing'])}",
        f"Recall phishing: {percent(binary['recall_phishing'])}",
        f"F1-score phishing: {percent(binary['f1_phishing'])}",
        f"Cảnh báo nhầm: {percent(binary['false_positive_rate'])}",
        "",
        "--- TRƯỚC KHI KIỂM TRA (NHÃN THỰC TẾ) ---",
        f"Tổng số URL: {risk['total_samples']:,}",
        f"URL an toàn: {n_safe:,}",
        f"URL phishing: {n_phish:,}",
        "",
        "--- SAU KHI KIỂM TRA (DỰ ĐOÁN 3 MỨC) ---",
        f"URL được xếp an toàn: {risk['safe_count']:,}",
        f"  Nhận diện đúng an toàn: {correct_safe:,}",
        f"  Phishing bị xếp nhầm an toàn: {risk['phishing_safe']:,}",
        "",
        f"URL được xếp nguy hiểm: {risk['danger_count']:,}",
        f"  Nhận diện đúng phishing: {correct_danger:,}",
        f"  URL an toàn bị xếp nhầm nguy hiểm: {risk['legitimate_danger']:,}",
        "",
        "--- SO SÁNH THEO NHÃN THỰC TẾ ---",
        f"URL an toàn: {correct_safe:,}/{n_safe:,} nhận diện đúng "
        f"({percent(divide(correct_safe, n_safe))})",
        f"URL phishing: {correct_danger:,}/{n_phish:,} nhận diện đúng "
        f"({percent(divide(correct_danger, n_phish))})",
        "",
        "--- URL CHƯA ĐỦ AN TOÀN ---",
        f"Tổng: {risk['uncertain_count']:,} "
        f"({percent(risk['uncertain_rate'])} tổng số URL)",
        f"  Thực tế an toàn: {risk['legitimate_uncertain']:,}",
        f"  Thực tế phishing: {risk['phishing_uncertain']:,}",
        "",
        "--- TỔNG KẾT 3 MỨC ĐỘ ---",
        f"Đã đưa ra kết luận: {risk['safe_count'] + risk['danger_count']:,}",
        f"Kết luận đúng: {correct_safe + correct_danger:,}",
        f"Kết luận sai: {risk['phishing_safe'] + risk['legitimate_danger']:,}",
        f"Độ chính xác trên URL đã kết luận: {percent(risk['selective_accuracy'])}",
        f"Tỷ lệ đưa ra kết luận: {percent(risk['decision_coverage'])}",
        f"Tỷ lệ kết luận đúng trên toàn bộ URL: {percent(risk['overall_correct_rate'])}",
        f"Phishing bị xếp an toàn: {percent(risk['false_safe_rate'])}",
        f"URL hợp pháp bị xếp nguy hiểm: {percent(risk['false_danger_rate'])}",
        f"Không kiểm thử được: {risk['error_count']:,}",
        "=" * 60
    ]

    report = "\n".join(lines)
    print(report)
    (HERE / "evaluation_assessment.txt").write_text(
        report, encoding="utf-8"
    )


def evaluate(model_path, data_path):

    # 1. Đọc model
    with model_path.open("rb") as f:
        model = cloudpickle.load(f)

    if not callable(getattr(model, "predict_risk", None)):
        raise ValueError(
            "Model hiện tại chưa hỗ trợ predict_risk(). "
            "Cần sử dụng model.pkl được train bằng train.py mới."
        )

    print("=" * 60)
    print("KIỂM THỬ MODEL NHẬN DIỆN PHISHING")
    print("=" * 60)

    print(
        "Ngưỡng nhị phân:",
        model.decision_threshold
    )

    print(
        "Ngưỡng an toàn:",
        percent(model.safe_threshold)
    )

    print(
        "Ngưỡng nguy hiểm:",
        percent(model.danger_threshold)
    )

    # 2. Đọc dữ liệu
    data = pd.read_csv(
        data_path,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    required = {"url", "label", "group", "source"}

    if not required.issubset(data.columns):
        raise ValueError(
            "CSV phải có các cột url, label, group, source."
        )

    data["label"] = pd.to_numeric(
        data["label"],
        errors="raise"
    )

    if data.empty or not data["label"].isin([0, 1]).all():
        raise ValueError("Dữ liệu hoặc nhãn không hợp lệ.")

    data["label"] = data["label"].astype(int)

    positive_index = list(model.classes_).index(1)

    data["prediction"] = pd.Series(
        pd.NA,
        index=data.index,
        dtype="Int64"
    )

    data["risk_level"] = "LỖI"
    data["phishing_score"] = np.nan
    data["safe_score"] = np.nan
    data["error"] = ""

    # 3. Thực hiện dự đoán
    def predict_batch(index):

        urls = data.loc[index, "url"].astype(str).tolist()

        predictions = np.asarray(
            model.predict(urls),
            dtype=int
        )

        scores = np.asarray(
            model.predict_proba(urls),
            dtype=float
        )[:, positive_index]

        risks = np.asarray(
            model.predict_risk(urls),
            dtype=str
        )

        if not (
            len(predictions) == len(scores)
            == len(risks) == len(index)
        ):
            raise ValueError("Số lượng kết quả không hợp lệ.")

        if not np.isin(predictions, [0, 1]).all():
            raise ValueError("Nhãn nhị phân không hợp lệ.")

        if not np.isin(risks, RISK_NAMES).all():
            raise ValueError("Mức độ rủi ro không hợp lệ.")

        if not np.isfinite(scores).all():
            raise ValueError("Điểm dự đoán không hợp lệ.")

        if not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Điểm nằm ngoài khoảng 0-1.")

        data.loc[index, "prediction"] = predictions
        data.loc[index, "phishing_score"] = scores
        data.loc[index, "safe_score"] = 1 - scores
        data.loc[index, "risk_level"] = risks

    for start in range(0, len(data), 100):

        index = data.index[start:start + 100]

        try:
            predict_batch(index)

        except Exception:

            for i in index:

                try:
                    predict_batch([i])

                except Exception as exc:
                    data.loc[i, "prediction"] = pd.NA
                    data.loc[i, "risk_level"] = "LỖI"
                    data.loc[i, "phishing_score"] = np.nan
                    data.loc[i, "safe_score"] = np.nan
                    data.loc[i, "error"] = str(exc)

        print(
            f"Đã kiểm thử "
            f"{min(start + 100, len(data)):,}/{len(data):,}",
            flush=True
        )

    # 4. Đánh giá nhị phân
    valid = data["prediction"].notna()

    y = data.loc[valid, "label"].to_numpy()

    pred = data.loc[
        valid, "prediction"
    ].astype(int).to_numpy()

    matrix = confusion_matrix(y, pred, labels=[0, 1])

    tn, fp, fn, tp = map(int, matrix.ravel())

    total = len(data)

    evaluated = int(valid.sum())

    data["correct"] = (
        data["prediction"] == data["label"]
    ).fillna(False).astype(bool)

    binary_metrics = {
        "total_samples": total,
        "evaluated_samples": evaluated,
        "failed_samples": total - evaluated,
        "coverage": evaluated / total,

        "decision_threshold": float(
            model.decision_threshold
        ),

        "accuracy": divide(tn + tp, evaluated),

        "accuracy_counting_errors_as_wrong":
            (tn + tp) / total,

        "precision_phishing": float(
            precision_score(y, pred, zero_division=0)
        ),

        "recall_phishing": float(
            recall_score(y, pred, zero_division=0)
        ),

        "f1_phishing": float(
            f1_score(y, pred, zero_division=0)
        ),

        "false_positive_rate": divide(fp, fp + tn),

        "domain_macro_accuracy": float(
            data.groupby("group")["correct"].mean().mean()
        ),

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    print("\n--- KẾT QUẢ NHỊ PHÂN ---")
    print(matrix.tolist())

    print(
        classification_report(
            y,
            pred,
            labels=[0, 1],
            target_names=["Legitimate", "Phishing"],
            zero_division=0
        )
    )

    # 5. Đánh giá 3 mức độ
    risk_matrix = pd.crosstab(
        data["label"],
        data["risk_level"]
    ).reindex(
        index=[0, 1],
        columns=RISK_NAMES + ["LỖI"],
        fill_value=0
    )

    legit_safe = int(risk_matrix.loc[0, RISK_NAMES[0]])
    legit_uncertain = int(risk_matrix.loc[0, RISK_NAMES[1]])
    legit_danger = int(risk_matrix.loc[0, RISK_NAMES[2]])

    phish_safe = int(risk_matrix.loc[1, RISK_NAMES[0]])
    phish_uncertain = int(risk_matrix.loc[1, RISK_NAMES[1]])
    phish_danger = int(risk_matrix.loc[1, RISK_NAMES[2]])

    legit_total = int((data["label"] == 0).sum())
    phish_total = int((data["label"] == 1).sum())

    safe_count = legit_safe + phish_safe

    uncertain_count = legit_uncertain + phish_uncertain

    danger_count = legit_danger + phish_danger

    error_count = int(
        (data["risk_level"] == "LỖI").sum()
    )

    decided = safe_count + danger_count

    correct = legit_safe + phish_danger

    risk_metrics = {
        "safe_threshold": float(model.safe_threshold),
        "danger_threshold": float(model.danger_threshold),

        "total_samples": total,
        "actual_legitimate": legit_total,
        "actual_phishing": phish_total,

        "safe_count": safe_count,
        "uncertain_count": uncertain_count,
        "danger_count": danger_count,
        "error_count": error_count,

        "legitimate_safe": legit_safe,
        "legitimate_uncertain": legit_uncertain,
        "legitimate_danger": legit_danger,

        "phishing_safe": phish_safe,
        "phishing_uncertain": phish_uncertain,
        "phishing_danger": phish_danger,

        "uncertain_rate": uncertain_count / total,

        "decision_coverage": decided / total,

        "selective_accuracy": divide(
            correct, decided
        ),

        "overall_correct_rate": correct / total,

        "false_safe_rate": divide(
            phish_safe, phish_total
        ),

        "false_danger_rate": divide(
            legit_danger, legit_total
        ),

        "direct_phishing_recall": divide(
            phish_danger, phish_total
        ),

        "danger_precision": divide(
            phish_danger, danger_count
        )
    }

    data["risk_correct"] = (
        (
            (data["label"] == 0)
            & (data["risk_level"] == RISK_NAMES[0])
        )
        |
        (
            (data["label"] == 1)
            & (data["risk_level"] == RISK_NAMES[2])
        )
    )

    print("\n--- MA TRẬN KIỂM THỬ 3 MỨC ĐỘ ---")

    display_matrix = risk_matrix.rename(
        index={
            0: "Thực tế an toàn",
            1: "Thực tế phishing"
        }
    )

    if error_count == 0:
        display_matrix = display_matrix.drop(columns="LỖI")

    print(display_matrix.to_string())

    # 6. Đánh giá theo nguồn
    print("\n--- ĐÁNH GIÁ THEO NGUỒN ---")

    source_stats = data.groupby("source").agg(
        samples=("url", "size"),
        binary_accuracy=("correct", "mean"),
        correct_risk_rate=("risk_correct", "mean")
    )

    print(source_stats.to_string())

    binary_metrics["by_source"] = {
        str(name): {
            "samples": int(row["samples"]),
            "accuracy_counting_errors_as_wrong":
                float(row["binary_accuracy"]),

            "risk_correct_rate":
                float(row["correct_risk_rate"])
        }

        for name, row in source_stats.iterrows()
    }

    # 7. Đánh giá theo giao thức
    print("\n--- ĐÁNH GIÁ THEO GIAO THỨC ---")

    scheme = data["url"].str.extract(
        r"^([A-Za-z][A-Za-z0-9+.-]*)://",
        expand=False
    ).fillna("NO_SCHEME").str.upper()

    for name in sorted(scheme.unique()):

        negative = (scheme == name) & (data["label"] == 0)
        positive = (scheme == name) & (data["label"] == 1)

        false_safe = int(
            (
                positive
                & (data["risk_level"] == RISK_NAMES[0])
            ).sum()
        )

        false_danger = int(
            (
                negative
                & (data["risk_level"] == RISK_NAMES[2])
            ).sum()
        )

        print(
            f"{name}: "
            f"Phishing bị xếp an toàn="
            f"{percent(divide(false_safe, int(positive.sum())))}"
            f" | Cảnh báo nguy hiểm nhầm="
            f"{percent(divide(false_danger, int(negative.sum())))}"
        )

    # 8. Lưu kết quả
    data.to_csv(
        HERE / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        matrix,
        index=["Thực tế an toàn", "Thực tế phishing"],
        columns=["Dự đoán an toàn", "Dự đoán phishing"]
    ).to_csv(
        HERE / "confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    display_matrix.to_csv(
        HERE / "risk_confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    metrics = {
        **binary_metrics,
        "risk_3_levels": risk_metrics
    }

    (HERE / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Lưu riêng các URL cần phân tích thêm
    data[
        data["risk_level"] == RISK_NAMES[1]
    ].to_csv(
        HERE / "uncertain_urls.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Lưu phishing bị nhận nhầm thành an toàn
    data[
        (data["label"] == 1)
        & (data["risk_level"] == RISK_NAMES[0])
    ].to_csv(
        HERE / "false_safe_urls.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Lưu URL hợp pháp bị nhận nhầm thành nguy hiểm
    data[
        (data["label"] == 0)
        & (data["risk_level"] == RISK_NAMES[2])
    ].to_csv(
        HERE / "false_danger_urls.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 9. Đánh giá tổng thể
    assess_model(binary_metrics, risk_metrics)

    print("\nĐã lưu các file kết quả:")

    for name in [
        "test_predictions.csv",
        "confusion_matrix.csv",
        "risk_confusion_matrix.csv",
        "evaluation_metrics.json",
        "evaluation_assessment.txt",
        "uncertain_urls.csv",
        "false_safe_urls.csv",
        "false_danger_urls.csv"
    ]:
        print("-", name)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT / "train" / "model.pkl"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=HERE / "test_independent.csv"
    )

    args = parser.parse_args()

    evaluate(args.model, args.data)