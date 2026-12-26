"""Tối ưu ngưỡng rủi ro của V7 trên Validation, không huấn luyện lại Random Forest."""
from pathlib import Path
import argparse
import json
import shutil
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

HERE = Path(__file__).resolve().parent
RISK_NAMES = ["AN TOÀN", "CHƯA ĐỦ AN TOÀN", "NGUY HIỂM - PHISHING"]


def get_validation(data):
    # Giống hệt cách chia theo domain trong train.py V7.
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    _, remain_idx = next(first.split(data, groups=data["group"]))
    remain = data.iloc[remain_idx]
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, _ = next(second.split(remain, groups=remain["group"]))
    val = remain.iloc[val_idx].copy()
    if set(val["label"]) != {0, 1}:
        raise ValueError("Validation thiếu nhãn 0 hoặc 1.")
    return val


def risk_levels(scores, safe, danger):
    return np.select(
        [scores < safe, scores >= danger],
        RISK_NAMES[::2],
        default=RISK_NAMES[1]
    )


def metrics(scores, y, safe, danger):
    low = scores < safe
    high = scores >= danger
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    fs = int((low & (y == 1)).sum())
    fd = int((high & (y == 0)).sum())
    correct = int((low & (y == 0)).sum() + (high & (y == 1)).sum())
    decided = int((low | high).sum())
    return {
        "total": len(y),
        "safe_threshold": float(safe),
        "danger_threshold": float(danger),
        "safe_count": int(low.sum()),
        "uncertain_count": len(y) - decided,
        "danger_count": int(high.sum()),
        "decision_coverage": decided / len(y),
        "uncertain_rate": 1 - decided / len(y),
        "decisive_accuracy": correct / decided if decided else None,
        "overall_correct_rate": correct / len(y),
        "false_safe_rate": fs / n1 if n1 else None,
        "false_danger_rate": fd / n0 if n0 else None,
        "direct_phishing_recall": int((high & (y == 1)).sum()) / n1 if n1 else None,
        "matrix": [
            [int((low & (y == 0)).sum()), n0 - int((low & (y == 0)).sum()) - fd, fd],
            [fs, n1 - fs - int((high & (y == 1)).sum()), int((high & (y == 1)).sum())]
        ]
    }


def threshold_grid(scores, old_safe, old_danger):
    # Khoảng 1001 ứng viên. Đặt ngưỡng giữa hai điểm liền kề để tránh
    # sai khác số thực khi predict_proba chạy song song.
    unique = np.unique(scores)
    grid = np.r_[np.linspace(0, 1, 1001), old_safe, old_danger, 1.000001]
    cuts = np.unique(np.searchsorted(unique, grid, side="left"))
    values = []
    for cut in cuts:
        if cut == 0:
            values.append(0.0)
        elif cut == len(unique):
            values.append(min(1.000001, max(1.0, float(unique[-1]) + 1e-7)))
        else:
            a, b = unique[cut-1], unique[cut]
            if b-a > 1e-10:
                values.append(float(a + (b-a)/2))
    return np.unique(np.r_[0.0, values, 1.000001])


def optimize(scores, y, schemes, old_safe, old_danger,
             max_false_safe=0.03, max_false_danger=0.05,
             max_scheme_error=0.05, min_accuracy=0.95):
    """Chọn cặp ngưỡng có coverage lớn nhất trong lưới hợp lệ.
    Không dùng tập Test hoặc dữ liệu uncertain_urls.csv.
    """
    thresholds = threshold_grid(scores, old_safe, old_danger)
    neg = np.sort(scores[y == 0])
    pos = np.sort(scores[y == 1])
    if not len(neg) or not len(pos):
        raise ValueError("Cần đủ hai lớp trong Validation.")

    safe_neg = np.searchsorted(neg, thresholds, side="left")
    safe_pos = np.searchsorted(pos, thresholds, side="left")
    danger_neg = len(neg) - safe_neg
    danger_pos = len(pos) - safe_pos
    safe_ok = safe_pos / len(pos) <= max_false_safe + 1e-12
    danger_ok = danger_neg / len(neg) <= max_false_danger + 1e-12
    # Ràng buộc lỗi riêng theo HTTP/HTTPS (nếu đủ mẫu của nhãn tương ứng).
    # Mục tiêu 3% toàn cục, tối đa 5% riêng từng giao thức.
    for name in ("HTTP", "HTTPS", "NO_SCHEME"):
        group_pos = np.sort(scores[(schemes == name) & (y == 1)])
        group_neg = np.sort(scores[(schemes == name) & (y == 0)])
        if len(group_pos) >= 100:
            count = np.searchsorted(group_pos, thresholds, side="left")
            safe_ok &= count / len(group_pos) <= max_scheme_error + 1e-12
        if len(group_neg) >= 100:
            count = len(group_neg) - np.searchsorted(group_neg, thresholds, side="left")
            danger_ok &= count / len(group_neg) <= max_scheme_error + 1e-12

    best = None
    danger_idx = np.flatnonzero(danger_ok)
    for i in np.flatnonzero(safe_ok):
        js = danger_idx[danger_idx > i]  # safe < danger: giữ vùng chưa đủ an toàn
        if not len(js):
            continue
        decided = safe_neg[i] + safe_pos[i] + danger_neg[js] + danger_pos[js]
        correct = safe_neg[i] + danger_pos[js]
        allowed = (decided > 0) & (correct >= min_accuracy * decided - 1e-10)
        for j, n, c in zip(js[allowed], decided[allowed], correct[allowed]):
            # Ưu tiên coverage, rồi số đúng, rồi ít phishing bị xếp an toàn.
            key = (int(n), int(c), -int(safe_pos[i]))
            if best is None or key > best[0]:
                best = (key, float(thresholds[i]), float(thresholds[j]))
    if best is None:
        return None
    return best[1], best[2]


def by_scheme(scores, y, schemes, safe, danger):
    result = {}
    for name in sorted(set(schemes)):
        mask = schemes == name
        result[name] = metrics(scores[mask], y[mask], safe, danger)
    return result


def print_summary(title, m):
    def fmt(x):
        return "N/A" if x is None else f"{x:.2%}"
    print(f"\n--- {title} ---")
    for key, label in [
        ("safe_threshold", "Ngưỡng an toàn"),
        ("danger_threshold", "Ngưỡng nguy hiểm"),
        ("decision_coverage", "Tỷ lệ kết luận"),
        ("uncertain_rate", "Chưa đủ an toàn"),
        ("decisive_accuracy", "Chính xác khi đã kết luận"),
        ("overall_correct_rate", "Kết luận đúng trên toàn bộ URL"),
        ("false_safe_rate", "Phishing bị xếp an toàn"),
        ("false_danger_rate", "Hợp pháp bị xếp nguy hiểm"),
        ("direct_phishing_recall", "Phishing xếp nguy hiểm trực tiếp")
    ]:
        print(f"{label}: {fmt(m[key])}")
    print("Ma trận 2 x 3:", m["matrix"])


def main():
    import cloudpickle

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=HERE / "model.pkl")
    parser.add_argument("--features", type=Path, default=HERE / "features.csv")
    parser.add_argument("--risk-metrics", type=Path, default=HERE / "risk_metrics.json")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ tính ngưỡng, không thay model.pkl")
    args = parser.parse_args()

    # Đọc file của chính dự án, không tải model hay URL qua mạng.
    model_path = args.model.resolve()
    backup = model_path.with_name("model_v7_backup.pkl")
    report_path = model_path.with_name("threshold_optimization.json")
    for file in (model_path, args.features, args.risk_metrics):
        if not file.is_file():
            raise FileNotFoundError(f"Thiếu file {file}")

    with model_path.open("rb") as f:
        model = cloudpickle.load(f)

    if not callable(getattr(model, "predict_risk", None)):
        raise ValueError("Cần model V7 hỗ trợ predict_risk().")
    old_safe = float(model.safe_threshold)
    old_danger = float(model.danger_threshold)
    binary_threshold = float(model.decision_threshold)
    if not (0 <= old_safe <= old_danger <= 1.000001):
        raise ValueError("Ngưỡng của model không hợp lệ.")

    # Đối chiếu báo cáo V7 để tránh dùng nhầm model hoặc features.csv.
    original = json.loads(args.risk_metrics.read_text(encoding="utf-8-sig"))
    previous_val = original.get("validation", {})
    if (
        original.get("selected_model") not in ("full_protocol", "without_http_https")
        or not np.isclose(old_safe, previous_val.get("safe_threshold", -1), atol=1e-12, rtol=0)
        or not np.isclose(old_danger, previous_val.get("danger_threshold", -1), atol=1e-12, rtol=0)
    ):
        raise ValueError("model.pkl không khớp risk_metrics.json V7. Nếu đã tối ưu, hãy dùng bản dự phòng.")

    forest = model.named_steps["model"]
    cols = list(forest.feature_names_in_)
    needed = list(dict.fromkeys(["url", "label", "group", "scheme"] + cols))
    data = pd.read_csv(args.features, usecols=needed, dtype={"url": str, "group": str})
    if data[["url", "label", "group", "scheme"]].isna().any().any():
        raise ValueError("Dữ liệu features.csv thiếu metadata.")
    if not data["label"].isin([0, 1]).all():
        raise ValueError("Nhãn không hợp lệ.")

    val = get_validation(data)
    del data
    y = val["label"].to_numpy(dtype=int)
    schemes = val["scheme"].astype(str).str.upper().to_numpy()
    if len(val) != previous_val.get("total"):
        raise ValueError("Số URL Validation khác báo cáo V7. Không được dùng dữ liệu đã thay đổi.")

    # Chấm điểm bằng chính Random Forest đã train, dùng cột đặc trưng đã lưu.
    # Kiểm tra sample qua pipeline URL để xác nhận hai đường xử lý tương thích.
    positive_index = list(forest.classes_).index(1)
    print(f"Validation: {len(val):,} URL. Đang tính điểm...", flush=True)
    scores = forest.predict_proba(val[cols])[:, positive_index]
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Điểm model không hợp lệ.")

    sample = val.sample(min(128, len(val)), random_state=42)
    urls = sample["url"].tolist()
    cached = forest.predict_proba(sample[cols])[:, positive_index]
    live = model.predict_proba(urls)[:, list(model.classes_).index(1)]
    if not np.allclose(cached, live, atol=1e-8, rtol=0):
        raise ValueError("Đặc trưng lưu và pipeline URL không khớp. Dừng để tránh tối ưu nhầm.")

    old = metrics(scores, y, old_safe, old_danger)
    old_matrix = np.asarray(previous_val.get("matrix_actual_0_1_risk_safe_uncertain_danger", []))
    # Cho phép sai khác ít do điểm đúng biên hoặc tính song song.
    if old_matrix.shape != (2, 3) or np.abs(old_matrix - np.asarray(old["matrix"])).sum() > max(10, len(val)*0.0002):
        raise ValueError("Kết quả Validation không khớp báo cáo lúc train V7. Không đổi model.")

    print_summary("V7 - Validation", old)

    pair = optimize(scores, y, schemes, old_safe, old_danger)
    report = {
        "validation_only": True,
        "grid_step_approx": 0.001,
        "targets": {
            "false_safe_rate_max": 0.03,
            "false_danger_rate_max": 0.05,
            "http_https_no_scheme_error_max_if_at_least_100": 0.05,
            "decisive_accuracy_min": 0.95,
            "decision_coverage_goal": 0.80
        },
        "before": old,
        "before_by_scheme": by_scheme(scores, y, schemes, old_safe, old_danger),
        "model_saved": False
    }
    if pair is None:
        print("Không tìm được cặp ngưỡng đạt ràng buộc trong lưới thử. Giữ nguyên model.")
        report["status"] = "no_feasible_pair"
    else:
        safe, danger = pair
        new = metrics(scores, y, safe, danger)
        report["after"] = new
        report["after_by_scheme"] = by_scheme(scores, y, schemes, safe, danger)
        print_summary("Ngưỡng tối ưu - Validation", new)
        for scheme, m in report["after_by_scheme"].items():
            print_summary(f"Ngưỡng tối ưu - {scheme}", m)

        print(f"Chênh lệch coverage: {(new['decision_coverage'] - old['decision_coverage'])*100:+.2f} điểm %")
        if new["decision_coverage"] < 0.80:
            print("Chưa đạt mục tiêu coverage 80%; không nới thêm ràng buộc lỗi.")
        if new["decision_coverage"] <= old["decision_coverage"] + 1e-12:
            print("Không tăng coverage trên Validation. Giữ nguyên model V7.")
            report["status"] = "no_coverage_gain"
        elif args.dry_run:
            report["status"] = "dry_run"
            print("Chạy thử: chưa thay model.")
        else:
            if backup.exists():
                raise FileExistsError(f"Đã có {backup.name}. Không ghi đè bản dự phòng; dùng --dry-run hoặc di chuyển bản backup trước.")
            model.safe_threshold = safe
            model.danger_threshold = danger
            tmp = model_path.with_suffix(".pkl.tmp")
            try:
                with tmp.open("wb") as f:
                    cloudpickle.dump(model, f)
                with tmp.open("rb") as f:
                    check = cloudpickle.load(f)
                assert check.decision_threshold == binary_threshold
                assert np.allclose(check.predict_proba(urls), model.predict_proba(urls), atol=1e-8, rtol=0)
                expected = risk_levels(check.predict_proba(urls)[:, list(check.classes_).index(1)], safe, danger)
                if not np.array_equal(check.predict_risk(urls), expected):
                    raise RuntimeError("Model lưu lại trả mức rủi ro không khớp.")
                # Sao lưu nguyên bản, thay thế file chỉ sau khi kiểm tra hoàn tất.
                shutil.copy2(model_path, backup)
                os.replace(tmp, model_path)
                report["model_saved"] = True
                report["status"] = "optimized"
                print(f"Đã lưu model mới: {model_path}")
                print(f"Bản dự phòng: {backup}")
            finally:
                if tmp.exists():
                    tmp.unlink()

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Báo cáo: {report_path}")
    print("Không đổi ngưỡng nhị phân và không train lại. Hãy chạy evaluation/evaluate.py để kiểm thử.")


if __name__ == "__main__":
    main()
