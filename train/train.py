"""Bước 3: Train Random Forest, đánh giá và giải thích 4 nhóm bằng SHAP."""
from pathlib import Path
import argparse
import json
from functools import partial
import numpy as np
import pandas as pd
import cloudpickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

import filter_data

HERE = Path(__file__).resolve().parent
FEATURE_FILE = HERE / "features.csv"
MODEL_FILE = HERE / "model.pkl"
META = ["url", "label", "source", "group", "rank_found", "subdomain_present", "scheme"]
GROUP_NAMES = ["Protocol", "Subdomain", "Domain", "Path & Query"]
RISK_NAMES = ["AN TOÀN", "CHƯA ĐỦ AN TOÀN", "NGUY HIỂM - PHISHING"]


def split_data(data):
    """70% train, 15% validation, 15% test (xấp xỉ theo nhóm tên miền)."""
    groups = data["group"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    a, b = next(splitter.split(data, groups=groups))
    train, remain = data.iloc[a], data.iloc[b]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    a, b = next(splitter.split(remain, groups=remain["group"]))
    val, test = remain.iloc[a], remain.iloc[b]
    sets = [set(df["group"]) for df in (train, val, test)]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    for name, df in zip(("Train", "Validation", "Test"), (train, val, test)):
        if df["label"].nunique() != 2:
            raise ValueError(f"{name} thiếu một lớp. Hãy dùng nhiều dữ liệu hơn.")
        print(f"{name}: {len(df):,} URL | {df.group.nunique():,} nhóm tên miền")
    return train, val, test



def url_structure(data):
    """Mỗi URL có kiểu cấu trúc khác nhau; domain luôn là thành phần bắt buộc."""
    # Scheme metadata dùng để cân bằng và báo cáo riêng, không đưa trực tiếp vào model.
    scheme = data["scheme"]
    return pd.DataFrame({
        "scheme": scheme,
        "subdomain": data["subdomain_present"].astype(int),
        "path": data["path_length"].gt(0).astype(int),
        "query": data["query_length"].gt(0).astype(int),
    }, index=data.index)


def structure_weights(data):
    """Cân bằng theo kiểu URL và độ phổ biến, giảm ảnh hưởng domain nhiều URL."""
    shape = url_structure(data)
    shape["path_bucket"] = pd.cut(data["path_length"], [-1, 0, 25, 60, np.inf],
                                  labels=["root", "short", "medium", "long"])
    shape["rank_found"] = data["rank_found"].astype(int)
    shape["label"] = data["label"].astype(int)
    # Mỗi domain có nhiều URL không được áp đảo bởi hàng nghìn đường dẫn tương tự.
    domain_count = data.groupby(["group", "label"])["label"].transform("size")
    base = (1 / np.sqrt(domain_count)).clip(0.03, 1.0)
    base = base / base.mean()
    # Bước 1: cân bằng mềm hai nhãn trong từng nhóm giao thức.
    # Không tạo ra mẫu giả và không thay giao thức của URL gốc.
    shape["base"] = base
    scheme_total = shape.groupby("scheme")["base"].transform("sum")
    scheme_class_total = shape.groupby(["scheme", "label"])["base"].transform("sum")
    scheme_classes = shape.groupby("scheme")["label"].transform("nunique")
    scheme_factor = np.sqrt(scheme_total / (2 * scheme_class_total)).clip(0.5, 3.0)
    scheme_factor = scheme_factor.where(scheme_classes.eq(2), 1.0)
    base = base * scheme_factor
    shape["base"] = base
    # Bước 2: cân bằng cấu trúc trên mọi giao thức để tránh chia nhóm quá nhỏ.
    keys = ["subdomain", "path_bucket", "query", "rank_found"]
    total = shape.groupby(keys, observed=True)["base"].transform("sum")
    class_total = shape.groupby(keys + ["label"], observed=True)["base"].transform("sum")
    classes = shape.groupby(keys, observed=True)["label"].transform("nunique")
    # Cân bằng mềm để tránh khuếch đại quá mức nhóm rất hiếm.
    factor = np.sqrt(total / (2 * class_total)).clip(0.35, 5.0)
    factor = factor.where(classes.eq(2), 1.0)
    weights = base * factor
    # Cân bằng bổ sung theo giao thức x cấu trúc nếu đủ mẫu mỗi lớp.
    shape["weighted"] = weights
    joint = ["scheme", "subdomain", "path_bucket", "query"]
    grouped = shape.groupby(joint, observed=True)
    joint_total = grouped["weighted"].transform("sum")
    per_class = shape.groupby(joint + ["label"], observed=True)
    joint_class = per_class["weighted"].transform("sum")
    smallest = grouped["weighted"].transform("size") - per_class["weighted"].transform("size")
    enough = (per_class["weighted"].transform("size") >= 30) & (smallest >= 30)
    joint_factor = np.sqrt(joint_total / (2 * joint_class)).clip(0.5, 2.5)
    weights = weights * joint_factor.where(enough, 1.0)
    # Cân bằng tổng trọng số 2 lớp sau khi điều chỉnh cấu trúc.
    weights = weights / weights.groupby(shape["label"]).transform("sum")
    weights = weights / weights.mean()
    print("\nPhân bố cấu trúc trong tập Train:")
    print(shape.groupby(["rank_found", "subdomain", "path_bucket", "label"], observed=True)
          .size().unstack(fill_value=0).to_string())
    print("\nPhân bố theo giao thức (số lượng thực tế):")
    print(shape.groupby(["scheme", "label"]).size().unstack(fill_value=0).to_string())
    print("Trọng số mẫu train:", round(weights.min(), 3), "đến", round(weights.max(), 3))
    return weights.to_numpy(dtype=float)


def regularize_protocol(data, features, swap_rate):
    """Gây nhiễu có kiểm soát hai cột HTTP/HTTPS trong bản sao X của Train.
    Không đổi URL, nhãn, giao thức thật hoặc Validation/Test.
    """
    X = data[features].copy()
    if not {"protocol_http", "protocol_https"}.issubset(features):
        return X
    rng = np.random.default_rng(42)
    explicit = data["scheme"].isin(["HTTP", "HTTPS"]).to_numpy()
    mask = explicit & (rng.random(len(data)) < swap_rate)
    cols = ["protocol_http", "protocol_https"]
    X.loc[mask, cols] = X.loc[mask, cols[::-1]].to_numpy()
    print(f"Gây nhiễu đặc trưng HTTP/HTTPS (chỉ Train): {mask.sum():,}/{len(data):,}")
    return X


def choose_threshold(model, val, features, min_recall=0.95):
    """Chọn ngưỡng cao nhất đạt recall mục tiêu trên Validation, không dùng test."""
    scores = model.predict_proba(val[features])[:, list(model.classes_).index(1)]
    y = val["label"].to_numpy()
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    valid = (tpr >= min_recall - 1e-12) & np.isfinite(thresholds)
    candidates = np.flatnonzero(valid)
    idx = candidates[np.argmax(thresholds[candidates])]
    threshold = float(thresholds[idx])
    print(f"Ngưỡng từ Validation: {threshold:.6f} | Recall: {tpr[idx]:.2%} | FPR: {fpr[idx]:.2%}")
    return threshold


def risk_from_scores(scores, safe_threshold, danger_threshold):
    """Phân loại 3 mức, không tạo lớp thứ ba giả trong dữ liệu train."""
    scores = np.asarray(scores, dtype=float)
    return np.select(
        [scores < safe_threshold, scores >= danger_threshold],
        [RISK_NAMES[0], RISK_NAMES[2]],
        default=RISK_NAMES[1]
    )


def risk_thresholds_from_validation(scores, y, schemes, risk_recall=0.97, max_fpr=0.05):
    """Cố định ngưỡng trên Validation, thêm ràng buộc riêng HTTP/HTTPS.
    Dùng sắp xếp và ngưỡng strict < / >= để xử lý đúng điểm bằng nhau.
    Nhóm nhỏ (<100 mẫu của mỗi nhãn) chỉ dùng ràng buộc toàn cục.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    schemes = np.asarray(schemes)
    safe_limits, danger_limits = [], []
    groups = [("ALL", np.ones(len(y), dtype=bool))]
    groups += [(name, schemes == name) for name in ("HTTP", "HTTPS")]
    for name, mask in groups:
        positive = np.sort(scores[mask & (y == 1)])
        negative = np.sort(scores[mask & (y == 0)])[::-1]
        if name != "ALL" and (len(positive) < 100 or len(negative) < 100):
            continue
        if not len(positive) or not len(negative):
            continue
        # Điểm < ngưỡng safe được kết luận an toàn.
        k_safe = min(len(positive)-1, int(np.floor((1-risk_recall)*len(positive)+1e-10)))
        safe_limits.append(float(positive[k_safe]))
        # Điểm >= ngưỡng danger được kết luận nguy hiểm.
        k_danger = int(np.floor(max_fpr*len(negative)+1e-10))
        danger_limits.append(
            float(np.nextafter(negative[k_danger], np.inf))
            if k_danger < len(negative) else 0.0
        )
    if not safe_limits or not danger_limits:
        raise ValueError("Validation thiếu nhãn để chọn ngưỡng.")
    safe, danger = min(safe_limits), max(danger_limits)
    # Không để các mức giao nhau. Chỉ thắt ngưỡng an toàn nếu cần.
    safe = min(safe, danger)
    return safe, danger


def candidate_metrics(scores, y, safe, danger):
    y = np.asarray(y)
    risk = risk_from_scores(scores, safe, danger)
    safe_mask, danger_mask = risk == RISK_NAMES[0], risk == RISK_NAMES[2]
    decisive = safe_mask | danger_mask
    correct = (safe_mask & (y == 0)) | (danger_mask & (y == 1))
    return {
        "decision_coverage": float(decisive.mean()),
        "decisive_accuracy": float(correct.sum() / decisive.sum()) if decisive.any() else 0.0,
        "overall_correct_rate": float(correct.mean()),
        "false_safe_rate": float(safe_mask[y == 1].mean()),
        "false_danger_rate": float(danger_mask[y == 0].mean()),
    }


def candidate_key(metrics):
    # Ưu tiên ứng viên đạt mục tiêu độ chính xác và coverage.
    # Nếu không ứng viên nào đạt, giảm mức thiếu hụt, rồi tối đa kết luận đúng.
    acc = metrics["decisive_accuracy"]
    cov = metrics["decision_coverage"]
    penalty = max(0, 0.95-acc) + max(0, 0.80-cov)
    return (-penalty, metrics["overall_correct_rate"], acc)


def selected_features(urls, features):
    """Dùng đúng thứ tự cột đã huấn luyện, kể cả khi bỏ HTTP/HTTPS."""
    return filter_data.transform_urls(urls).loc[:, features]


def report_risk(model, data, features, name, safe_threshold, danger_threshold):
    """Ma trận 2 nhãn thật x 3 mức dự đoán; uncertainty không được tính là đúng."""
    y = data["label"].to_numpy()
    score = model.predict_proba(data[features])[:, list(model.classes_).index(1)]
    risk = risk_from_scores(score, safe_threshold, danger_threshold)
    matrix = pd.crosstab(
        pd.Series(y, name="Nhãn thật"),
        pd.Series(risk, name="Mức rủi ro")
    ).reindex(index=[0, 1], columns=RISK_NAMES, fill_value=0)
    matrix.index = ["Legitimate", "Phishing"]
    a, b = matrix.to_numpy()
    n = len(data)
    decisive = int(a[0]+a[2]+b[0]+b[2])
    n0, n1 = int(a.sum()), int(b.sum())
    result = {
        "total": n,
        "safe_threshold": safe_threshold,
        "danger_threshold": danger_threshold,
        "safe_count": int(a[0] + b[0]),
        "uncertain_count": int(a[1] + b[1]),
        "danger_count": int(a[2] + b[2]),
        "decision_coverage": decisive/n,
        "uncertain_rate": int(a[1]+b[1])/n,
        "decisive_accuracy": float((a[0]+b[2])/decisive) if decisive else None,
        "phishing_as_safe_rate": float(b[0]/n1) if n1 else None,
        "legitimate_as_danger_rate": float(a[2]/n0) if n0 else None,
        "phishing_danger_recall": float(b[2]/n1) if n1 else None,
        "matrix_actual_0_1_risk_safe_uncertain_danger": matrix.to_numpy().tolist(),
    }
    print(f"\n--- {name}: 3 MỨC RỦI RO ---")
    print(matrix.to_string())
    print("Ba mức rủi ro theo giao thức:")
    for scheme in ("HTTP", "HTTPS", "NO_SCHEME"):
        mask = data["scheme"].eq(scheme).to_numpy()
        neg, pos = mask & (y == 0), mask & (y == 1)
        fs = f"{(risk[pos] == RISK_NAMES[0]).mean():.2%}" if pos.any() else "N/A"
        fd = f"{(risk[neg] == RISK_NAMES[2]).mean():.2%}" if neg.any() else "N/A"
        if mask.any():
            print(f"  {scheme}: phishing xếp an toàn={fs} | hợp pháp xếp nguy hiểm={fd}")
    for label, value in [
        ("Tỷ lệ có kết luận (không gồm chưa đủ an toàn)", result["decision_coverage"]),
        ("Tỷ lệ chưa đủ an toàn", result["uncertain_rate"]),
        ("Độ chính xác trên các URL đã kết luận", result["decisive_accuracy"]),
        ("Phishing bị xếp an toàn", result["phishing_as_safe_rate"]),
        ("URL hợp pháp bị xếp nguy hiểm", result["legitimate_as_danger_rate"]),
        ("Phishing được xếp nguy hiểm trực tiếp", result["phishing_danger_recall"]),
    ]:
        print(f"{label}: {value:.2%}" if value is not None else f"{label}: N/A")
    return result


class URLPipeline(Pipeline):
    """API nhị phân cũ + predict_risk() phân loại 3 mức."""
    def __init__(self, steps, decision_threshold=0.5,
                 safe_threshold=0.5, danger_threshold=0.5):
        super().__init__(steps)
        self.decision_threshold = decision_threshold
        self.safe_threshold = safe_threshold
        self.danger_threshold = danger_threshold

    def predict(self, X, **params):
        scores = self.predict_proba(X, **params)[:, list(self.classes_).index(1)]
        return (scores >= self.decision_threshold).astype(int)

    def predict_risk(self, X, at=None, ps=None):
        """Return 3 risk levels.

        With no overrides, use thresholds saved on the model by training or
        optimize_threshold.py. Optional at/ps are percentages (0..100) and
        apply only to this call, without changing the saved model thresholds.
        """
        if (at is None) != (ps is None):
            raise ValueError("Phải truyền cả at và ps, hoặc để cả hai là None.")

        scores = self.predict_proba(X)[:, list(self.classes_).index(1)]
        if at is None:
            return risk_from_scores(scores, self.safe_threshold, self.danger_threshold)

        at = float(at)
        ps = float(ps)
        if not (0 <= at < ps <= 100):
            raise ValueError("Ngưỡng phải thỏa 0 <= at < ps <= 100.")

        return np.select(
            [scores <= at / 100.0, scores >= ps / 100.0],
            [RISK_NAMES[0], RISK_NAMES[2]],
            default=RISK_NAMES[1],
        )


def report_by_structure(data, pred):
    shape = url_structure(data)
    root = shape["path"].eq(0) & shape["query"].eq(0)
    no_sub = shape["subdomain"].eq(0)
    y = data["label"].to_numpy()
    print("Báo nhầm theo cấu trúc (chỉ tính URL legitimate):")
    for name, mask in [
        ("Không subdomain, không path/query", no_sub & root),
        ("Có subdomain, không path/query", ~no_sub & root),
        ("Không subdomain, có path/query", no_sub & ~root),
        ("Có subdomain, có path/query", ~no_sub & ~root),
    ]:
        mask = mask.to_numpy() & (y == 0)
        n = int(mask.sum())
        if n:
            print(f"  {name}: {(pred[mask] == 1).mean():.2%} ({n:,} mẫu)")


def report(model, data, features, name, threshold):
    y = data["label"].astype(int)
    pred = (model.predict_proba(data[features])[:, list(model.classes_).index(1)] >= threshold).astype(int)
    print(f"\n--- {name} ---")
    print(classification_report(y, pred, labels=[0, 1],
                                target_names=["Legitimate", "Phishing"], zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    print(f"TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"Tỷ lệ báo nhầm: {fp / (fp + tn):.2%}")
    report_by_structure(data, pred)
    print("Kết quả theo giao thức:")
    for scheme in ("HTTP", "HTTPS", "NO_SCHEME"):
        mask = data["scheme"].eq(scheme).to_numpy()
        neg, pos = mask & y.eq(0).to_numpy(), mask & y.eq(1).to_numpy()
        fpr_text = f"{(pred[neg] == 1).mean():.2%}" if neg.any() else "N/A"
        recall_text = f"{(pred[pos] == 1).mean():.2%}" if pos.any() else "N/A"
        if mask.any():
            print(f"  {scheme}: FPR={fpr_text} ({neg.sum():,} an toàn) | Recall={recall_text} ({pos.sum():,} phishing)")
    ranked = data["rank_found"].eq(1).to_numpy()
    for label, rank_mask in [("Có rank", ranked), ("Không rank", ~ranked)]:
        mask = rank_mask & (y.to_numpy() == 0)
        if mask.any():
            print(f"Báo nhầm legitimate {label}: {(pred[mask] == 1).mean():.2%} ({mask.sum():,} mẫu)")
    phishing = y.to_numpy() == 1
    mask = ranked & phishing
    if mask.any():
        print(f"Recall phishing trên domain có rank: {(pred[mask] == 1).mean():.2%} ({mask.sum():,} mẫu)")


def shap_report(model, data, features, threshold, safe_threshold, danger_threshold):
    """SHAP: đóng góp vào điểm phishing, không phải xác suất độc lập mỗi nhóm."""
    import shap
    # Chỉ giải thích một mẫu nhỏ để không tốn quá nhiều thời gian.
    # Lấy cả dự đoán đúng và sai để xem SHAP ở nhóm báo nhầm/bỏ sót.
    all_scores = model.predict_proba(data[features])[:, list(model.classes_).index(1)]
    predicted = (all_scores >= threshold).astype(int)
    cases = data.assign(prediction=predicted)
    sampled = pd.concat([g.sample(min(10, len(g)), random_state=42)
                         for _, g in cases.groupby(["label", "prediction"])])
    X = sampled[features]
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    values = explainer.shap_values(X)
    phishing_index = list(model.classes_).index(1)
    if isinstance(values, list):  # SHAP cũ: một mảng cho mỗi class.
        values = np.asarray(values[phishing_index])
    else:  # SHAP mới: (số mẫu, số đặc trưng, số lớp).
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, phishing_index]
    masks = [
        [i for i, f in enumerate(features) if f.startswith("protocol_")],
        [i for i, f in enumerate(features) if f.startswith("subdomain_")],
        [i for i, f in enumerate(features) if f.startswith("domain_")],
        [i for i, f in enumerate(features) if f.startswith(("path_", "query_"))],
    ]
    base = float(np.asarray(explainer.expected_value).reshape(-1)[phishing_index])
    contributions = np.stack([values[:, m].sum(axis=1) for m in masks], axis=1)
    probs = model.predict_proba(X)[:, phishing_index]
    if not np.allclose(base + contributions.sum(axis=1), probs, atol=1e-5):
        raise RuntimeError("SHAP không khớp điểm Random Forest")
    print("\n--- SHAP: ảnh hưởng 4 nhóm đặc trưng ---")
    result = pd.DataFrame(contributions * 100, columns=GROUP_NAMES)
    result.insert(0, "base_phishing_percent", base * 100)
    result["phishing_percent"] = probs * 100
    # Không hiểu SHAP của một nhóm trống là điểm an toàn riêng.
    # Có thể vẫn có đóng góp từ sự vắng mặt của nhóm; ghi trạng thái bên cạnh.
    shape = url_structure(sampled)
    result["actual_label"] = sampled["label"].to_numpy()
    result["prediction"] = sampled["prediction"].to_numpy()
    result["risk_level"] = risk_from_scores(probs, safe_threshold, danger_threshold)
    result["protocol_present"] = shape["scheme"].ne("NO_SCHEME").to_numpy()
    result["scheme"] = shape["scheme"].to_numpy()
    result["subdomain_present"] = shape["subdomain"].eq(1).to_numpy()
    result["domain_present"] = True
    result["path_query_present"] = (shape["path"].eq(1) | shape["query"].eq(1)).to_numpy()
    # Chỉ lưu chỉ số hàng, không tạo các đường link phishing có thể click.
    result.insert(0, "feature_row", X.index.to_numpy())
    result.to_csv(HERE / "shap_groups.csv", index=False)
    for name, mean in zip(GROUP_NAMES, np.abs(contributions).mean(axis=0) * 100):
        print(f"{name}: ảnh hưởng tuyệt đối trung bình {mean:.2f} điểm phần trăm")
    print("Ví dụ mẫu đầu:", result.round(2).iloc[0].to_dict())
    print("File đầu ra:", HERE / "shap_groups.csv")


def main(trees=100, skip_shap=False, min_recall=0.95, protocol_noise=0.20, max_fpr=0.05, risk_recall=0.97):
    data = pd.read_csv(FEATURE_FILE)
    features = [c for c in data.columns if c not in META]
    expected = list(filter_data.transform_urls(["https://example.com/"]).columns)
    if any(c not in data.columns for c in META) or features != expected:
        raise ValueError("features.csv phiên bản cũ. Chạy lại filter_data.py trước khi train.")
    train, val, test = split_data(data)
    weights = structure_weights(train)
    # So sánh hai Random Forest chỉ trên Validation.
    # A: có HTTP/HTTPS (gây nhiễu nhẹ như cũ); B: bỏ hai cột này.
    # Vẫn giữ nhóm Protocol qua thông tin port và giao thức thiếu.
    candidates = [
        ("full_protocol", features),
        ("without_http_https", [f for f in features if f not in ("protocol_http", "protocol_https")]),
    ]
    best = None
    comparison = []
    y_val = val["label"].to_numpy()
    for name, cols in candidates:
        print(f"\nĐang huấn luyện Random Forest: {name}...", flush=True)
        candidate = RandomForestClassifier(
            n_estimators=trees, max_depth=20,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        X_train = regularize_protocol(train, cols, protocol_noise)
        candidate.fit(X_train, train["label"].astype(int), sample_weight=weights)
        del X_train
        scores = candidate.predict_proba(val[cols])[:, list(candidate.classes_).index(1)]
        safe, danger = risk_thresholds_from_validation(
            scores, y_val, val["scheme"], risk_recall, max_fpr
        )
        metrics = candidate_metrics(scores, y_val, safe, danger)
        metrics.update({"candidate": name, "safe_threshold": safe, "danger_threshold": danger})
        comparison.append(metrics)
        print("Validation:", json.dumps(metrics, ensure_ascii=False))
        key = candidate_key(metrics)
        if best is None or key > best[0]:
            best = (key, candidate, cols, name, safe, danger)
        del candidate
    _, model, features, selected, safe_threshold, danger_threshold = best
    print("\nMô hình được chọn từ Validation:", selected)
    print(f"Ngưỡng an toàn: {safe_threshold:.6f} | Ngưỡng nguy hiểm: {danger_threshold:.6f}")
    threshold = choose_threshold(model, val, features, min_recall)
    report(model, val, features, "Validation", threshold)
    # Test chỉ dùng sau khi đã chốt mô hình và ngưỡng.
    report(model, test, features, "Test", threshold)
    risk_metrics = {
        "validation": report_risk(model, val, features, "Validation", safe_threshold, danger_threshold),
        "test": report_risk(model, test, features, "Test", safe_threshold, danger_threshold),
        "selected_model": selected,
        "candidate_comparison": comparison,
        "validation_targets": {"max_phishing_as_safe_rate": 1 - risk_recall, "max_legitimate_as_danger_rate": max_fpr}
    }
    (HERE / "risk_metrics.json").write_text(
        json.dumps(risk_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Đóng gói bộ chuyển URL và model để gọi predict trực tiếp từ chuỗi URL.
    # Cloudpickle lưu hàm xử lý trong file, không cần import filter_data khi dùng model.
    cloudpickle.register_pickle_by_value(filter_data)
    pipeline = URLPipeline([
        # Model không đọc hoặc nhúng bảng Tranco khi dự đoán.
        ("features", FunctionTransformer(partial(selected_features, features=features), validate=False)),
        ("model", model),
    ], decision_threshold=threshold, safe_threshold=safe_threshold, danger_threshold=danger_threshold)
    with open(MODEL_FILE, "wb") as f:
        cloudpickle.dump(pipeline, f)
    print("Model đã lưu:", MODEL_FILE)
    # Kiểm tra minh họa, không dùng các kết quả này để chọn ngưỡng.
    for url in ("https://chatgpt.com/", "https://chatgpt.com/c/123",
                "https://www.google.com/", "https://github.com/"):
        score = pipeline.predict_proba([url])[0, 1]
        print(f"Ví dụ {url}: điểm phishing {score:.2%} | {pipeline.predict_risk([url])[0]}")
    if not skip_shap:
        shap_report(model, test, features, threshold, safe_threshold, danger_threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--skip-shap", action="store_true", help="Bỏ SHAP khi chỉ muốn test train nhanh")
    parser.add_argument("--min-recall", type=float, default=0.95,
                        help="Recall phishing tối thiểu mục tiêu trên Validation (mặc định 0.95)")
    parser.add_argument("--protocol-noise", type=float, default=0.20,
                        help="Tỷ lệ gây nhiễu đặc trưng HTTP/HTTPS trong Train (mặc định 0.20)")
    parser.add_argument("--max-fpr", type=float, default=0.05,
                        help="FPR tối đa mục tiêu của mức nguy hiểm trên Validation (mặc định 0.05)")
    parser.add_argument("--risk-recall", type=float, default=0.97,
                        help="Tỷ lệ phishing tránh bị xếp an toàn trên Validation (mặc định 0.97)")
    args = parser.parse_args()
    if not 0 < args.risk_recall <= 1:
        parser.error("--risk-recall phải thuộc (0, 1]")
    if args.trees <= 0:
        parser.error("--trees phải lớn hơn 0")
    if not 0 < args.min_recall <= 1:
        parser.error("--min-recall phải thuộc (0, 1]")
    if not 0 <= args.protocol_noise <= 0.5:
        parser.error("--protocol-noise phải thuộc [0, 0.5]")
    if not 0 <= args.max_fpr <= 1:
        parser.error("--max-fpr phải thuộc [0, 1]")
    main(args.trees, args.skip_shap, args.min_recall, args.protocol_noise, args.max_fpr, args.risk_recall)
