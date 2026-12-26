"""Bước 1: Đọc URL và chuẩn hóa nhãn từ các bộ dữ liệu."""

from pathlib import Path
from zipfile import ZipFile
import argparse
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RAW_FILE = HERE / "raw_urls.csv"


def read_csv(file, url_col, label_col, mapping, source):
    data = pd.read_csv(
        file,
        usecols=[url_col, label_col],
        dtype=str,
        encoding="utf-8-sig",
        encoding_errors="replace"
    )

    data = data.rename(columns={
        url_col: "url",
        label_col: "label"
    })

    data["label"] = (
        data["label"].str.strip().str.lower().map(mapping)
    )

    data["source"] = source

    print(f"{source}: {len(data):,} URL")

    return data[["url", "label", "source"]]


# Đọc dữ liệu PhishVN
def read_phishvn(data_dir):
    mapping = {
        "phishing": 1,
        "benign": 0
    }

    archive = data_dir / "phishvn.zip"

    if archive.exists():

        with ZipFile(archive) as z:

            names = [
                n for n in z.namelist()
                if Path(n).name == "dataset_url.csv"
            ]

            if len(names) != 1:
                raise ValueError(
                    "Không tìm thấy đúng một dataset_url.csv"
                )

            with z.open(names[0]) as file:
                return read_csv(
                    file,
                    "url",
                    "label",
                    mapping,
                    "PhishVN"
                )

    files = list(data_dir.rglob("dataset_url.csv"))

    if len(files) == 1:
        return read_csv(
            files[0],
            "url",
            "label",
            mapping,
            "PhishVN"
        )

    raise FileNotFoundError("Không tìm thấy dữ liệu PhishVN")


# Đọc dữ liệu website an toàn đã thu thập trước đó
def read_benign(project, data_dir, provided=None):

    if provided:
        candidates = [Path(provided)]

    else:
        candidates = [
            project
            / "Phishing_Benign_URLs_Collected"
            / "benign_urls.csv",

            data_dir / "benign_urls.csv",

            project / "benign_urls.csv",

            project / "Phishing_Benign_URLs_Collected.zip",

            data_dir / "Phishing_Benign_URLs_Collected.zip"
        ]

    for path in candidates:

        if not path.is_file():
            continue

        mapping = {"0": 0, "1": 1}

        if path.suffix.lower() == ".zip":

            with ZipFile(path) as z:

                names = [
                    n for n in z.namelist()
                    if Path(n).name == "benign_urls.csv"
                ]

                if len(names) != 1:
                    raise ValueError(
                        "ZIP phải chứa đúng một benign_urls.csv"
                    )

                with z.open(names[0]) as f:
                    return read_csv(
                        f,
                        "url",
                        "label",
                        mapping,
                        "Collected"
                    )

        return read_csv(
            path,
            "url",
            "label",
            mapping,
            "Collected"
        )

    raise FileNotFoundError(
        "Không tìm thấy benign_urls.csv"
    )


# Đọc dữ liệu an toàn bổ sung riêng nếu có
def read_extra_benign(path):

    data = read_csv(
        path,
        "url",
        "label",
        {"0": 0},
        "ExtraBenign"
    )

    if data["label"].isna().any():
        raise ValueError(f"{path}: nhãn phải bằng 0")

    return data


# Đọc bộ dữ liệu mới gồm cả URL an toàn và phishing
def read_extra_data(path):

    data = pd.read_csv(
        path,
        dtype=str,
        encoding="utf-8-sig",
        encoding_errors="replace"
    )

    if not {"url", "label"}.issubset(data.columns):
        raise ValueError(
            f"{path}: thiếu cột url hoặc label"
        )

    data["label"] = (
        data["label"].str.strip().map({
            "0": 0,
            "1": 1
        })
    )

    if data["label"].isna().any():
        raise ValueError("Dữ liệu có nhãn không hợp lệ")

    if data["url"].isna().any():
        raise ValueError("Dữ liệu có URL bị thiếu")

    if "source" not in data.columns:
        data["source"] = "ExtraCollected"

    else:
        data["source"] = (
            "Extra_" + data["source"].fillna("Collected")
        )

    print(f"Extra data: {len(data):,} URL")
    print(f"Đường dẫn: {path}")

    return data[["url", "label", "source"]]


# Tự tìm file extra_urls.csv
def find_extra_data(data_dir):

    candidates = [
        PROJECT
        / "Phishing_Extra_Training_Data"
        / "data"
        / "extra_urls.csv",

        PROJECT
        / "Phishing_Extra_Training_Data"
        / "extra_urls.csv",

        data_dir / "extra_urls.csv"
    ]

    # Tìm thêm trong thư mục con nếu cần
    extra_folder = PROJECT / "Phishing_Extra_Training_Data"

    if extra_folder.exists():
        candidates += sorted(
            extra_folder.rglob("extra_urls.csv")
        )

    for path in candidates:
        if path.is_file():
            return path

    return None


def main(
    data_dir,
    benign=None,
    extra_benign=None,
    extra_data=None,
    allow_no_extra=False
):

    # Nhãn của LegitPhish và PhiUSIIL phải đảo lại
    numeric = {
        "0": 1,
        "1": 0
    }

    # Đọc dữ liệu gốc
    parts = [
        read_csv(
            data_dir / "edgephish.csv",
            "url",
            "label",
            {"phishing": 1, "legitimate": 0},
            "EdgePhish"
        ),

        read_csv(
            data_dir / "legitphish.csv",
            "URL",
            "ClassLabel",
            numeric,
            "LegitPhish"
        ),

        read_phishvn(data_dir),

        read_csv(
            data_dir / "PhiUSIIL_Phishing_URL_Dataset.csv",
            "URL",
            "label",
            numeric,
            "PhiUSIIL"
        ),

        read_benign(PROJECT, data_dir, benign)
    ]

    # Đọc dữ liệu an toàn bổ sung riêng
    for path in extra_benign or []:
        parts.append(read_extra_benign(path))

    # Tìm dữ liệu mới
    default_extra = find_extra_data(data_dir)

    if extra_data:
        paths = extra_data

    elif default_extra is not None:
        paths = [default_extra]

    else:
        paths = []

    # Không cho phép vô tình train thiếu dữ liệu
    if not paths and not allow_no_extra:

        raise FileNotFoundError(
            "Không tìm thấy extra_urls.csv trong "
            "Phishing_Extra_Training_Data hoặc data"
        )

    # Đọc dữ liệu mới
    for path in paths:
        parts.append(read_extra_data(path))

    # Gộp toàn bộ dữ liệu
    data = pd.concat(
        parts,
        ignore_index=True
    )

    # Lưu file đầu vào cho filter_data.py
    data.to_csv(
        RAW_FILE,
        index=False
    )

    print("\n" + "=" * 50)
    print("THỐNG KÊ DỮ LIỆU")
    print("=" * 50)

    print(f"Tổng số dòng: {len(data):,}")
    print(f"An toàn: {(data['label'] == 0).sum():,}")
    print(f"Phishing: {(data['label'] == 1).sum():,}")
    print(f"Nhãn thiếu: {data['label'].isna().sum():,}")
    print(f"File đầu ra: {RAW_FILE}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT / "data"
    )

    parser.add_argument(
        "--benign"
    )

    parser.add_argument(
        "--extra-benign",
        type=Path,
        action="append"
    )

    parser.add_argument(
        "--extra-data",
        type=Path,
        action="append"
    )

    parser.add_argument(
        "--allow-no-extra",
        action="store_true"
    )

    args = parser.parse_args()

    main(
        args.data,
        args.benign,
        args.extra_benign,
        args.extra_data,
        args.allow_no_extra
    )