"""Bước 2: Lọc URL, chuẩn hóa cấu trúc và trích xuất đặc trưng."""
from pathlib import Path
from urllib.parse import urlsplit
from collections import Counter
import argparse
import csv
import hashlib
import io
from zipfile import ZipFile
import ipaddress
from urllib.parse import unquote
import math
import re

import pandas as pd
import tldextract

HERE = Path(__file__).resolve().parent
RAW_FILE = HERE / "raw_urls.csv"
FEATURE_FILE = HERE / "features.csv"
RANK_SNAPSHOT = HERE / "rank_snapshot.txt"
PROJECT = HERE.parent
UUID_PATTERN = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
KEYWORDS = ("login", "signin", "verify", "account", "password", "secure", "update", "confirm")

# Tín hiệu uy tín cố định từ các hostname chính thức quen thuộc.
# Tín hiệu tên miền/hostname đã biết, không suy ra từ nhãn Train/Test.
# Không dùng 1 triệu tên miền Tranco làm allowlist, không bỏ qua AI.
KNOWN_OFFICIAL_HOSTS = frozenset("""
chatgpt.com openai.com help.openai.com platform.openai.com
google.com www.google.com support.google.com developers.google.com
youtube.com www.youtube.com
github.com docs.github.com
microsoft.com www.microsoft.com learn.microsoft.com support.microsoft.com
apple.com www.apple.com support.apple.com developer.apple.com
mozilla.org www.mozilla.org developer.mozilla.org support.mozilla.org
python.org www.python.org docs.python.org
cloudflare.com www.cloudflare.com developers.cloudflare.com
adobe.com www.adobe.com helpx.adobe.com
samsung.com www.samsung.com ibm.com www.ibm.com oracle.com www.oracle.com
nvidia.com www.nvidia.com intel.com www.intel.com
ubuntu.com canonical.com kubernetes.io docker.com docs.docker.com
bbc.com www.bbc.com reuters.com www.reuters.com cnn.com www.cnn.com
who.int www.who.int un.org www.un.org unicef.org www.unicef.org
nasa.gov www.nasa.gov gov.uk www.gov.uk
harvard.edu www.harvard.edu mit.edu www.mit.edu stanford.edu www.stanford.edu
paypal.com www.paypal.com visa.com www.visa.com mastercard.com www.mastercard.com
stripe.com docs.stripe.com
netflix.com www.netflix.com spotify.com www.spotify.com
facebook.com www.facebook.com instagram.com www.instagram.com
tiktok.com www.tiktok.com linkedin.com www.linkedin.com amazon.com www.amazon.com
yahoo.com www.yahoo.com dropbox.com www.dropbox.com
whatsapp.com www.whatsapp.com telegram.org signal.org
vnexpress.net tuoitre.vn thanhnien.vn vietnamnet.vn
chinhphu.vn baochinhphu.vn vtv.vn fpt.com
vietcombank.com.vn www.vietcombank.com.vn vietnamairlines.com www.vietnamairlines.com
""".split())



def load_ranks(provided=None):
    """Đọc snapshot Tranco từ bộ dữ liệu bổ sung, tuyệt đối không gán nhãn."""
    filename = "popular_domains_unlabelled.csv"
    if provided:
        candidates = [Path(provided)]
    else:
        candidates = [PROJECT / filename, PROJECT / "data" / filename]
        candidates += sorted(PROJECT.glob("Phishing_Benign*/" + filename))
        candidates += sorted((PROJECT / "data").glob("Phishing_Benign*/" + filename))
        candidates += [PROJECT / "Phishing_Benign_URLs_Collected.zip",
                       PROJECT / "data" / "Phishing_Benign_URLs_Collected.zip"]
    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as z:
                names = [n for n in z.namelist() if Path(n).name == filename]
                if len(names) != 1:
                    raise ValueError("ZIP phải chứa đúng một " + filename)
                raw = z.read(names[0])
        else:
            raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if reader.fieldnames is None or not {"rank", "domain"}.issubset(reader.fieldnames):
            raise ValueError("Danh sách Tranco phải có cột rank, domain")
        ranks = {}
        for row in reader:
            try:
                rank = int(row["rank"])
                domain = row["domain"].strip().lower().rstrip(".").encode("idna").decode("ascii")
                if domain and rank > 0:
                    ranks[domain] = min(rank, ranks.get(domain, rank))
            except (ValueError, UnicodeError):
                continue
        if not ranks:
            raise ValueError("Danh sách thứ hạng rỗng")
        print(f"Đọc {len(ranks):,} tên miền Tranco: {path}")
        return ranks, digest
    raise FileNotFoundError("Thiếu popular_domains_unlabelled.csv hoặc ZIP dữ liệu bổ sung; có thể dùng --ranks")


def known_domain_signal(p):
    # www đơn lẻ và tên miền gốc dùng cùng tín hiệu uy tín cấp domain,
    # không có nghĩa chúng là cùng một website hoặc an toàn tuyệt đối.
    host, domain = p["host"], p["domain"]
    if host in (domain, "www." + domain):
        return int(domain in KNOWN_OFFICIAL_HOSTS or "www." + domain in KNOWN_OFFICIAL_HOSTS)
    # Các subdomain khác phải khớp đúng hostname đã biết.
    return int(host in KNOWN_OFFICIAL_HOSTS)


def extractor():
    # Không tải Public Suffix List qua mạng khi train hoặc dự đoán.
    return tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)


def parse_url(url, extract):
    """Phân tách URL, giữ nguyên thông tin giao thức thiếu."""
    if not isinstance(url, str):
        raise ValueError("URL không phải chuỗi")
    url = url.strip()
    if not url or len(url) > 4096 or any(c.isspace() for c in url):
        raise ValueError("URL lỗi hoặc quá dài")
    has_scheme = bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", url))
    p = urlsplit(url if has_scheme or url.startswith("//") else "//" + url)
    if p.scheme not in ("", "http", "https"):
        raise ValueError("Không phải HTTP/HTTPS")
    host = (p.hostname or "").lower().rstrip(".")
    if not host:
        raise ValueError("Thiếu hostname")
    port = p.port
    is_private_suffix = False
    try:
        ipaddress.ip_address(host)
        subdomain, domain, suffix, is_ip = "", host, "", 1
    except ValueError:
        if "." not in host or not all(host.split(".")):
            raise ValueError("Hostname không hợp lệ")
        # Chuẩn hóa IDN để các bản Unicode/Punycode cùng nhóm tên miền.
        host = host.encode("idna").decode("ascii")
        if len(host) > 253 or any(
            len(label) > 63 or not re.fullmatch(r"[a-z0-9-]+", label)
            or label.startswith("-") or label.endswith("-") for label in host.split(".")
        ):
            raise ValueError("Hostname không hợp lệ")
        ext = extract(host)
        is_private_suffix = bool(ext.is_private)
        subdomain = ext.subdomain if ext.suffix else ""
        domain = ".".join(x for x in (ext.domain, ext.suffix) if x) if ext.suffix else host
        suffix, is_ip = ext.suffix, 0
    # Khóa để loại trùng/mâu thuẫn, không gộp đường dẫn khác nhau.
    key = (host, None if port in (80, 443) else port, p.path or "/", p.query,
           p.username or "", p.password or "")
    return {"url": url, "scheme": p.scheme, "host": host, "domain": domain,
            "suffix": suffix, "subdomain": subdomain, "is_private_suffix": is_private_suffix,
            # '/' là trang gốc, không phải đường dẫn nội dung.
            "path": "" if p.path in ("", "/") else p.path, "query": p.query,
            "port": port, "is_ip": is_ip, "has_userinfo": int(p.username is not None),
            "key": repr(key)}


def entropy(text):
    if not text:
        return 0.0
    n = len(text)
    return -sum((v/n) * math.log2(v/n) for v in Counter(text).values())


def text_features(prefix, text):
    """Đặc trưng đếm riêng, không đếm gộp toàn URL."""
    lower = text.lower()
    return {
        prefix + "_length": len(text),
        prefix + "_digits": sum(c.isdigit() for c in text),
        prefix + "_hyphens": text.count("-"),
        prefix + "_special": sum(not c.isalnum() for c in text),
        prefix + "_entropy": entropy(lower),
        prefix + "_keywords": sum(k in lower for k in KEYWORDS),
    }


# Tập thương hiệu cố định, độc lập với nhãn và dữ liệu kiểm thử.
# Chỉ là đặc trưng cho Random Forest; không tự động gán phishing/an toàn.
BRAND_ROOTS = {
    "google": ("google.com",), "youtube": ("youtube.com",),
    "microsoft": ("microsoft.com", "live.com", "office.com"),
    "apple": ("apple.com", "icloud.com"), "paypal": ("paypal.com",),
    "facebook": ("facebook.com", "fb.com"), "instagram": ("instagram.com",),
    "whatsapp": ("whatsapp.com",), "telegram": ("telegram.org",),
    "tiktok": ("tiktok.com",), "amazon": ("amazon.com",),
    "netflix": ("netflix.com",), "spotify": ("spotify.com",),
    "linkedin": ("linkedin.com",), "github": ("github.com",),
    "dropbox": ("dropbox.com",), "openai": ("openai.com", "chatgpt.com"),
    "chatgpt": ("chatgpt.com", "openai.com"), "yahoo": ("yahoo.com",),
    "adobe": ("adobe.com",), "cloudflare": ("cloudflare.com",),
}

def one_edit(a, b):
    """Khoảng cách tối đa một thao tác, gồm cả đổi chỗ hai ký tự."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(diff) == 1 or (
            len(diff) == 2 and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
        )
    if len(a) > len(b):
        a, b = b, a
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    return a[i:] == b[i+1:]


def belongs_to_brand(host, roots):
    return any(host == root or host.endswith("." + root) for root in roots)


def brand_signals(host, registered_name, subdomain):
    domain_hits = domain_near = sub_hits = 0
    parts = re.findall(r"[a-z0-9]+", registered_name.lower())
    tokens = set(parts + ["".join(parts)])
    tokens.discard("")
    sub = subdomain.lower()
    for brand, roots in BRAND_ROOTS.items():
        if belongs_to_brand(host, roots):
            continue
        if brand in registered_name.lower():
            domain_hits += 1
        elif any(one_edit(t, brand) for t in tokens if abs(len(t)-len(brand)) <= 1):
            domain_near += 1
        if brand in sub:
            sub_hits += 1
    return domain_hits, domain_near, sub_hits


def structure_ratios(prefix, value):
    n = max(len(value), 1)
    return {
        prefix + "_digit_ratio": sum(c.isdigit() for c in value) / n,
        prefix + "_letter_ratio": sum(c.isalpha() for c in value) / n,
        prefix + "_unique_ratio": len(set(value.lower())) / n,
    }


def make_features(p):
    # 1. Protocol: ghi nhận giao thức đầy đủ nhưng không coi HTTPS là an toàn.
    # Train sẽ cân bằng nhóm và gây nhiễu nhẹ đặc trưng HTTP/HTTPS để hạn chế lệ thuộc.
    f = {
        "protocol_https": int(p["scheme"] == "https"),
        "protocol_http": int(p["scheme"] == "http"),
        "protocol_missing": int(not p["scheme"]),
        "protocol_custom_port": int(p["port"] is not None and p["port"] not in (80, 443)),
    }
    # 2. Subdomain: www đơn lẻ là tiền tố thông thường.
    # Vẫn giữ hostname gốc để kiểm tra uy tín chính xác.
    subdomain = "" if p["subdomain"] == "www" else p["subdomain"]
    labels = subdomain.split(".") if subdomain else []
    # Chỉ học các dấu hiệu cấu trúc đặc biệt, không dùng riêng độ dài/sự có mặt.
    # Ví dụ: docs., news. và không có subdomain đều không có dấu hiệu dưới đây.
    # Đây KHÔNG phải quy tắc tin cậy: model vẫn kiểm tra domain và path.
    f["subdomain_extra_labels"] = max(0, len(labels) - 2)
    f["subdomain_long_label"] = max(0, max(map(len, labels), default=0) - 15)
    f["subdomain_digits"] = sum(c.isdigit() for c in subdomain)
    f["subdomain_hyphens"] = subdomain.count("-")
    f["subdomain_keywords"] = sum(k in subdomain for k in KEYWORDS)
    f["subdomain_has_punycode"] = int(any(x.startswith("xn--") for x in labels))
    f["subdomain_label_count"] = len(labels)
    f["subdomain_total_length"] = len(subdomain)
    f["subdomain_entropy"] = entropy(subdomain)
    f.update(structure_ratios("subdomain", subdomain))
    # 3. Domain
    # Tách tên đăng ký và public suffix: tránh đếm dấu chấm của .edu.xx như ký tự bất thường.
    registered_name = p["domain"][:-(len(p["suffix"]) + 1)] if p["suffix"] else p["domain"]
    f.update(text_features("domain", registered_name))
    f.update(structure_ratios("domain", registered_name))
    b_exact, b_near, b_sub = brand_signals(p["host"], registered_name, subdomain)
    f["domain_brand_mismatch"] = b_exact
    f["domain_brand_near_match"] = b_near
    f["subdomain_brand_mismatch"] = b_sub
    suffix_labels = set(p["suffix"].split("."))
    private_suffix = int(p["is_private_suffix"])

    f.update({
        "domain_tld_length": len(p["suffix"]),
        "domain_private_suffix": private_suffix,
        "domain_education_suffix": int(not private_suffix and bool(suffix_labels & {"edu", "ac"})),
        "domain_government_suffix": int(not private_suffix and bool(suffix_labels & {"gov", "gouv", "go"})),
        "domain_is_ip": p["is_ip"],
        "domain_has_punycode": int("xn--" in p["domain"]),
        "domain_userinfo": p["has_userinfo"],
        # Tín hiệu bổ sung, model tự học; KHÔNG trả về an toàn ngay.
        "domain_known_host": known_domain_signal(p),
        # V4: rank KHÔNG phải đầu vào của model. Chỉ dùng để cân bằng mẫu train.
    })
    # 4. Path & Query
    f.update(text_features("path", p["path"]))
    f.update(text_features("query", p["query"]))
    f["path_depth"] = sum(bool(x) for x in p["path"].split("/"))
    f["path_has_uuid"] = int(bool(UUID_PATTERN.search(p["path"])))
    f["query_has_uuid"] = int(bool(UUID_PATTERN.search(p["query"])))
    f["query_param_count"] = sum(bool(x) for x in p["query"].split("&"))
    f.update(structure_ratios("path", p["path"]))
    f.update(structure_ratios("query", p["query"]))
    f["path_percent_escape_count"] = len(re.findall(r"%[0-9a-fA-F]{2}", p["path"]))
    f["query_percent_escape_count"] = len(re.findall(r"%[0-9a-fA-F]{2}", p["query"]))
    decoded_query = unquote(p["query"]).lower()
    f["query_has_external_url"] = int(bool(re.search(r"https?://", decoded_query)))
    f["query_decoded_keywords"] = sum(k in decoded_query for k in KEYWORDS)
    # Nhận diện kiểu cấu trúc thường gặp; không coi có ID là mặc định an toàn.
    segments = [x for x in p["path"].split("/") if x]
    f["path_numeric_id_segments"] = sum(bool(re.fullmatch(r"[0-9]{6,}", x)) for x in segments)
    f["path_handle_segments"] = sum(bool(re.fullmatch(r"@[A-Za-z0-9._-]+", x)) for x in segments)
    f["path_has_video_id"] = int(bool(re.search(r"(?:^|/)video/[0-9]{6,}(?:/|$)", p["path"], re.I)))
    f["path_has_resource_id"] = int(any(
        bool(re.fullmatch(r"[0-9]{6,}", x)) or bool(UUID_PATTERN.fullmatch(x)) for x in segments
    ))
    return f


def transform_urls(urls):
    """Dùng cùng một hàm trong model đã lưu để nhận trực tiếp list URL."""
    extract = extractor()
    if isinstance(urls, str):
        urls = [urls]
    return pd.DataFrame([make_features(parse_url(url, extract)) for url in urls])


def main(max_rows=None, rank_file=None):
    ranks, rank_digest = load_ranks(rank_file)
    data = pd.read_csv(RAW_FILE, dtype={"url": str, "source": str})
    start = len(data)
    data = data[data["label"].isin([0, 1]) & data["url"].notna()].copy()
    print("Loại URL/nhãn thiếu:", start - len(data))
    # Chỉ dành cho chạy thử nhanh, mặc định xử lý toàn bộ.
    if max_rows and len(data) > max_rows:
        data = data.sample(max_rows, random_state=42)
    data["label"] = data["label"].astype(int)

    extract = extractor()
    rows = []
    columns = None
    invalid = 0
    for i, row in enumerate(data.itertuples(index=False), 1):
        try:
            p = parse_url(row.url, extract)
            features = make_features(p)
            if columns is None:
                columns = ["url", "label", "source", "group", "key", "explicit_scheme", "rank_found", "subdomain_present", "scheme", *features]
            rows.append((p["url"], row.label, row.source, p["domain"], p["key"],
                         int(bool(p["scheme"])), int(p["domain"] in ranks), int(p["subdomain"] not in ("", "www")), p["scheme"].upper() or "NO_SCHEME", *features.values()))
        except (ValueError, UnicodeError):
            invalid += 1
        if i % 50000 == 0:
            print(f"Đã xử lý {i:,}/{len(data):,}", flush=True)
    if not rows:
        raise ValueError("Không còn URL hợp lệ")
    out = pd.DataFrame.from_records(rows, columns=columns)
    del rows
    # URL cùng host/path/query nhưng có nhãn khác nhau: loại cả hai bên.
    conflicting = out.groupby("key")["label"].transform("nunique") > 1
    conflict_count = int(conflicting.sum())
    out = out[~conflicting].copy()
    before = len(out)
    # Ưu tiên mẫu có giao thức rõ ràng nếu cùng khóa.
    out = out.sort_values("explicit_scheme", ascending=False, kind="stable")
    out = out.drop_duplicates("key").drop(columns=["key", "explicit_scheme"])
    out.to_csv(FEATURE_FILE, index=False)
    RANK_SNAPSHOT.write_text(rank_digest, encoding="ascii")
    print("\nURL lỗi:", invalid)
    print("Loại mẫu mâu thuẫn:", conflict_count)
    print("Loại mẫu trùng:", before - len(out))
    print("Còn lại:", len(out))
    extra = out["source"].str.startswith("Extra", na=False)
    print(f"URL từ bộ bổ sung còn lại sau lọc: {extra.sum():,}")
    if extra.any():
        print(out.loc[extra, "label"].value_counts().to_string())
    print(out["label"].value_counts().to_string())
    print("File đầu ra:", FEATURE_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-rows", type=int, help="Chỉ dùng để chạy thử nhanh")
    parser.add_argument("--ranks", help="Đường dẫn CSV Tranco hoặc ZIP dữ liệu bổ sung")
    args = parser.parse_args()
    main(args.max_rows, args.ranks)
