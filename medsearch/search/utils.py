from __future__ import annotations
import os, json, re, math, unicodedata
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Iterable
from underthesea import word_tokenize

# =========================
# CẤU HÌNH & ĐƯỜNG DẪN
# =========================
try:
    # Nếu chạy dưới Django, lấy BASE_DIR từ settings (nếu có)
    from django.conf import settings  # type: ignore
    BASE_DIR = Path(getattr(settings, "BASE_DIR", Path(__file__).resolve().parents[2]))
    SETTINGS_CORPUS = getattr(settings, "MEDSEARCH_CORPUS_PATH", "").strip()
    SETTINGS_INDEX = getattr(settings, "MEDSEARCH_INDEX_PATH", "").strip()
except Exception:
    BASE_DIR = Path(__file__).resolve().parents[2]
    SETTINGS_CORPUS = ""
    SETTINGS_INDEX = ""

DATA_DIR = BASE_DIR / "data"

# Ưu tiên:
# 1) settings.MEDSEARCH_CORPUS_PATH nếu có
# 2) ENV MEDSEARCH_CORPUS_PATH
# 3) data/medicines.json hoặc data/thuoc.jsonl hoặc data/thuoc.json
DEFAULT_PATHS = [
    SETTINGS_CORPUS,
    os.environ.get("MEDSEARCH_CORPUS_PATH", "").strip(),
    str(DATA_DIR / "medicines_seg_data.json"),
    str(DATA_DIR / "medicines.json"),
    str(DATA_DIR / "thuoc.jsonl"),
    str(DATA_DIR / "thuoc.json"),
]

# =========================
# TIỆN ÍCH XỬ LÝ CHUỖI
# =========================
_token_re = re.compile(r"\w+", re.UNICODE)

def strip_accents(s: str) -> str:
    if not s:
        return ""
    nf = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nf if not unicodedata.combining(ch))

def normalize(s: str) -> str:
    s = (s or "").lower()
    s = strip_accents(s)
    return s

def tokenize(text: str) -> List[str]:
    """
    Sử dụng underthesea để tách từ tiếng Việt.
    Giữ lại các token có chứa chữ cái hoặc số.
    """
    if not text:
        return []
    text = text.lower()
    tokens = word_tokenize(text)
    clean_tokens = []
    for t in tokens:
        # Loại bỏ các ký tự đặc biệt, chỉ giữ lại từ có chữ/số
        if re.search(r'[a-zA-Z0-9]', t):
            clean_tokens.append(t)
    return clean_tokens

# =========================
# NẠP CORPUS & CHUẨN HÓA BẢN GHI
# =========================
def _load_lines_jsonl(path: Path) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue

def _load_json_array_or_object(path: Path) -> Iterable[dict]:
    """
    Hỗ trợ:
      - MẢNG JSON: [ {...}, {...}, ... ]
      - OBJECT có key 'data': { "data": [ {...}, ... ] }
      - OBJECT đơn lẻ (yield chính object đó nếu là dict)
    """
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        for it in obj:
            if isinstance(it, dict):
                yield it
    elif isinstance(obj, dict):
        if "data" in obj and isinstance(obj["data"], list):
            for it in obj["data"]:
                if isinstance(it, dict):
                    yield it
        else:
            yield obj

def _detect_corpus_path() -> Path | None:
    for p in DEFAULT_PATHS:
        if p and Path(p).exists():
            return Path(p)
    return None

def _ensure_record_shape(rec: dict, idx: int) -> dict:
    """
    Chuẩn hóa field tối thiểu và gộp text lập chỉ mục:
      - doc_id, ten_thuoc, cong_dung, duong_dung, nha_sx
      - thêm: gia_tien, xuat_xu, dang_bao_che, lieu_dung_va_cach_dung, nguon_url (nếu có)
      - text = concat các field hữu ích để index
    """
    doc_id = rec.get("doc_id") or rec.get("id") or rec.get("_id") or f"doc_{idx}"

    ten_thuoc = (
        rec.get("ten_thuoc")
        or rec.get("ten")
        or rec.get("name")
        or ""
    )
    cong_dung = (
        rec.get("cong_dung")
        or rec.get("mo_ta")
        or rec.get("mota")
        or rec.get("description")
        or ""
    )
    duong_dung = rec.get("duong_dung") or rec.get("đường_dùng") or rec.get("route") or ""
    nha_sx = rec.get("nha_sx") or rec.get("nsx") or rec.get("manufacturer") or ""

    gia_tien = rec.get("gia_tien", "")
    xuat_xu = rec.get("xuat_xu", "")
    dang_bao_che = rec.get("dang_bao_che", "")
    lieu_dd = rec.get("lieu_dung_va_cach_dung", "")
    nguon_url = rec.get("nguon_url", "")

    fields_for_text = [
        ten_thuoc, cong_dung, duong_dung, nha_sx, gia_tien, xuat_xu, dang_bao_che, lieu_dd
    ]
    text = " || ".join([x for x in fields_for_text if x])

    out = {
        "doc_id": str(doc_id),
        "ten_thuoc": ten_thuoc,
        "cong_dung": cong_dung,
        "duong_dung": duong_dung,
        "nha_sx": nha_sx,
        "gia_tien": gia_tien,
        "xuat_xu": xuat_xu,
        "dang_bao_che": dang_bao_che,
        "lieu_dung_va_cach_dung": lieu_dd,
        "nguon_url": nguon_url,
        "text": text,
    }
    out.update(rec)
    return out

def _load_corpus() -> List[dict]:
    path = _detect_corpus_path()
    records: List[dict] = []
    if path and path.exists():
        if path.suffix.lower() in [".jsonl", ".ndjson"]:
            loader = _load_lines_jsonl(path)
        else:
            loader = _load_json_array_or_object(path)
        for i, rec in enumerate(loader):
            if isinstance(rec, dict):
                records.append(_ensure_record_shape(rec, i))
    else:
        # ---- FALLBACK: dữ liệu mẫu để chạy thử ngay ----
        sample = [
            {
                "doc_id": "thuoc_0001",
                "ten_thuoc": "Paracetamol 500mg",
                "cong_dung": "Giảm đau hạ sốt cho người lớn.",
                "duong_dung": "Uống",
                "nha_sx": "ABC Pharma",
            },
            {
                "doc_id": "thuoc_0002",
                "ten_thuoc": "Ibuprofen 200mg",
                "cong_dung": "Giảm đau, kháng viêm nhóm NSAID.",
                "duong_dung": "Uống",
                "nha_sx": "XYZ Pharma",
            },
            {
                "doc_id": "thuoc_0003",
                "ten_thuoc": "Vitamin C 1000mg",
                "cong_dung": "Bổ sung vitamin C, tăng miễn dịch.",
                "duong_dung": "Uống",
                "nha_sx": "Nutri Co",
            },
        ]
        for i, rec in enumerate(sample):
            records.append(_ensure_record_shape(rec, i))
    return records

# =========================
# CHỈ MỤC TF-IDF (thuần Python)
# =========================
class TFIDFIndex:
    """
    TF-IDF (log-idf) + cosine similarity, thuần Python.
    - TF: raw count hoặc log(1+tf).
    - IDF: log(N / df).
    - Chuẩn hoá vector bằng norm L2; score = cosine(q, d).
    """
    def __init__(self, use_log_tf: bool = True):
        self.use_log_tf = use_log_tf
        self.N = 0
        self.term_df: Dict[str, int] = defaultdict(int)     # df(t)
        self.postings: Dict[str, List[Tuple[str, int]]] = defaultdict(list)  # t -> [(doc_id, tf)]
        self.idf: Dict[str, float] = {}
        self.doc_vecs: Dict[str, Dict[str, float]] = {}     # doc_id -> {term: tfidf}
        self.doc_norm: Dict[str, float] = {}                # ||d||
        self._built = False

    def build(self, docs: Iterable[Tuple[str, List[str]]]):
        # 1) Thu thập tf + df
        tmp_tf: Dict[str, Counter] = {}
        doc_ids: List[str] = []
        for doc_id, toks in docs:
            doc_ids.append(doc_id)
            cnt = Counter(toks)
            tmp_tf[doc_id] = cnt
            for term in cnt.keys():
                self.term_df[term] += 1
        self.N = len(doc_ids)

        # 2) Tính IDF
        self.idf = {t: math.log(self.N / (df if df > 0 else 1)) for t, df in self.term_df.items()}

        # 3) Tính TF-IDF cho từng tài liệu + norm L2
        for doc_id in doc_ids:
            cnt = tmp_tf[doc_id]
            vec: Dict[str, float] = {}
            for term, tf in cnt.items():
                tfw = math.log(1 + tf) if self.use_log_tf else float(tf)
                vec[term] = tfw * self.idf.get(term, 0.0)
            norm = math.sqrt(sum(w*w for w in vec.values())) or 1.0
            self.doc_vecs[doc_id] = vec
            self.doc_norm[doc_id] = norm

        # 4) Duy trì postings để truy xuất nhanh theo term
        for doc_id, cnt in tmp_tf.items():
            for term, tf in cnt.items():
                self.postings[term].append((doc_id, tf))

        self._built = True

    def load_from_dict(self, index_dict: Dict[str, Dict[str, Dict]], doc_ids: List[str]):
        """
        Nạp chỉ mục từ dictionary (định dạng của Module 2).
        Cấu trúc: { "token": { "doc_id": { "tf": count, "positions": [...] } } }
        """
        self.N = len(doc_ids)
        self.postings = defaultdict(list)
        self.term_df = defaultdict(int)
        
        # 1) Reconstruct postings and term_df
        tmp_tf: Dict[str, Counter] = defaultdict(Counter)
        for term, doc_hits in index_dict.items():
            self.term_df[term] = len(doc_hits)
            for doc_id, info in doc_hits.items():
                tf = info.get('tf', 0)
                self.postings[term].append((doc_id, tf))
                tmp_tf[doc_id][term] = tf
        
        # 2) Tính IDF
        self.idf = {t: math.log(self.N / (df if df > 0 else 1)) for t, df in self.term_df.items()}

        # 3) Tính TF-IDF cho từng tài liệu + norm L2
        for doc_id in doc_ids:
            cnt = tmp_tf[doc_id]
            vec: Dict[str, float] = {}
            for term, tf in cnt.items():
                tfw = math.log(1 + tf) if self.use_log_tf else float(tf)
                vec[term] = tfw * self.idf.get(term, 0.0)
            norm = math.sqrt(sum(w*w for w in vec.values())) or 1.0
            self.doc_vecs[doc_id] = vec
            self.doc_norm[doc_id] = norm

        self._built = True

    def _query_vector(self, query_tokens: List[str]) -> Tuple[Dict[str, float], float]:
        q_cnt = Counter(query_tokens)
        q_vec: Dict[str, float] = {}
        for term, tf in q_cnt.items():
            if term in self.idf:
                tfw = math.log(1 + tf) if self.use_log_tf else float(tf)
                q_vec[term] = tfw * self.idf[term]
        q_norm = math.sqrt(sum(w*w for w in q_vec.values())) or 1.0
        return q_vec, q_norm

    def score(self, query_tokens: List[str]) -> Dict[str, float]:
        """
        Trả về cosine similarity: (q·d)/(|q||d|) cho các tài liệu chứa ít nhất 1 term của truy vấn.
        """
        assert self._built, "TFIDFIndex chưa build"
        if not query_tokens:
            return {}

        q_vec, q_norm = self._query_vector(query_tokens)
        if not q_vec:
            return {}

        candidate_docs: Dict[str, float] = defaultdict(float)  # dot-product q·d
        for term, wq in q_vec.items():
            for doc_id, _tf in self.postings.get(term, []):
                wd = self.doc_vecs[doc_id].get(term, 0.0)
                candidate_docs[doc_id] += wq * wd

        scores: Dict[str, float] = {}
        for doc_id, dot in candidate_docs.items():
            denom = q_norm * (self.doc_norm.get(doc_id, 1.0) or 1.0)
            scores[doc_id] = dot / denom if denom > 0 else 0.0

        return scores

# =========================
# NẠP DỮ LIỆU & DỰNG CHỈ MỤC
# =========================
DOCS: List[dict] = _load_corpus()
DOC_MAP: Dict[str, dict] = {rec["doc_id"]: rec for rec in DOCS}

# Tạo tokens cho mỗi doc từ field 'text'
DOC_TOKENS: Dict[str, List[str]] = {}
for rec in DOCS:
    doc_id = rec["doc_id"]
    toks = tokenize(rec.get("text", "") or (rec.get("ten_thuoc","") + " " + rec.get("cong_dung","")))
    DOC_TOKENS[doc_id] = toks

_tfidf = TFIDFIndex(use_log_tf=True)

# Kiểm tra xem có file chỉ mục đã xây dựng sẵn không
index_path = Path(SETTINGS_INDEX) if SETTINGS_INDEX else None
if index_path and index_path.exists():
    try:
        print(f"Đang nạp chỉ mục từ: {index_path}")
        with open(index_path, 'r', encoding='utf-8') as f:
            idx_dict = json.load(f)
        _tfidf.load_from_dict(idx_dict, list(DOC_MAP.keys()))
        print(f"Đã nạp chỉ mục thành công với {len(idx_dict)} từ.")
    except Exception as e:
        print(f"Lỗi khi nạp chỉ mục: {e}. Đang thực hiện index lại...")
        _tfidf.build((doc_id, toks) for doc_id, toks in DOC_TOKENS.items())
else:
    print("Không tìm thấy file chỉ mục. Đang xây dựng chỉ mục mới...")
    _tfidf.build((doc_id, toks) for doc_id, toks in DOC_TOKENS.items())

# =========================
# API TÌM KIẾM CHO WEB
# =========================
def search(query: str, topk: int = 50) -> List[Tuple[str, float]]:
    """
    Trả về danh sách (doc_id, score) đã sắp xếp giảm dần theo TF-IDF cosine.
    - query: chuỗi truy vấn người dùng (có dấu hay không đều được).
    - topk: số kết quả tối đa.
    """
    q_tokens = tokenize(query or "")
    if not q_tokens:
        return []

    scores = _tfidf.score(q_tokens)
    if not scores:
        return []

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    if topk and topk > 0:
        ranked = ranked[:topk]
    return [(doc_id, float(score)) for doc_id, score in ranked]

def reload_index():
    """
    Dùng khi thay/cập nhật dữ liệu trong runtime (admin/backoffice).
    """
    global DOCS, DOC_MAP, DOC_TOKENS, _tfidf
    DOCS = _load_corpus()
    DOC_MAP = {rec["doc_id"]: rec for rec in DOCS}
    DOC_TOKENS = {}
    for rec in DOCS:
        doc_id = rec["doc_id"]
        toks = tokenize(rec.get("text", "") or (rec.get("ten_thuoc","") + " " + rec.get("cong_dung","")))
        DOC_TOKENS[doc_id] = toks
    _tfidf = TFIDFIndex(use_log_tf=True)
    _tfidf.build((doc_id, toks) for doc_id, toks in DOC_TOKENS.items())

# =========================
# TIỆN ÍCH TRA CỨU (tuỳ chọn)
# =========================
def get_document(doc_id: str) -> dict:
    return DOC_MAP.get(doc_id, {})

def all_doc_ids() -> List[str]:
    return list(DOC_MAP.keys())
