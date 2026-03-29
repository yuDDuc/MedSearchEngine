from __future__ import annotations
from typing import List, Dict, Tuple, Set
import math

from django.http import HttpRequest, JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from .utils import DOC_MAP, search

import json


def _normalize(s: str) -> str:
    return (s or "").lower().strip()


def _tokenize(q: str) -> List[str]:
    return [t for t in _normalize(q).split() if len(t) >= 2]


def build_snippet_with_highlight(rec: Dict, query: str) -> str:
    text = (rec or {}).get("cong_dung", "") or ""
    q = (query or "").strip()
    if not text or not q:
        return (text[:180] + "…") if len(text) > 180 else text
    low_text = text.lower()
    tokens = [t for t in q.lower().split() if len(t) >= 2]
    positions = [low_text.find(t) for t in tokens if t in low_text]
    pos = min(positions) if positions else -1
    if pos == -1:
        snippet = text[:200]
    else:
        start = max(0, pos - 80)
        end = min(len(text), pos + 120)
        snippet = text[start:end]
        if start > 0:
            snippet = "…" + snippet
        if end < len(text):
            snippet = snippet + "…"
    html = snippet
    uniq = sorted(set(tokens), key=len, reverse=True)
    for t in uniq:
        html = html.replace(t, f"<mark>{t}</mark>")
        html = html.replace(t.capitalize(), f"<mark>{t.capitalize()}</mark>")
        html = html.replace(t.upper(), f"<mark>{t.upper()}</mark>")
    return html


@require_GET
def home(request: HttpRequest):
    return render(request, "search/home.html", {"q": "", "results": [], "total": 0})


@require_GET
def search_view(request: HttpRequest):
    q = (request.GET.get("q") or "").strip()
    ranked: List[Tuple[str, float]] = search(q) if q else []
    items = []
    for doc_id, score in ranked[:50]:
        rec = DOC_MAP.get(doc_id, {})
        snippet_html = build_snippet_with_highlight(rec, q)
        url = rec.get("url") or rec.get("nguon_url") or ""
        items.append({
            "doc_id": doc_id,
            "score": score,
            "ten_thuoc": rec.get("ten_thuoc", ""),
            "snippet_html": snippet_html,
            "url": url,
        })
    return render(request, "search/home.html", {"q": q, "results": items, "total": len(ranked)})



@require_GET
def search_api(request: HttpRequest):
    q = (request.GET.get("q") or "").strip()
    ranked: List[Tuple[str, float]] = search(q) if q else []
    payload = []
    for doc_id, score in ranked[:50]:
        rec = DOC_MAP.get(doc_id, {})
        payload.append({
            "doc_id": doc_id,
            "score": score,
            "ten_thuoc": rec.get("ten_thuoc", ""),
            "cong_dung": rec.get("cong_dung", ""),
            "url": rec.get("url", ""),
        })
    return JsonResponse({"query": q, "results": payload})


def _precision_at_k(ranked_ids: List[str], truth: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    topk = ranked_ids[:k]
    hits = sum(1 for d in topk if d in truth)
    return hits / float(k)


def _average_precision(ranked_ids: List[str], truth: Set[str]) -> float:
    if not truth:
        return 0.0
    score = 0.0
    hit = 0
    for i, d in enumerate(ranked_ids, start=1):
        if d in truth:
            hit += 1
            score += hit / float(i)
    return score / float(len(truth))


def _reciprocal_rank(ranked_ids: List[str], truth: Set[str]) -> float:
    for i, d in enumerate(ranked_ids, start=1):
        if d in truth:
            return 1.0 / float(i)
    return 0.0


def _ndcg_at_k(ranked_ids: List[str], truth: Set[str], k: int) -> float:
    gains = [1.0 if d in truth else 0.0 for d in ranked_ids]
    dcg = 0.0
    for i, g in enumerate(gains[:k], start=1):
        if i == 1:
            dcg += g
        else:
            dcg += g / math.log2(i)
    ideal_gains = sorted(gains, reverse=True)
    idcg = 0.0
    for i, g in enumerate(ideal_gains[:k], start=1):
        if i == 1:
            idcg += g
        else:
            idcg += g / math.log2(i)
    return (dcg / idcg) if idcg > 0 else 0.0


AUTO_QUERIES: List[str] = [
  "Vitamin b",
  "thuốc hạ sốt",
  "paracetamol",
  "thuốc nhỏ mũi",
  "thuốc trị viêm họng",
  "omega 3",
  "thuốc giảm đau",
  "thuốc giảm nhức đầu",
  "thuốc tiêu hóa",
  "thuốc trị đau răng",
  "thuốc trị mất ngủ",
  "thuốc chống say xe",
  "thuốc hạ đường huyết",
  "thuốc bổ thận",
  "thuốc trị hôi miệng"
]



def _guess_truth_ids(query: str, limit_low=5, limit_high=10) -> List[str]:
    toks = _tokenize(query)
    if not toks:
        return []
    scored: List[Tuple[str, int]] = []
    for did, rec in DOC_MAP.items():
        name = _normalize(rec.get("ten_thuoc", ""))
        use = _normalize(rec.get("cong_dung", ""))
        score = 0
        for t in toks:
            if t in name:
                score += 2
            if t in use:
                score += 1
        if score > 0:
            scored.append((did, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    cands = [d for d, _ in scored[:max(limit_high, limit_low)]]
    return cands[:limit_high] if len(cands) >= limit_low else cands


@require_GET
def evaluate_auto_view(request: HttpRequest):
    TOP_K = 50
    rows: List[Dict] = []
    ap_values: List[float] = []

    from django.conf import settings
    GROUND_TRUTH_PATH = str(getattr(settings, "EVAL_GT_PATH", ""))
    try:
        with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
            GROUND_TRUTH = json.load(f)
    except (FileNotFoundError, ValueError):
        GROUND_TRUTH = {}

    for q in AUTO_QUERIES:
        truth_list = GROUND_TRUTH.get(q, [])
        truth_ids = set(truth_list)

        ranked_pairs = search(q)[:TOP_K]
        ranked_ids = [d for d, _ in ranked_pairs]

        p10 = _precision_at_k(ranked_ids, truth_ids, 10)
        ap = _average_precision(ranked_ids, truth_ids)
        nd = _ndcg_at_k(ranked_ids, truth_ids, 10)
        rr = _reciprocal_rank(ranked_ids, truth_ids)

        ap_values.append(ap)
        rows.append({
            "query": q,
            "gt": len(truth_ids),
            "p10": f"{p10:.4f}",
            "ap": f"{ap:.4f}",
            "ndcg10": f"{nd:.4f}",
            "rr": f"{rr:.4f}",
        })

    map_score = sum(ap_values) / len(ap_values) if ap_values else 0.0
    return render(request, "search/evaluate.html", {
        "error": None,
        "has_data": True,
        "rows": rows,
        "map_score": f"{map_score:.4f}",
        "gt_path": GROUND_TRUTH_PATH,
        "module_path": "internal:utils.search",
    })
