"""Parse Bank of Korea '2026 경제금융용어 800선' PDF into econ_terms.json and expanded econ_sentences.csv."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf

PDF_PATH = Path(
    r"C:\Users\lgiht\.gemini\antigravity\brain\5fa47858-d63d-4c86-b47b-f42757727267\.user_uploaded\media_1796702602255_489b3c57.pdf"
)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
TERMS_JSON_PATH = DATA_DIR / "econ_terms.json"
SENTENCES_CSV_PATH = DATA_DIR / "econ_sentences.csv"
SEED_SENTENCES_PATH = DATA_DIR / "econ_sentences_seed.csv"

CATEGORY_KEYWORDS = {
    "통화정책": [
        "금리", "기준금리", "통화정책", "한국은행", "중앙은행", "연준", "FOMC",
        "유동성", "지급준비율", "공개시장", "콜금리", "레포", "RP", "양적완화",
        "긴축", "인플레이션", "디스인플레이션", "물가안정", "금융통화위원회",
        "통화량", "M1", "M2", "본원통화", "대출", "여신", "수신", "예금", "은행",
        "지급결제", "가계부채", "DSR", "LTV", "DTI", "여신", "부실", "건전성",
        "자본비율", "바젤", "BIS", "핀테크", "가상자산", "CBDC", "스테이블코인",
    ],
    "거시경제": [
        "GDP", "국내총생산", "GNI", "국민소득", "경제성장", "경기", "불황", "호황",
        "스태그플레이션", "물가", "소비자물가", "생산자물가", "실업률", "고용",
        "재정", "조세", "세금", "정부지출", "국가채무", "재정수지", "가계수지",
        "경상수지", "무역수지", "수출", "수입", "관세", "FTA", "국제수지",
        "기대인플레이션", "잠재성장률", "생산성", "인구", "저축률", "소비", "투자",
        "기후", "탄소", "ESG", "디지털", "공급망", "원자재", "유가",
    ],
    "증권/투자": [
        "주식", "주가", "증시", "코스피", "코스닥", "상장", "IPO", "공모",
        "PER", "PBR", "ROE", "EPS", "배당", "시가총액", "공매도", "유상증자",
        "무상증자", "자사주", "펀드", "ETF", "파생상품", "선물", "옵션",
        "변동성", "VIX", "V-KOSPI", "주주", "지배구조", "M&A", "인수합병",
        "벤처", "사모펀드", "PEF", "리츠", "REITs", "헤지펀드", "포트폴리오",
        "분산투자", "위험자산", "회계", "재무제표", "영업이익", "당기순이익",
    ],
    "채권/외환": [
        "채권", "국채", "회사채", "금리차", "스프레드", "장단기", "수익률곡선",
        "듀레이션", "만기수익률", "YTM", "신용등급", "디폴트", "부도", "CDS",
        "환율", "원달러", "달러", "엔화", "유로", "위안", "외환", "외환보유액",
        "외환시장", "환헤지", "스왑", "통화스왑", "금리스왑", "자본유출",
        "기축통화", "SDR", "IMF", "발행시장", "유통시장", "자산유동화", "ABS", "MBS",
    ],
}


def classify_category(term: str, desc: str, related: list[str]) -> str:
    """Assign one of the 4 project categories by weighted keyword matching."""
    scores = {cat: 0 for cat in CATEGORY_KEYWORDS}
    text_term = term.lower()
    text_rel = " ".join(related).lower()
    text_desc = desc.lower()

    for cat, kws in CATEGORY_KEYWORDS.items():
        for kw in kws:
            kw_l = kw.lower()
            if kw_l in text_term:
                scores[cat] += 5
            if kw_l in text_rel:
                scores[cat] += 3
            if kw_l in text_desc:
                scores[cat] += text_desc.count(kw_l)

    best_cat, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score == 0:
        return "거시경제"
    return best_cat


def extract_aliases(raw_term: str) -> tuple[str, list[str]]:
    """Build clean term name and matching aliases from raw PDF heading."""
    term = re.sub(r"\s+", " ", raw_term).strip()
    aliases: list[str] = []

    # Handle slash-separated pairs like "간접금융/직접금융"
    if "/" in term and "(" not in term:
        parts = [p.strip() for p in term.split("/") if len(p.strip()) >= 2]
        aliases.extend(parts)

    # Handle parenthetical abbreviations/English names like "가계부실위험지수(HDRI)"
    m = re.match(r"^(.+?)\(([^()]+)\)$", term)
    if m:
        base = m.group(1).strip()
        inside = m.group(2).strip()
        if len(base) >= 2:
            aliases.append(base)
        # Keep short uppercase acronyms (e.g., HDRI, DSR, GDP) or multi-char Korean aliases
        if (inside.isupper() and 2 <= len(inside) <= 12) or (
            re.search(r"[가-힣]", inside) and len(inside) >= 2
        ):
            aliases.append(inside)

    # Deduplicate while preserving order and excluding exact match with term
    seen = {term}
    deduped = []
    for a in aliases:
        if a and a not in seen:
            seen.add(a)
            deduped.append(a)
    return term, deduped


def join_korean_lines(lines: list[str]) -> str:
    """Join wrapped PDF lines cleanly into readable Korean prose."""
    merged = ""
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if not merged:
            merged = s
            continue
        # If previous line ended with hyphen or Korean syllable without trailing space, join tightly
        if merged.endswith("-"):
            merged = merged[:-1] + s
        elif re.search(r"[A-Za-z0-9.,;:)\]]$|[가-힣]$", merged) and re.match(
            r"^[A-Za-z0-9(\[]", s
        ):
            # Add space before English/number if previous char was Latin/punct, or no space if Korean
            if re.search(r"[가-힣]$", merged):
                merged += s
            else:
                merged += " " + s
        elif re.search(r"[가-힣]$", merged) and re.match(r"^[가-힣]", s):
            # In Korean PDFs, wrapped words often break mid-word without a space unless original had trailing space
            merged += s
        else:
            merged += " " + s
    return re.sub(r"\s+", " ", merged).strip()


def first_sentence(text: str, max_len: int = 120) -> str:
    """Extract concise one-line description from the first sentence."""
    # Split on '. ' or '다.'
    m = re.search(r"^(.+?다\.)(?:\s|$)", text)
    sent = m.group(1).strip() if m else text.split(".")[0].strip() + "."
    if len(sent) > max_len:
        return sent[: max_len - 1].rstrip() + "…"
    return sent


def parse_pdf_entries(pdf_path: Path) -> list[dict]:
    """Parse all term entries from pages 19-423 (0-indexed 18-422) of BOK 800 PDF."""
    doc = pymupdf.open(pdf_path)
    entries: list[dict] = []
    current = None
    in_related = False

    for page_idx in range(18, len(doc)):
        page_dict = doc[page_idx].get_text("dict")
        # Sort blocks top-to-bottom
        blocks = sorted(
            [b for b in page_dict["blocks"] if "lines" in b],
            key=lambda b: b["bbox"][1],
        )
        for block in blocks:
            for line in block["lines"]:
                y0 = line["bbox"][1]
                # Skip top running header and bottom page number / book title
                if y0 < 60 or y0 > 670:
                    continue

                spans = line["spans"]
                raw_text = "".join(s["text"] for s in spans)
                text = raw_text.strip()
                if not text:
                    continue

                # Detect initial consonant section divider (e.g. 'ㄱ', 'ㄴ', 'A-Z')
                fonts = {s["font"] for s in spans}
                sizes = [s["size"] for s in spans]
                colors = {s["color"] for s in spans}

                if "NanumSquareOTFEB" in fonts and max(sizes) >= 13.0:
                    continue

                # Detect term heading: SUIT-ExtraBold or DIN-Bold at ~14pt (color varies by consonant section)
                is_heading = (
                    any(f in ("SUIT-ExtraBold", "DIN-Bold") for f in fonts)
                    and max(sizes) >= 13.0
                )

                if is_heading:
                    # Sometimes a long heading wraps onto two consecutive heading lines
                    if (
                        current is not None
                        and not current["body_lines"]
                        and not current["related_parts"]
                    ):
                        current["raw_term"] += " " + text
                    else:
                        if current is not None:
                            entries.append(current)
                        current = {
                            "raw_term": text,
                            "body_lines": [],
                            "related_parts": [],
                        }
                    in_related = False
                    continue

                if current is None:
                    continue

                if "연관검색어" in text:
                    in_related = True
                    after = text.split("연관검색어", 1)[1].strip()
                    if after:
                        current["related_parts"].append(after)
                    continue

                if in_related:
                    # Wrapped 연관검색어 continuation
                    current["related_parts"].append(text)
                else:
                    # Preserve trailing space info for line joining
                    current["body_lines"].append(raw_text.rstrip("\r\n"))

    if current is not None:
        entries.append(current)

    return entries


def join_preserving_spaces(raw_lines: list[str]) -> str:
    """Join lines using trailing space as word boundary clue."""
    if not raw_lines:
        return ""
    buf = []
    for i, line in enumerate(raw_lines):
        has_trailing_space = line.endswith(" ")
        s = line.strip()
        if not s:
            continue
        buf.append(s + (" " if has_trailing_space else ""))
    joined = "".join(buf)
    # Clean up spaces around punctuation
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined


def build_datasets():
    raw_entries = parse_pdf_entries(PDF_PATH)
    print(f"Raw PDF entries extracted: {len(raw_entries)}")

    # Load existing 30 curated terms to preserve high-craft short_desc/category where identical
    existing_map = {}
    if TERMS_JSON_PATH.exists():
        with open(TERMS_JSON_PATH, "r", encoding="utf-8") as f:
            for item in json.load(f):
                existing_map[item["term"]] = item

    glossary = []
    seen_terms = set()

    for entry in raw_entries:
        term, aliases = extract_aliases(entry["raw_term"])
        if not term or term in seen_terms:
            continue
        seen_terms.add(term)

        detail_desc = join_preserving_spaces(entry["body_lines"])
        if not detail_desc:
            continue

        rel_str = " ".join(entry["related_parts"])
        related = [
            re.sub(r"\s+", " ", r).strip()
            for r in rel_str.split(",")
            if r.strip()
        ]

        # Check if curated entry matches exact term or base alias
        curated = existing_map.get(term)
        if not curated:
            for a in aliases:
                if a in existing_map:
                    curated = existing_map[a]
                    break

        category = (
            curated["category"]
            if curated
            else classify_category(term, detail_desc, related)
        )
        short_desc = curated["short_desc"] if curated else first_sentence(detail_desc)
        if curated:
            for a in curated.get("aliases", []):
                if a not in aliases and a != term:
                    aliases.append(a)
            for kw in curated.get("context_keywords", []):
                if kw not in related:
                    related.append(kw)

        glossary.append(
            {
                "term": term,
                "aliases": aliases,
                "category": category,
                "short_desc": short_desc,
                "detail_desc": detail_desc,
                "context_keywords": related[:10],
            }
        )

    # Ensure any curated terms not found verbatim in PDF are still kept
    for c_term, c_item in existing_map.items():
        if c_term not in seen_terms and not any(
            c_term in g["aliases"] for g in glossary
        ):
            glossary.append(c_item)

    with open(TERMS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(glossary, f, ensure_ascii=False, indent=2)

    cat_counts = Counter(g["category"] for g in glossary)
    print(f"Saved {len(glossary)} terms to {TERMS_JSON_PATH}")
    print("Category distribution in glossary:", dict(cat_counts))

    # Preserve original 120 seed sentences on first run
    if not SEED_SENTENCES_PATH.exists() and SENTENCES_CSV_PATH.exists():
        SEED_SENTENCES_PATH.write_text(
            SENTENCES_CSV_PATH.read_text(encoding="utf-8"), encoding="utf-8"
        )

    seed_rows = []
    if SEED_SENTENCES_PATH.exists():
        with open(SEED_SENTENCES_PATH, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            seed_rows = [(r["label"].strip(), r["text"].strip()) for r in reader]

    # Extract clean sentences from BOK definitions for model training
    seen_texts = {t for _, t in seed_rows}
    augmented_rows = list(seed_rows)

    for g in glossary:
        # Split into sentences ending with 다.
        sents = re.findall(r"[^.!?]+다\.", g["detail_desc"])
        added_for_term = 0
        for s in sents:
            s_clean = re.sub(r"\s+", " ", s).strip()
            # Filter out formulas, very short or very long lines
            if (
                len(s_clean) < 25
                or len(s_clean) > 220
                or "=" in s_clean
                or "×" in s_clean
                or s_clean in seen_texts
            ):
                continue
            seen_texts.add(s_clean)
            augmented_rows.append((g["category"], s_clean))
            added_for_term += 1
            if added_for_term >= 3:
                break

    with open(SENTENCES_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "text"])
        writer.writerows(augmented_rows)

    sent_counts = Counter(lbl for lbl, _ in augmented_rows)
    print(f"Saved {len(augmented_rows)} training sentences to {SENTENCES_CSV_PATH}")
    print("Category distribution in sentences:", dict(sent_counts))


if __name__ == "__main__":
    build_datasets()
