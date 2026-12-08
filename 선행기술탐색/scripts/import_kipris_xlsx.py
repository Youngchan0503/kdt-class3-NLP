"""Parse KIPRIS Excel (.xlsx) export without external deps and build prior_art.json & train_ideas.csv."""

import csv
import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

XLSX_PATH = Path(
    r"C:\Users\lgiht\.gemini\antigravity\brain\5fa47858-d63d-4c86-b47b-f42757727267\.user_uploaded\media_1796709492194_c4bac702.xlsx"
)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

# 공식 WIPO CPC 대분류(A~H) -> 직관적 한국어 6대 기술 분야 매핑
CPC_DOMAIN_MAP = {
    "A": "생활·바이오/의료",
    "B": "운수·로봇/제조",
    "C": "화학·소재",
    "D": "화학·소재",
    "E": "건설·기계/설비",
    "F": "건설·기계/설비",
    "G": "컴퓨터·AI/계측",
    "H": "전기·반도체/배터리",
}

STOPWORDS = {
    "본", "발명은", "발명의", "발명에", "따른", "관한", "것으로서", "위한", "대한", "통해",
    "포함하는", "포함한다", "단계", "장치", "방법", "시스템", "및", "수", "있는", "있으며",
    "하는", "되는", "하여", "이용하여", "기반", "제공하는", "특징으로", "한다", "상기",
    "제1", "제2", "제3", "하나", "이상의", "실시예에", "개시된다", "제공된다", "것을",
    "있어", "있어서", "구비하는", "형성된", "형성되는", "배치되는", "연결되는", "포함할",
}


def col_to_idx(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def read_xlsx_rows(xlsx_path: Path) -> list[list[str]]:
    with zipfile.ZipFile(xlsx_path) as z:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root_ss = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("main:si", NS):
                text = "".join(t.text or "" for t in si.findall(".//main:t", NS))
                shared_strings.append(text)

        sheet_name = "xl/worksheets/sheet1.xml"
        root_sh = ET.fromstring(z.read(sheet_name))
        rows: list[list[str]] = []
        for row_el in root_sh.findall(".//main:sheetData/main:row", NS):
            cells = {}
            max_c = 0
            for c in row_el.findall("main:c", NS):
                ref = c.attrib.get("r", "A1")
                ci = col_to_idx(ref)
                max_c = max(max_c, ci)
                t_attr = c.attrib.get("t", "")
                val = ""
                if t_attr == "s":
                    v_el = c.find("main:v", NS)
                    if v_el is not None and v_el.text is not None:
                        val = shared_strings[int(v_el.text)]
                elif t_attr == "inlineStr":
                    val = "".join(t.text or "" for t in c.findall(".//main:t", NS))
                else:
                    v_el = c.find("main:v", NS)
                    if v_el is not None and v_el.text is not None:
                        val = v_el.text
                cells[ci] = val
            rows.append([cells.get(i, "") for i in range(max_c + 1)])
    return rows


def clean_org(raw_org: str) -> str:
    first = raw_org.split("|")[0].strip()
    # 괄호 안 주소 제거 예: "삼성전자주식회사(경기도 수원시...)" -> "삼성전자주식회사"
    first = re.sub(r"\([^)]*\)$", "", first).strip()
    return first or "KIPRIS 출원인"


def extract_keywords(title: str, abstract: str, max_k: int = 6) -> list[str]:
    text = re.sub(r"[^가-힣a-zA-Z0-9\s]", " ", f"{title} {title} {abstract}")
    tokens = [
        t for t in text.split()
        if len(t) >= 2 and t not in STOPWORDS and not t.isdigit()
    ]
    counts = Counter(tokens)
    return [w for w, _ in counts.most_common(max_k)]


def map_domain(cpc_raw: str) -> str:
    first_code = cpc_raw.split("|")[0].strip()
    letter = first_code[:1].upper() if first_code else "G"
    return CPC_DOMAIN_MAP.get(letter, "컴퓨터·AI/계측")


def main():
    rows = read_xlsx_rows(XLSX_PATH)
    header_idx = None
    for i, r in enumerate(rows):
        if "발명의명칭" in r and "요약" in r:
            header_idx = i
            break
    if header_idx is None:
        raise RuntimeError("Could not find KIPRIS header row in xlsx")

    headers = [h.strip() for h in rows[header_idx]]
    data_rows = rows[header_idx + 1 :]
    print(f"Found header at row {header_idx + 1}: {headers}")

    # Clean CSV 백업 저장
    csv_out = DATA_DIR / "kipris_2025_500.csv"
    with open(csv_out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in data_rows:
            if len(r) >= len(headers) and any(x.strip() for x in r):
                w.writerow(r[: len(headers)])

    prior_art = []
    train_rows = []
    seen_train = set()

    for r in data_rows:
        if len(r) < len(headers):
            continue
        rec = dict(zip(headers, r))
        title = re.sub(r"\s+", " ", rec.get("발명의명칭", "")).strip()
        cpc = re.sub(r"\s+", " ", rec.get("CPC분류", "")).strip()
        app_no = re.sub(r"\s+", "", rec.get("출원번호", "")).strip()
        app_date = rec.get("출원일자", "").strip()
        reg_date = rec.get("등록일자", "").strip()
        org = clean_org(rec.get("출원인", ""))
        abstract = re.sub(r"\s+", " ", rec.get("요약", "")).strip()

        if not title or not abstract:
            continue

        domain = map_domain(cpc)
        year_str = (reg_date or app_date)[:4]
        year = int(year_str) if year_str.isdigit() else 2025
        short_summary = abstract if len(abstract) <= 320 else abstract[:317].rstrip() + "..."
        cpc_main = cpc.split("|")[0].strip() if cpc else ""
        keywords = extract_keywords(title, abstract)

        prior_art.append(
            {
                "id": f"KR-{app_no}" if app_no else f"KR-2025-{len(prior_art)+1:04d}",
                "title": title,
                "domain": domain,
                "cpc": cpc_main,
                "org": org,
                "year": year,
                "summary": short_summary,
                "keywords": keywords,
                "source": "KIPRIS 2025 등록공보",
            }
        )

        # 학습 문장 구축: 특허 제목 + 요약 문장(최대 2문장)
        candidates = [title]
        sents = re.findall(r"[^.!?]+다\.", abstract)
        for s in sents[:2]:
            s_clean = s.strip()
            if 20 <= len(s_clean) <= 240:
                candidates.append(s_clean)
        if len(candidates) == 1 and len(abstract) >= 20:
            candidates.append(abstract[:200])

        for cand in candidates:
            key = (domain, cand)
            if key not in seen_train:
                seen_train.add(key)
                train_rows.append((domain, cand))

    random.seed(42)
    random.shuffle(train_rows)

    prior_art_path = DATA_DIR / "prior_art.json"
    with open(prior_art_path, "w", encoding="utf-8") as f:
        json.dump(prior_art, f, ensure_ascii=False, indent=2)

    train_csv_path = DATA_DIR / "train_ideas.csv"
    with open(train_csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "text"])
        w.writerows(train_rows)

    print(f"Saved {len(prior_art)} REAL KIPRIS patents to {prior_art_path}")
    print("Prior-art domain distribution:", dict(Counter(p["domain"] for p in prior_art)))
    print(f"Saved {len(train_rows)} REAL training sentences to {train_csv_path}")
    print("Training sentence distribution:", dict(Counter(d for d, _ in train_rows)))


if __name__ == "__main__":
    main()
