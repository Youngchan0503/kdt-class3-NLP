"""Fetch real Korean patents from KIPRISPlus Open API and expand prior_art.json & train_ideas.csv."""

import csv
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ENV_PATH = BASE_DIR / ".env"

# 5대 기술 분야별 KIPRIS 검색 키워드 (총 15회 호출 -> 최대 ~600~750건 실제 특허 수집)
DOMAIN_QUERIES = {
    "AI/소프트웨어": [
        "인공지능 자연어처리",
        "딥러닝 객체 탐지",
        "추천 시스템 소프트웨어",
    ],
    "바이오/헬스케어": [
        "헬스케어 생체신호",
        "의료영상 진단 인공지능",
        "환자 낙상 감지",
    ],
    "친환경/에너지": [
        "태양광 에너지저장장치",
        "탄소배출 친환경",
        "재활용 폐기물 선별",
    ],
    "핀테크/보안": [
        "금융 이상거래 탐지",
        "블록체인 본인인증",
        "피싱 악성코드 탐지",
    ],
    "로봇/모빌리티": [
        "자율주행 라이다",
        "물류 이동 로봇",
        "드론 시설물 점검",
    ],
}

API_URL = "http://plus.kipris.or.kr/kipo-api/kipi/patUtiModInfoSearchSevice/getWordSearch"

STOPWORDS = {
    "본", "발명은", "발명에", "따른", "관한", "것으로서", "위한", "대한", "통해",
    "포함하는", "단계", "장치", "방법", "시스템", "및", "수", "있는", "있으며",
    "하는", "되는", "하여", "이용하여", "기반", "제공하는", "특징으로", "한다",
}


def load_api_key() -> str:
    if os.environ.get("KIPRIS_API_KEY"):
        return os.environ["KIPRIS_API_KEY"].strip()
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            if line.startswith("KIPRIS_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("KIPRIS_API_KEY not found in environment or .env")


def clean_abstract(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_keywords(title: str, abstract: str, max_k: int = 6) -> list[str]:
    text = re.sub(r"[^가-힣a-zA-Z0-9\s]", " ", f"{title} {abstract}")
    tokens = [t for t in text.split() if len(t) >= 2 and t not in STOPWORDS]
    counts = Counter(tokens)
    return [w for w, _ in counts.most_common(max_k)]


def fetch_kipris_query(api_key: str, word: str, num_rows: int = 50, page_no: int = 1) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "word": word,
            "year": "0",
            "numOfRows": str(num_rows),
            "pageNo": str(page_no),
            "ServiceKey": api_key,
        }
    )
    url = f"{API_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    result_code = root.findtext(".//resultCode")
    result_msg = root.findtext(".//resultMsg")
    if result_code and result_code not in ("00", "0", ""):
        print(f"  [WARN] word='{word}' code={result_code} msg={result_msg}")
        return []

    items = []
    for item in root.findall(".//item"):
        app_no = (item.findtext("applicationNumber") or "").strip()
        title = clean_abstract(item.findtext("inventionTitle") or "")
        abstract = clean_abstract(item.findtext("astrtCont") or "")
        applicant = clean_abstract(item.findtext("applicantName") or "특허출원인")
        app_date = (item.findtext("applicationDate") or "").strip()
        ipc = (item.findtext("ipcNumber") or "").strip()

        if not title or len(abstract) < 30:
            continue

        year = int(app_date[:4]) if len(app_date) >= 4 and app_date[:4].isdigit() else 2024
        # 초록이 너무 길면 대시보드 가독성을 위해 앞 280자 내외로 깔끔히 정리
        short_summary = abstract if len(abstract) <= 300 else abstract[:297].rstrip() + "..."
        items.append(
            {
                "id": f"KR-{app_no}" if app_no else f"KR-{year}-{abs(hash(title)) % 100000:05d}",
                "title": title,
                "org": applicant.split("|")[0].strip() or "KIPRIS 등록출원",
                "year": year,
                "ipc": ipc,
                "summary": short_summary,
                "full_abstract": abstract,
                "keywords": extract_keywords(title, abstract),
                "source": "KIPRISPlus",
            }
        )
    return items


def main():
    api_key = load_api_key()

    # 기존 시드 선행기술 75건 유지 (일상어 아이디어 매칭 보강용)
    prior_art_path = DATA_DIR / "prior_art.json"
    existing_docs = []
    if prior_art_path.exists():
        with open(prior_art_path, "r", encoding="utf-8") as f:
            for d in json.load(f):
                if d.get("source") != "KIPRISPlus":
                    existing_docs.append(d)

    seen_ids = {d["id"] for d in existing_docs}
    seen_titles = {d["title"] for d in existing_docs}

    fetched_docs = []
    total_calls = 0

    for domain, queries in DOMAIN_QUERIES.items():
        dom_added = 0
        for q in queries:
            total_calls += 1
            try:
                rows = fetch_kipris_query(api_key, q, num_rows=45, page_no=1)
            except Exception as e:
                print(f"[ERROR] query='{q}': {e}")
                continue
            for r in rows:
                if r["id"] in seen_ids or r["title"] in seen_titles:
                    continue
                seen_ids.add(r["id"])
                seen_titles.add(r["title"])
                r["domain"] = domain
                fetched_docs.append(r)
                dom_added += 1
            print(f"[{domain}] '{q}' -> fetched {len(rows)} (domain total added: {dom_added})")
            time.sleep(0.25)

    if not fetched_docs:
        print("No new patents fetched from KIPRISPlus. Keeping existing dataset unchanged.")
        return

    # prior_art.json 저장 (full_abstract는 용량 절약 위해 제외)
    merged_prior_art = []
    for d in fetched_docs:
        merged_prior_art.append(
            {
                "id": d["id"],
                "title": d["title"],
                "domain": d["domain"],
                "org": d["org"],
                "year": d["year"],
                "summary": d["summary"],
                "keywords": d["keywords"],
                "source": "KIPRISPlus",
            }
        )
    merged_prior_art.extend(existing_docs)

    with open(prior_art_path, "w", encoding="utf-8") as f:
        json.dump(merged_prior_art, f, ensure_ascii=False, indent=2)

    print(f"\nTotal API calls: {total_calls}")
    print(f"Newly fetched KIPRIS patents: {len(fetched_docs)}")
    print(f"Total prior_art.json records: {len(merged_prior_art)}")
    print("Domain distribution:", dict(Counter(d["domain"] for d in merged_prior_art)))

    # train_ideas.csv 확장: 기존 일상어 학습문장 + 실제 KIPRIS 특허 제목/초록 첫 문장
    train_csv_path = DATA_DIR / "train_ideas.csv"
    train_rows = []
    if train_csv_path.exists():
        with open(train_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                train_rows.append((row["domain"].strip(), row["text"].strip()))

    seen_train = set(train_rows)
    for d in fetched_docs:
        dom = d["domain"]
        # 제목 + 초록 앞 180자
        for candidate in [d["title"], d["summary"][:180]]:
            c = candidate.strip()
            if len(c) >= 12 and (dom, c) not in seen_train:
                seen_train.add((dom, c))
                train_rows.append((dom, c))

    random.seed(42)
    random.shuffle(train_rows)

    with open(train_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["domain", "text"])
        writer.writerows(train_rows)

    print(f"Updated train_ideas.csv: {len(train_rows)} sentences")
    print("Train distribution:", dict(Counter(dom for dom, _ in train_rows)))


if __name__ == "__main__":
    main()
