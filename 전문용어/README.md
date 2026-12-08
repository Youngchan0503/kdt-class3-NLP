# 경제 뉴스 전문용어 해설기 (Chrome Extension + NLP 모델)

웹에서 경제/금융 기사를 읽을 때 등장하는 전문용어를 탐지하고, **BiGRU + Attention**으로 기사 분야와 핵심 단서를 파악한 뒤 **TF-IDF 코사인 유사도**로 문맥에 맞는 쉬운 해설을 보여주는 NLP 프로젝트입니다.

## 폴더 구조

```text
전문용어/
├─ backend/
│  ├─ main.py                 # FastAPI AI 추론 서버 (BiGRU+Attention + TF-IDF)
│  └─ requirements.txt        # 필요한 추가 패키지 (fastapi, uvicorn 등)
├─ data/
│  ├─ econ_terms.json         # 경제/금융 전문용어 사전 (30개 용어, 4개 분야)
│  └─ econ_sentences.csv      # 분야 분류 학습/평가용 문장 데이터 (120문장)
├─ models/
│  ├─ bigru_attention.keras   # 학습된 BiGRU + BahdanauAttention 모델
│  ├─ tokenizer.json          # 단어 토크나이저
│  └─ label_map.json          # 분야 라벨 매핑
├─ outputs/                   # PPT 삽입용 시각화 그래프
│  ├─ model_comparison.png    # TF-IDF vs BiGRU+Attention 정확도 비교
│  ├─ confusion_matrix.png    # BiGRU+Attention 혼동 행렬
│  └─ attention_example.png   # Attention 핵심 단서 단어 시각화
├─ extension/                 # 크롬 확장프로그램 (Manifest V3)
│  ├─ manifest.json
│  ├─ popup.html / popup.js
│  ├─ content.js
│  └─ style.css
└─ train_and_eval.py          # 모델 학습, 평가, 그래프 생성 스크립트
```

## 실험 결과 요약 (PPT 참고용)

- **데이터**: 경제/금융 뉴스 문장 120건 (4개 분야 각 30건 — `통화정책`, `거시경제`, `증권/투자`, `채권/외환`, 8:2 분할)
- **모델 1 (`TF-IDF + LogisticRegression`)**: 테스트 정확도 **75.0%**
- **모델 2 (`BiGRU + BahdanauAttention`)**: 테스트 정확도 **62.5%**
  - 소규모 데이터(96건 학습)에서는 희소 표현(`TF-IDF`)이 강점을 보였으나, `BiGRU + Attention`은 문장 내 핵심 단서 단어(`국채와`, `회사채` 등)에 가중치를 부여해 **판단 근거를 시각화·설명**할 수 있는 장점이 있음.

## 실행 방법

### 1) 모델 재학습 및 PPT 그래프 생성 (선택 — 이미 생성 완료됨)
```powershell
c:\Project\AI_Source\NLP\.venv\Scripts\python.exe c:\Project\AI_Source\NLP\전문용어\train_and_eval.py
```

### 2) FastAPI 백엔드 실행
`NLP\.venv`에 `fastapi`, `uvicorn`이 없다면 먼저 설치한 뒤 서버를 실행합니다.
```powershell
c:\Project\AI_Source\NLP\.venv\Scripts\pip.exe install fastapi uvicorn
cd c:\Project\AI_Source\NLP\전문용어\backend
c:\Project\AI_Source\NLP\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

### 3) 크롬 확장프로그램 등록 & 테스트
1. 크롬에서 `chrome://extensions` 이동 → **개발자 모드** 켜기
2. **압축해제된 확장 프로그램을 로드합니다** 클릭 → `c:\Project\AI_Source\NLP\전문용어\extension` 선택
3. 경제 뉴스 기사 페이지에서 확장프로그램 아이콘 클릭 → **현재 페이지 용어 분석** 클릭
