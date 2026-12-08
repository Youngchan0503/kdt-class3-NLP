# 선행기술 · 사업 중복도 탐색 AI 대시보드

창업자·기획자·R&D 연구자가 아이디어 한 줄을 입력하면 **5대 기술 분야 다중분류**, **Attention 핵심 기술어 추출**, **하이브리드 선행기술 유사도 검색 및 차별화 포인트 분석**을 1초 만에 제공하는 NLP 의사결정 대시보드입니다.

## 프로젝트 구조
- `scripts/build_prior_art_data.py`: 5대 기술 분야 선행기술 DB(75건) 및 분류 학습 코퍼스(400문장) 생성
- `data/prior_art.json`, `data/train_ideas.csv`: 선행기술 DB 및 학습 데이터
- `train_and_eval.py`: `TF-IDF + LogReg` vs `BiGRU + BahdanauAttention` 학습/평가 및 PPT 차트 4종 생성
- `models/`: 학습된 `bigru_attention.keras`, `tokenizer.json`, `label_map.json`, `metrics.json`
- `outputs/`: PPT용 그래프 4종 (`model_comparison.png`, `confusion_matrix.png`, `attention_example.png`, `domain_distribution.png`)
- `backend/main.py`: FastAPI 추론·검색 API + 대시보드 서빙
- `frontend/index.html`: 인터랙티브 웹 대시보드

## 적용 NLP 기술 (수업 내용 연결)
1. **다중분류**: `BiGRU + BahdanauAttention` vs `TF-IDF(Char N-gram) + LogisticRegression`
2. **분류 + 추출**: `BahdanauAttention` 가중치 기반 핵심 기술 단서 하이라이트
3. **검색추천**: `TF-IDF 코사인 유사도(65%)` + `BiGRU 문장 임베딩 코사인 유사도(35%)` 하이브리드 유사도 검색 + 차별화 키워드 추출

## 실행 방법
```powershell
# 1. 모델 학습 및 PPT 차트 생성
c:\Project\AI_Source\NLP\.venv\Scripts\python.exe c:\Project\AI_Source\NLP\선행기술탐색\train_and_eval.py

# 2. 대시보드 서버 실행 (브라우저에서 http://127.0.0.1:8000 접속)
c:\Project\AI_Source\NLP\.venv\Scripts\python.exe -m uvicorn main:app --app-dir c:\Project\AI_Source\NLP\선행기술탐색\backend --host 127.0.0.1 --port 8000
```
