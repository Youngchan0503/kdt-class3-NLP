# 선행기술 · 사업 중복도 탐색 AI 프로젝트 계획표

## 1. 프로젝트 목표
- **비즈니스/사회 문제**: 창업자·기획자·연구자가 아이디어 사전검토 단계에서 수천 건의 선행기술·특허 문서를 일일이 읽어야 하는 탐색 비용을 1초로 단축하고, 중복 위험도와 차별화 포인트를 즉시 진단
- **핵심 NLP 태스크**: `다중분류` + `분류/추출(Attention)` + `검색추천(하이브리드 코사인 유사도)`

---

## 2. 단계별 실행 로드맵

### Phase 1. 프로토타입 MVP 구축 (완료)
- [x] 5대 기술 분야(`AI/소프트웨어`, `바이오/헬스케어`, `친환경/에너지`, `핀테크/보안`, `로봇/모빌리티`) 선행기술 DB 75건 및 학습 코퍼스 400문장 구축 (`data/prior_art.json`, `data/train_ideas.csv`)
- [x] 베이스라인(`TF-IDF + LogisticRegression`) 및 딥러닝(`BiGRU + BahdanauAttention`) 학습 및 평가
- [x] FastAPI 백엔드 + 인터랙티브 웹 대시보드 구현 (`http://127.0.0.1:8000`)
- [x] PPT용 핵심 시각화 그래프 4종 자동 생성 (`outputs/*.png`)

### Phase 2. 1번 실험 — Transformer Encoder 추가 비교 분석 (완료)
- [x] `train_and_eval.py`에 Keras `Transformer Encoder (MultiHeadAttention + LayerNorm + FFN)` 3번째 분류 모델 추가
- [x] 3종 모델 성능 비교 실험 (`TF-IDF` 97.5% vs `BiGRU + Attention` 85.0% vs `Transformer Encoder` 86.25%)
- [x] 소규모 데이터(400문장)에서 모델별 특성 분석 (Char N-gram TF-IDF의 소규모 강점 vs 딥러닝 문맥/어텐션 표현력)
- [x] 대시보드 `모델 성능 및 DB 리포트` 탭 및 `outputs/model_comparison.png` 3종 비교 차트 갱신

### Phase 3. 실서비스 고도화 계획 (향후 확장 / PPT 발표용)
- [ ] **사전학습 한국어 특허 BERT/SBERT 도입**: `KIPI-ai/KorPatElectra`, `sttempler/KORPatent-BGE`, `KR-SBERT` 등을 적용해 동의어·문맥 유사도(`어르신 ↔ 고령자`, `쓰러짐 ↔ 낙상`) 정밀도 향상
- [ ] **실시간 데이터 파이프라인**: KIPRIS Plus 오픈API 및 공공 R&D 데이터 포털에서 신규 특허 요약을 주간/월간 배치로 수집하여 벡터 인덱스만 증분 업데이트
- [ ] **차별화 전략 자동 생성(선택)**: Top-3 선행기술과 내 아이디어의 차이를 바탕으로 특허 청구항/사업계획서 차별화 문구 초안 생성

---

## 3. PPT 발표 흐름 체크리스트
1. **문제 정의**: 기존 키워드 검색의 한계 & 선행기술 검토 시간 비용
2. **시스템 아키텍처**: 입력 문장 → `BiGRU + Attention`(분야 분류 & 핵심어 추출) + `하이브리드 유사도`(TF-IDF + 문장 임베딩) → 대시보드
3. **실험 결과 비교**: `TF-IDF` vs `BiGRU + Attention` vs `Transformer Encoder` (`model_comparison.png`, `confusion_matrix.png`, `attention_example.png`)
4. **라이브 시연**: 웹 대시보드 (`http://127.0.0.1:8000`) 실시간 아이디어 입력 및 차별화 포인트 확인
5. **한계점 및 고도화**: 소규모 From-scratch Transformer 한계 → 사전학습 특허 BERT(`KorPatElectra`) + KIPRIS API 연동 로드맵
