"""Generate a clean, executive 10-slide 16:9 PowerPoint deck for the Prior-Art AI project."""

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
PPT_PATH = BASE_DIR / "선행기술_중복도탐색_AI_발표자료.pptx"

FONT_NAME = "Malgun Gothic"

NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
BLUE_LIGHT = RGBColor(0xEF, 0xF6, 0xFF)
SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
SLATE_MUTED = RGBColor(0x64, 0x74, 0x8B)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x05, 0x96, 0x69)
GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
RED = RGBColor(0xDC, 0x26, 0x26)
RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
PURPLE = RGBColor(0x7C, 0x3A, 0xED)


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, section_tag: str, title: str, page_num: int):
    set_bg(slide, WHITE)
    # Top thin accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    # Section pill
    tb_tag = slide.shapes.add_textbox(Inches(0.65), Inches(0.28), Inches(4.5), Inches(0.32))
    p = tb_tag.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = section_tag.upper()
    r.font.name = FONT_NAME
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = BLUE

    # Slide title
    tb_title = slide.shapes.add_textbox(Inches(0.65), Inches(0.56), Inches(11.5), Inches(0.55))
    p = tb_title.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_NAME
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = NAVY

    # Subtle divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.18), Inches(12.03), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Footer
    tb_foot = slide.shapes.add_textbox(Inches(0.65), Inches(7.08), Inches(9.0), Inches(0.3))
    pf = tb_foot.text_frame.paragraphs[0]
    rf = pf.add_run()
    rf.text = "선행기술 · 사업 중복도 탐색 AI 대시보드  |  KIPRIS 2025 실제 등록특허 기반 NLP 프로젝트"
    rf.font.name = FONT_NAME
    rf.font.size = Pt(9.5)
    rf.font.color.rgb = SLATE_MUTED

    tb_pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.08), Inches(0.9), Inches(0.3))
    pp = tb_pg.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    rp = pp.add_run()
    rp.text = f"{page_num} / 10"
    rp.font.name = FONT_NAME
    rp.font.size = Pt(9.5)
    rp.font.bold = True
    rp.font.color.rgb = SLATE_MUTED


def add_card(slide, left, top, width, height, fill_color=BG_LIGHT, border_color=BORDER):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1)
    return shape


def add_bullets(slide, left, top, width, height, items, font_size=13.5, color=SLATE_DARK, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = f"▪ {lead}: "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_NAME
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = f"▪ {item}"
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.color.rgb = color
    return tb


def add_label(slide, left, top, width, height, text, size=14, bold=True, color=NAVY, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_NAME
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def style_cell(cell, text, size=12, bold=False, color=SLATE_DARK, bg=None, align=PP_ALIGN.LEFT):
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if bg:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_NAME
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: 표지
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_bg(s1, NAVY)

    # Left vertical accent stripe
    stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.75), Inches(0.1), Inches(3.85))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = BLUE
    stripe.line.fill.background()

    add_label(s1, 1.15, 1.75, 10.5, 0.4, "NLP CAPSTONE PROJECT  |  KIPRIS 2025 REAL PATENT DATA", size=13, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))
    add_label(s1, 1.15, 2.3, 11.2, 1.3, "선행기술 · 사업 중복도 탐색\nAI 의사결정 대시보드", size=40, bold=True, color=WHITE)
    add_label(s1, 1.15, 3.95, 10.5, 0.7, "문장 단위 다중분류 · Attention 핵심 기술어 추출 · 하이브리드 의미 유사도 검색", size=17, bold=False, color=RGBColor(0xCB, 0xD5, 0xE1))

    # 3 Bottom highlight pills
    pills = [
        ("실제 데이터", "KIPRIS 2025 등록특허 500건\n(CPC 6대 분야 · 1,099문장)"),
        ("3종 모델 비교", "TF-IDF (77.3%) · BiGRU+Attn (57.7%)\nTransformer Encoder (63.6%)"),
        ("실시간 데모", "FastAPI + 웹 대시보드\n중복 위험도 & 차별화 포인트 제시"),
    ]
    for idx, (k, v) in enumerate(pills):
        x = 1.15 + idx * 3.8
        card = add_card(s1, x, 5.15, 3.55, 1.3, fill_color=RGBColor(0x1E, 0x29, 0x3B), border_color=RGBColor(0x33, 0x41, 0x55))
        add_label(s1, x + 0.22, 5.28, 3.1, 0.35, k, size=12, bold=True, color=RGBColor(0x60, 0xA5, 0xFA))
        add_label(s1, x + 0.22, 5.65, 3.1, 0.7, v, size=12, bold=False, color=WHITE)

    # =========================================================================
    # SLIDE 2: 문제 정의 & 기획 의도
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "01. Problem & Goal", "문제 정의: 창업·R&D 사전검토의 탐색 비용 문제", 2)

    # Left: Problem
    add_card(s2, 0.65, 1.48, 5.8, 5.2, fill_color=RED_BG, border_color=RGBColor(0xFE, 0xCA, 0xCA))
    add_label(s2, 0.95, 1.72, 5.2, 0.4, "기존 선행기술 조사의 한계 (AS-IS)", size=17, bold=True, color=RED)
    add_bullets(s2, 0.95, 2.3, 5.2, 4.1, [
        ("방대한 특허 탐색 비용", "2025년 국내 등록특허만 157,489건 — 기획자가 일일이 검색·열람하기 어려움"),
        ("단순 키워드 검색의 한계", "전문 용어·CPC 분류를 모르면 일상어 아이디어로 유사 특허를 놓치기 쉬움"),
        ("차별화 전략 부재", "단순 목록 나열만 제공해 '어디가 겹치고 무엇을 차별화할지' 판단이 어려움"),
    ], font_size=14, space_after=16)

    # Right: Solution
    add_card(s2, 6.85, 1.48, 5.83, 5.2, fill_color=BLUE_LIGHT, border_color=RGBColor(0xBF, 0xDB, 0xFE))
    add_label(s2, 7.15, 1.72, 5.2, 0.4, "NLP 기반 AI 사전진단 도구 (TO-BE)", size=17, bold=True, color=BLUE)
    add_bullets(s2, 7.15, 2.3, 5.2, 4.1, [
        ("다중분류 (CPC 6대 분야)", "아이디어 한 줄만 입력하면 문맥을 읽어 해당하는 공식 기술 분야를 자동 예측"),
        ("분류 + 추출 (Attention)", "AI가 어떤 기술어에 집중해 판단했는지 형광펜 히트맵으로 근거 제시"),
        ("검색추천 & 차별화 힌트", "TF-IDF + BiGRU 임베딩 하이브리드 검색으로 Top-5 유사 특허와 차별화 키워드 도출"),
    ], font_size=14, space_after=16)

    # =========================================================================
    # SLIDE 3: 데이터셋 구축 (KIPRIS 2025 실제 특허)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "02. Dataset", "데이터 구축: 특허청 KIPRIS 2025 실제 등록특허 500건", 3)

    add_card(s3, 0.65, 1.48, 5.35, 5.25, fill_color=BG_LIGHT)
    add_label(s3, 0.9, 1.7, 4.8, 0.4, "데이터 출처 및 전처리 파이프라인", size=16, bold=True, color=NAVY)
    add_bullets(s3, 0.9, 2.22, 4.9, 4.3, [
        ("공식 출처", "특허청 KIPRIS 2025년 국내 등록공보 (GD=[20250101~20251231])"),
        ("수집 항목", "발명의명칭, CPC분류, 출원번호, 출원인, 등록일자, 국문 요약(초록)"),
        ("공식 라벨 매핑", "WIPO 국제특허분류(CPC A~H)를 6대 핵심 기술 분야로 정제"),
        ("학습 코퍼스 구축", "특허 제목 + 요약 핵심 문장 추출 → 총 1,099문장 (학습 879 / 테스트 220)"),
        ("대표 출원인 포함", "삼성전자, 현대차, LG에너지솔루션, 한국에너지기술연구원 등 실제 기업·기관"),
    ], font_size=13, space_after=12)

    # Right: Domain Distribution Chart
    add_card(s3, 6.25, 1.48, 6.43, 5.25, fill_color=WHITE)
    add_label(s3, 6.5, 1.65, 5.9, 0.35, "CPC 공식 6대 기술 분야별 등록특허 분포 (총 500건)", size=14, bold=True, color=NAVY)
    s3.shapes.add_picture(str(OUTPUTS_DIR / "domain_distribution.png"), Inches(6.4), Inches(2.1), width=Inches(6.1))

    # =========================================================================
    # SLIDE 4: 전체 시스템 아키텍처
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "03. Architecture", "시스템 아키텍처: 문장 입력 → 3대 NLP 파이프라인 → 대시보드", 4)

    # 4 horizontal flow boxes
    steps = [
        ("STEP 1. 입력 & 전처리", BLUE, "사용자 아이디어 한 줄 입력\n정규화 · 토큰화 · 패딩\nOOV(어휘 외 단어) 비율 산출"),
        ("STEP 2. 다중분류 + 추출", PURPLE, "BiGRU + BahdanauAttention\n+ Char N-gram TF-IDF 앙상블\nCPC 6대 분야 예측 & 단서 추출"),
        ("STEP 3. 하이브리드 검색", GREEN, "TF-IDF (Char 2~4gram)\n+ Mean-Centered BiGRU 임베딩\n500건 DB 코사인 유사도 랭킹"),
        ("STEP 4. 의사결정 대시보드", NAVY, "중복 위험도 3단계 진단\nAttention 히트맵 시각화\n겹치는/차별화 키워드 제시"),
    ]
    for i, (stitle, col, desc) in enumerate(steps):
        x = 0.65 + i * 3.08
        add_card(s4, x, 1.6, 2.8, 3.0, fill_color=WHITE, border_color=col)
        hdr = s4.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.6), Inches(2.8), Inches(0.55))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = col
        hdr.line.fill.background()
        add_label(s4, x + 0.1, 1.72, 2.6, 0.35, stitle, size=12.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_label(s4, x + 0.16, 2.35, 2.48, 2.0, desc, size=12, bold=False, color=SLATE_DARK, align=PP_ALIGN.CENTER)
        if i < 3:
            add_label(s4, x + 2.8, 2.8, 0.28, 0.4, "→", size=20, bold=True, color=SLATE_MUTED, align=PP_ALIGN.CENTER)

    # Bottom tech stack bar
    add_card(s4, 0.65, 4.95, 12.03, 1.8, fill_color=BG_LIGHT)
    add_label(s4, 0.9, 5.12, 11.5, 0.35, "수업 핵심 NLP 기술과의 직접 연결", size=14.5, bold=True, color=NAVY)
    add_bullets(s4, 0.9, 5.52, 11.5, 1.15, [
        ("전처리 & TF-IDF", "한국어 조사·복합명사에 강한 Char N-gram(2~4) + Sublinear TF 적용"),
        ("RNN(BiGRU) + Attention & Transformer", "BahdanauAttention으로 핵심 기술어 가중치 추출 + MultiHeadAttention 모델 비교 실험"),
        ("임베딩 + 코사인 유사도", "BiGRU 문장 컨텍스트 벡터에 Mean-Centering을 적용해 의미 유사도 검색 구현"),
    ], font_size=12.5, space_after=5)

    # =========================================================================
    # SLIDE 5: 3종 NLP 모델 성능 비교
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "04. Model Evaluation", "3종 NLP 모델 성능 비교 실험 (KIPRIS 테스트 220문장)", 5)

    # Left: Chart
    add_card(s5, 0.65, 1.48, 6.7, 5.25, fill_color=WHITE)
    s5.shapes.add_picture(str(OUTPUTS_DIR / "model_comparison.png"), Inches(0.8), Inches(1.78), width=Inches(6.4))

    # Right: Table + Key Insights
    tbl_shape = s5.shapes.add_table(4, 3, Inches(7.6), Inches(1.55), Inches(5.08), Inches(2.15))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(2.38)
    tbl.columns[1].width = Inches(1.05)
    tbl.columns[2].width = Inches(1.65)
    headers = ["모델", "정확도", "핵심 강점"]
    for c, h in enumerate(headers):
        style_cell(tbl.cell(0, c), h, size=11.5, bold=True, color=WHITE, bg=NAVY, align=PP_ALIGN.CENTER)

    rows_data = [
        ("TF-IDF + LogReg", "77.3%", "소규모·조사 강건"),
        ("BiGRU + Attention", "57.7%", "단어 근거 시각화"),
        ("Transformer Encoder", "63.6%", "긴 문장 전역 문맥"),
    ]
    for r_idx, (m, acc, note) in enumerate(rows_data, 1):
        bg = BLUE_LIGHT if r_idx == 1 else WHITE
        style_cell(tbl.cell(r_idx, 0), m, size=11.5, bold=True, bg=bg)
        style_cell(tbl.cell(r_idx, 1), acc, size=12, bold=True, color=BLUE, bg=bg, align=PP_ALIGN.CENTER)
        style_cell(tbl.cell(r_idx, 2), note, size=11, bg=bg, align=PP_ALIGN.CENTER)

    add_card(s5, 7.6, 3.92, 5.08, 2.8, fill_color=BG_LIGHT)
    add_label(s5, 7.82, 4.08, 4.6, 0.35, "실험 인사이트", size=14, bold=True, color=NAVY)
    add_bullets(s5, 7.82, 4.48, 4.65, 2.15, [
        ("Transformer > BiGRU (+5.9%p)", "긴 특허 초록에서 MultiHeadAttention이 BiGRU보다 문맥 파악에 유리"),
        ("소규모 데이터와 TF-IDF", "1,000문장 규모에서는 Char N-gram TF-IDF가 OOV에 강해 최고 정확도"),
        ("실전 앙상블 설계", "TF-IDF의 정확도 + BiGRU의 Attention 설명력을 결합해 서비스에 적용"),
    ], font_size=12, space_after=8)

    # =========================================================================
    # SLIDE 6: 혼동 행렬 & Attention 시각화
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "05. Deep Learning Analysis", "딥러닝 상세 분석: 혼동 행렬 & Attention 핵심 단서 추출", 6)

    add_card(s6, 0.65, 1.48, 5.75, 5.28, fill_color=WHITE)
    add_label(s6, 0.88, 1.62, 5.3, 0.35, "BiGRU + Attention 혼동 행렬 (6대 CPC 분야)", size=13.5, bold=True, color=NAVY)
    s6.shapes.add_picture(str(OUTPUTS_DIR / "confusion_matrix.png"), Inches(0.92), Inches(2.02), height=Inches(4.55))

    add_card(s6, 6.6, 1.48, 6.08, 5.28, fill_color=WHITE)
    add_label(s6, 6.82, 1.62, 5.6, 0.35, "예시 아이디어 Attention 가중치 집중도", size=13.5, bold=True, color=NAVY)
    s6.shapes.add_picture(str(OUTPUTS_DIR / "attention_example.png"), Inches(6.75), Inches(2.15), width=Inches(5.78))
    add_label(
        s6, 6.82, 5.55, 5.65, 1.05,
        "▪ 입력: \"인공지능 알고리즘 기반 당뇨병 발병 예측 모델 학습 및 건강 검진 데이터 분석 장치\"\n▪ 결과: 컴퓨터·AI/계측 (실제 KIPRIS CPC G16H와 일치) | Top-3 단서: 예측(0.175), 당뇨병(0.159), 발병(0.152)",
        size=11.5, bold=False, color=SLATE_DARK
    )

    # =========================================================================
    # SLIDE 7: 위험도 판정 기준의 통계적 근거
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "06. Threshold Calibration", "중복 위험도 임계값 설계: KIPRIS 500건 실증 분포 기반", 7)

    # Top stat cards (4 stats)
    stats = [
        ("분석 대상 쌍", "124,750쌍", "500건 특허 전체 조합", NAVY),
        ("전체 쌍 평균 유사도", "2.79%", "무관한 특허 간 기본 배경값", SLATE_DARK),
        ("상위 1% 경계 (p99)", "10.68%", "무관한 쌍의 99%가 10.7% 미만", BLUE),
        ("제목→최근접 타특허 평균", "22.10%", "상위 25%(p75) = 27.64%", PURPLE),
    ]
    for i, (lbl, val, sub, col) in enumerate(stats):
        x = 0.65 + i * 3.08
        add_card(s7, x, 1.5, 2.85, 1.55, fill_color=BG_LIGHT)
        add_label(s7, x + 0.18, 1.64, 2.5, 0.3, lbl, size=11.5, bold=True, color=SLATE_MUTED)
        add_label(s7, x + 0.18, 1.98, 2.5, 0.5, val, size=24, bold=True, color=col)
        add_label(s7, x + 0.18, 2.58, 2.5, 0.35, sub, size=10.5, bold=False, color=SLATE_MUTED)

    # Risk 3-tier table
    tbl2_shape = s7.shapes.add_table(4, 4, Inches(0.65), Inches(3.38), Inches(12.03), Inches(2.45))
    t2 = tbl2_shape.table
    t2.columns[0].width = Inches(1.7)
    t2.columns[1].width = Inches(1.8)
    t2.columns[2].width = Inches(4.53)
    t2.columns[3].width = Inches(4.0)
    for c, h in enumerate(["위험도 등급", "유사도 기준", "통계적 근거 (124,750쌍 실증)", "기획자 의사결정 가이드"]):
        style_cell(t2.cell(0, c), h, size=12, bold=True, color=WHITE, bg=NAVY, align=PP_ALIGN.CENTER)

    tiers = [
        ("낮음", "15% 미만", "전체 특허 쌍 99%가 분포하는 배경 구간(p99=10.7%) 인접", "직접 중복 가능성 낮음 · 신규성 우수", GREEN, GREEN_BG),
        ("보통", "15% ~ 25%", "전체 특허 쌍 기준 상위 1% 이내의 유의미한 유사도", "동일 기술군 존재 · 적용 대상/방식 차별화 검토", AMBER, AMBER_BG),
        ("높음", "25% 이상", "짧은 쿼리-긴 초록 비교 상위 25%(27.6%) 근접 강한 신호", "핵심 기술 중복 주의 · 차별화 포인트 보강 필수", RED, RED_BG),
    ]
    for r_idx, (lvl, rng, basis, guide, col, bg) in enumerate(tiers, 1):
        style_cell(t2.cell(r_idx, 0), lvl, size=13, bold=True, color=col, bg=bg, align=PP_ALIGN.CENTER)
        style_cell(t2.cell(r_idx, 1), rng, size=12.5, bold=True, color=NAVY, bg=WHITE, align=PP_ALIGN.CENTER)
        style_cell(t2.cell(r_idx, 2), basis, size=11.5, bg=WHITE)
        style_cell(t2.cell(r_idx, 3), guide, size=11.5, bg=WHITE)

    add_label(s7, 0.65, 6.08, 12.0, 0.65,
              "※ 짧은 아이디어 문장(15~30자)과 긴 특허 초록(200~400자) 간 코사인 유사도는 구조적으로 20~40%가 최상위권이므로, 임의 기준(50%+) 대신 실증 분포 기반으로 설계했습니다.",
              size=11.5, bold=False, color=SLATE_MUTED)

    # =========================================================================
    # SLIDE 8: 핵심 트러블슈팅 (실제 테스트에서 발견하고 해결한 2가지)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header(s8, "07. Troubleshooting", "실전 트러블슈팅: 테스트 중 발견한 2가지 NLP 문제 해결", 8)

    # Issue 1
    add_card(s8, 0.65, 1.5, 12.03, 2.45, fill_color=BG_LIGHT)
    add_label(s8, 0.9, 1.66, 11.5, 0.35, "문제 1. OOV 임베딩 쏠림(Anisotropy)으로 인한 무관 특허 오탐", size=15, bold=True, color=BLUE)
    add_bullets(s8, 0.9, 2.1, 11.5, 1.7, [
        ("증상 (Before)", "일상어 쿼리('반려동물을 대신 산책 시키는 사업') 입력 시, BiGRU <OOV> 벡터가 컨베이어 장치와 임베딩 유사도 92.6%로 오탐 (유사 특허 82건 허수)"),
        ("해결 (Action)", "① 선행기술 임베딩 평균 벡터 제거(Mean-Centering)  ② 쿼리 OOV 비율에 따른 신경망 가중치 동적 보정  ③ 제목·키워드 Sublinear TF-IDF 강화"),
        ("개선 (After)", "오탐 82건 → 1건으로 해소, 실제 관련 특허인 '반려동물 산책용 가방'(25.3%) 및 '반려동물 행동분석 장치'가 Top-1~4로 정확히 복원"),
    ], font_size=12.5, space_after=8)

    # Issue 2
    add_card(s8, 0.65, 4.2, 12.03, 2.45, fill_color=BG_LIGHT)
    add_label(s8, 0.9, 4.36, 11.5, 0.35, "문제 2. 한국어 조사 변형('반려동물을')에 따른 단어 토크나이저 오분류", size=15, bold=True, color=PURPLE)
    add_bullets(s8, 0.9, 4.8, 11.5, 1.7, [
        ("증상 (Before)", "학습 데이터('반려동물', '산책용')와 조사가 달라 단어 단위 BiGRU가 전부 <OOV> 처리 → 소수 클래스(건설·기계/설비 74.3%)로 오분류"),
        ("해결 (Action)", "OOV 비율 기반 앙상블 분류기 도입: OOV가 높을수록 부분문자열에 강한 Char N-gram TF-IDF(77.3%) 비중을 자동 상향"),
        ("개선 (After)", "동일 일상어 입력에서 '건설·기계/설비(74.3%)' → '생활·바이오/의료(34.9%)'로 정확하게 교정 완료"),
    ], font_size=12.5, space_after=8)

    # =========================================================================
    # SLIDE 9: 웹 대시보드 구현 & 라이브 시연
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header(s9, "08. Web Dashboard & Demo", "FastAPI 웹 대시보드 구현 및 라이브 시연 구성", 9)

    features = [
        ("1. 진단 요약 KPI 카드", BLUE, "예측 CPC 기술 분야 + 신뢰도\n실증 기준 중복 위험도 배지\n유사 선행기술 건수 즉시 표시"),
        ("2. Attention 근거 시각화", PURPLE, "입력 문장 위 단어별 형광펜 히트맵\n6대 CPC 분야 예측 확률 막대\nAI 판단 근거의 투명성 확보"),
        ("3. Top-5 유사 특허 & 차별화", GREEN, "실제 출원번호·CPC·출원인 표시\n겹치는 기술어(주황) vs\n내 아이디어 차별화 포인트(초록)"),
        ("4. 모델 성능 리포트 탭", NAVY, "3종 모델 정확도 실시간 조회\n혼동 행렬 · Attention · DB 분포\n4종 분석 차트 대시보드 내장"),
    ]
    for i, (ft, col, fd) in enumerate(features):
        row, col_i = divmod(i, 2)
        x = 0.65 + col_i * 6.15
        y = 1.52 + row * 2.25
        add_card(s9, x, y, 5.88, 2.0, fill_color=WHITE, border_color=col)
        add_label(s9, x + 0.25, y + 0.22, 5.3, 0.38, ft, size=15.5, bold=True, color=col)
        add_label(s9, x + 0.25, y + 0.72, 5.3, 1.1, fd, size=13, bold=False, color=SLATE_DARK)

    add_card(s9, 0.65, 6.08, 12.03, 0.78, fill_color=BLUE_LIGHT, border_color=RGBColor(0x93, 0xC5, 0xFD))
    add_label(s9, 0.9, 6.26, 11.5, 0.4,
              "▶ 라이브 시연 환경: FastAPI + Uvicorn 로컬 서버 (http://127.0.0.1:8000) · 5개 예시 아이디어 원클릭 테스트 + 자유 문장 실시간 분석",
              size=13, bold=True, color=NAVY)

    # =========================================================================
    # SLIDE 10: 한계점 및 향후 고도화 로드맵
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header(s10, "09. Roadmap", "한계점 및 실서비스 고도화 로드맵", 10)

    roadmap = [
        ("단기 (데이터 확장)", BLUE, [
            "현재 500건(2025년 전체의 0.3%) → 10,000건+ 확장",
            "BM(사업 모델) 특허(CPC G06Q) 별도 보강으로 창업 아이디어 커버리지 강화",
            "실서비스 시 KIPRIS Plus API 주간 배치로 벡터 인덱스만 증분 업데이트",
        ]),
        ("중기 (사전학습 모델 도입)", PURPLE, [
            "한국어 특허 특화 사전학습 모델(KorPatElectra, KORPatent-BGE) 적용",
            "단어가 전혀 겹치지 않는 동의어('어르신 ↔ 고령자', '쓰러짐 ↔ 낙상') 의미 검색 고도화",
            "소규모 From-scratch 딥러닝의 OOV 한계 근본 해결",
        ]),
        ("장기 (생성형 리포트)", GREEN, [
            "Top-3 선행기술과 내 아이디어의 차집합 기반 '특허 회피·차별화 전략' 자동 초안 생성",
            "출원 전 변리사·기획자 검토 리포트 PDF 원클릭 내보내기 기능 추가",
        ]),
    ]
    for i, (rtitle, col, bullets) in enumerate(roadmap):
        x = 0.65 + i * 4.1
        add_card(s10, x, 1.55, 3.83, 4.95, fill_color=BG_LIGHT, border_color=col)
        hdr = s10.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.55), Inches(3.83), Inches(0.55))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = col
        hdr.line.fill.background()
        add_label(s10, x + 0.15, 1.66, 3.53, 0.35, rtitle, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_bullets(s10, x + 0.2, 2.32, 3.45, 3.95, bullets, font_size=12.5, space_after=14)

    prs.save(str(PPT_PATH))
    print(f"Saved 10-slide PPTX to: {PPT_PATH}")


if __name__ == "__main__":
    build()
