const analyzeBtn = document.getElementById("analyzeBtn");
const statusEl = document.getElementById("status");
const termListEl = document.getElementById("termList");

analyzeBtn.addEventListener("click", async () => {
  statusEl.textContent = "AI 모델(BiGRU+Attention & TF-IDF)로 기사를 분석 중입니다...";
  termListEl.innerHTML = "";

  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) {
      statusEl.textContent = "활성 탭을 찾을 수 없습니다.";
      return;
    }

    const response = await chrome.tabs.sendMessage(tab.id, { action: "ANALYZE_PAGE" });

    if (!response || !response.ok) {
      statusEl.textContent = response?.error || "분석에 실패했습니다. 백엔드 서버를 확인해 주세요.";
      return;
    }

    const { predicted_category, category_confidence, attention_clues, total_found, terms } = response.data;
    const clueWords = (attention_clues || []).slice(0, 3).map((c) => c.word).join(", ");
    statusEl.innerHTML =
      `<b>AI 예측 분야:</b> ${predicted_category} (${category_confidence}%)<br>` +
      `<b>Attention 핵심 단서:</b> ${clueWords || "-"}<br>` +
      `<b>탐지된 전문용어:</b> ${total_found}개`;

    terms.forEach((item) => {
      const li = document.createElement("li");
      li.textContent = `[${item.category}] ${item.term} (${item.count}회 · 문맥적합도 ${item.context_score})`;
      termListEl.appendChild(li);
    });
  } catch (err) {
    statusEl.textContent = "페이지를 새로고침한 뒤 다시 시도해 주세요.";
  }
});
