const API_URL = "http://127.0.0.1:8000/analyze";
let tooltipEl = null;

function ensureTooltip() {
  if (tooltipEl) return tooltipEl;
  tooltipEl = document.createElement("div");
  tooltipEl.id = "econ-term-tooltip";
  tooltipEl.style.display = "none";
  document.body.appendChild(tooltipEl);
  return tooltipEl;
}

function extractArticleText() {
  const article =
    document.querySelector("article") ||
    document.querySelector("#dic_area") ||
    document.querySelector(".article_body") ||
    document.body;
  return (article?.innerText || "").trim();
}

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function highlightTermsInDom(terms, predictedCategory) {
  if (!terms || terms.length === 0) return;

  const wordMap = new Map();
  terms.forEach((t) => {
    t.matched_words.forEach((w) => {
      if (!wordMap.has(w.toLowerCase())) {
        wordMap.set(w.toLowerCase(), t);
      }
    });
  });

  const sortedWords = Array.from(wordMap.keys()).sort((a, b) => b.length - a.length);
  if (sortedWords.length === 0) return;

  const regex = new RegExp(`(${sortedWords.map(escapeRegExp).join("|")})`, "gi");
  const root =
    document.querySelector("article") ||
    document.querySelector("#dic_area") ||
    document.querySelector(".article_body") ||
    document.body;

  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      const parent = node.parentElement;
      if (!parent) return NodeFilter.FILTER_REJECT;
      const tag = parent.tagName;
      if (["SCRIPT", "STYLE", "NOSCRIPT", "TEXTAREA", "INPUT"].includes(tag)) {
        return NodeFilter.FILTER_REJECT;
      }
      if (parent.classList.contains("econ-term-highlight")) {
        return NodeFilter.FILTER_REJECT;
      }
      if (!node.nodeValue || !regex.test(node.nodeValue)) {
        regex.lastIndex = 0;
        return NodeFilter.FILTER_REJECT;
      }
      regex.lastIndex = 0;
      return NodeFilter.FILTER_ACCEPT;
    }
  });

  const textNodes = [];
  while (walker.nextNode()) {
    textNodes.push(walker.currentNode);
  }

  textNodes.forEach((node) => {
    const frag = document.createDocumentFragment();
    let lastIdx = 0;
    const text = node.nodeValue;
    regex.lastIndex = 0;

    let match;
    while ((match = regex.exec(text)) !== null) {
      if (match.index > lastIdx) {
        frag.appendChild(document.createTextNode(text.slice(lastIdx, match.index)));
      }
      const matchedStr = match[0];
      const info = wordMap.get(matchedStr.toLowerCase());

      const span = document.createElement("span");
      span.className = "econ-term-highlight";
      span.textContent = matchedStr;
      if (info) {
        span.dataset.term = info.term;
        span.dataset.category = info.category;
        span.dataset.shortDesc = info.short_desc;
        span.dataset.detailDesc = info.detail_desc;
        span.dataset.contextScore = String(info.context_score ?? "");
        span.dataset.predictedCategory = predictedCategory || "";
        span.dataset.context = (info.matched_context || []).join(", ");
      }
      frag.appendChild(span);
      lastIdx = regex.lastIndex;
    }

    if (lastIdx < text.length) {
      frag.appendChild(document.createTextNode(text.slice(lastIdx)));
    }
    node.parentNode.replaceChild(frag, node);
  });
}

document.addEventListener("mouseover", (e) => {
  const target = e.target;
  if (!target.classList || !target.classList.contains("econ-term-highlight")) return;

  const tip = ensureTooltip();
  const contextText = target.dataset.context
    ? `<div class="econ-tip-context">AI 예측 분야: ${target.dataset.predictedCategory} · TF-IDF 적합도: ${target.dataset.contextScore} · 단서: ${target.dataset.context}</div>`
    : `<div class="econ-tip-context">AI 예측 분야: ${target.dataset.predictedCategory} · TF-IDF 적합도: ${target.dataset.contextScore}</div>`;

  tip.innerHTML = `
    <div class="econ-tip-header">
      <span class="econ-tip-term">${target.dataset.term}</span>
      <span class="econ-tip-cat">${target.dataset.category}</span>
    </div>
    <div class="econ-tip-short">${target.dataset.shortDesc}</div>
    <div class="econ-tip-detail">${target.dataset.detailDesc}</div>
    ${contextText}
  `;

  const rect = target.getBoundingClientRect();
  tip.style.display = "block";
  tip.style.top = `${window.scrollY + rect.bottom + 8}px`;
  tip.style.left = `${Math.min(window.scrollX + rect.left, window.scrollX + window.innerWidth - 340)}px`;
});

document.addEventListener("mouseout", (e) => {
  const target = e.target;
  if (target.classList && target.classList.contains("econ-term-highlight")) {
    if (tooltipEl) tooltipEl.style.display = "none";
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.action !== "ANALYZE_PAGE") return;

  const text = extractArticleText();
  if (!text) {
    sendResponse({ ok: false, error: "기사 본문을 찾지 못했습니다." });
    return true;
  }

  fetch(API_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  })
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    })
    .then((data) => {
      highlightTermsInDom(data.terms, data.predicted_category);
      sendResponse({ ok: true, data });
    })
    .catch((err) => {
      sendResponse({
        ok: false,
        error: `백엔드 연결 실패 (${err.message}). FastAPI 서버가 실행 중인지 확인하세요.`
      });
    });

  return true;
});
