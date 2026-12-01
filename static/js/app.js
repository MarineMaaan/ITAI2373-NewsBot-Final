async function postJSON(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Request failed");
  }
  return data;
}

function setExampleArticle(text) {
  const box = document.getElementById("articleInput");
  if (box) box.value = text;
}

async function submitArticleAnalysis() {
  const box = document.getElementById("articleInput");
  const status = document.getElementById("analyzeStatus");
  const out = document.getElementById("analyzeResult");
  if (!box || !out) return;

  status.textContent = "Running NLP pipeline...";
  try {
    const data = await postJSON("/analyze", { text: box.value });
    status.textContent = `Category: ${data.classification.category.toUpperCase()} (${data.classification.subcategory}) | Sentiment: ${data.sentiment.label}`;
    out.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  }
}

async function submitBatchAnalysis() {
  const box = document.getElementById("batchInput");
  const out = document.getElementById("batchResult");
  const insightsEl = document.getElementById("batchInsights");
  if (!box || !out) return;

  const articles = box.value
    .split(/\n\s*---\s*\n|\n{2,}/)
    .map((s) => s.trim())
    .filter(Boolean);

  try {
    const data = await postJSON("/api/batch", { articles });
    insightsEl.innerHTML = data.insights.map((i) => `<li>${i}</li>`).join("");
    out.textContent = JSON.stringify(data.results, null, 2);
  } catch (err) {
    out.textContent = `Error: ${err.message}`;
  }
}

async function submitChatQuery(overrideQuery = null) {
  const input = document.getElementById("chatInput");
  const interestsInput = document.getElementById("interestsInput");
  const log = document.getElementById("chatLog");
  if (!input || !log) return;

  const query = overrideQuery || input.value.trim();
  if (!query) return;

  const userDiv = document.createElement("div");
  userDiv.className = "chat-msg chat-user";
  userDiv.textContent = `You: ${query}`;
  log.appendChild(userDiv);

  const interests = interestsInput
    ? interestsInput.value.split(",").map((s) => s.trim()).filter(Boolean)
    : [];

  try {
    const data = await postJSON("/query", { query, interests });
    const botDiv = document.createElement("div");
    botDiv.className = "chat-msg chat-bot";
    botDiv.textContent = `NewsBot 2.0:\n${data.response}`;
    log.appendChild(botDiv);
    log.scrollTop = log.scrollHeight;
    if (!overrideQuery) input.value = "";
  } catch (err) {
    const errDiv = document.createElement("div");
    errDiv.className = "chat-msg chat-bot";
    errDiv.textContent = `Error: ${err.message}`;
    log.appendChild(errDiv);
  }
}
