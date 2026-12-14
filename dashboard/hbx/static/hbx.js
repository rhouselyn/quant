const byId = (id) => document.getElementById(id);
const pencil = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 6 });
const fmt = (value) => pencil.format(value);
const industry = byId("industry"), stock = byId("stock"), search = byId("search");
const run = byId("run"), status = byId("status"), redeemButton = byId("redeemButton");
const red = { 5: "#ff9999", 6: "#ff3333", 7: "#cc0000" };
const green = { 1: "#99ff99", 2: "#33cc33", 3: "#008000" };
let stocks = [], result, busy = false, redeeming = false, balance = null;
let voucherSuffix = null, walletRequest = 0, latestWalletResponse = 0;

function node(tag, value, className) {
  const element = document.createElement(tag);
  element.textContent = value;
  if (className) element.className = className;
  return element;
}

async function api(path, options) {
  const sequence = ++walletRequest;
  const response = await fetch(`api/${path}`, options);
  const data = await response.json();
  if (Number.isInteger(data.balance) && sequence >= latestWalletResponse) {
    latestWalletResponse = sequence;
    balance = data.balance;
    voucherSuffix = data.voucher_suffix;
    byId("balance").textContent = balance;
    byId("activeVoucher").textContent = voucherSuffix ? `当前码 ••••${voucherSuffix}` : "";
    byId("voucher").placeholder = voucherSuffix ? "输入其他兑换码切换" : "输入兑换码";
    updateButtons();
  }
  if (!response.ok) throw new Error(data.error || `服务返回 HTTP ${response.status}`);
  return data;
}

function updateButtons() {
  run.disabled = busy || redeeming || !stock.value || balance === null;
  if (stocks.length) industry.disabled = stock.disabled = search.disabled = busy;
  redeemButton.disabled = busy || redeeming || balance === null;
}

function refillStocks(preferred) {
  const normalize = (value) => value.normalize("NFKC").replace(/\s+/g, "").toLowerCase();
  const term = normalize(search.value);
  const matched = term ? stocks.filter((item) => item.code.includes(term) || normalize(item.name).includes(term))
    .sort((a, b) => Number(b.code === term || normalize(b.name) === term)
          - Number(a.code === term || normalize(a.name) === term)).slice(0, 100)
    : stocks.filter((item) => item.industry === industry.value);
  stock.replaceChildren(...matched.map((item) => new Option(`${item.name}  ${item.code}`, item.code)));
  if (!matched.length) stock.append(new Option("没有匹配的股票", ""));
  if (matched.some((item) => item.code === preferred)) stock.value = preferred;
  if (term && matched.length) industry.value = matched.find((item) => item.code === stock.value).industry;
  updateButtons();
}

function renderSignal(data) {
  const { bar, stock: selected } = data;
  byId("meta").textContent = `${bar.date} / ${data.source}`;
  byId("stockTitle").textContent = `${selected.name} ${selected.code}`;
  byId("price").textContent = bar.c.toFixed(2);
  byId("verdict").textContent = bar.verdict;
  byId("signals").replaceChildren(...[["34 低吸", "low"], ["35 减仓", "reduce"], ["36 离场", "exit"]]
    .map(([label, key]) => {
      const row = node("div", "", "signal");
      row.append(node("span", label), node("b", bar.signals[key] ? "触发" : "未触发", bar.signals[key] ? "passed" : ""));
      return row;
    }));
  byId("atr").replaceChildren(...[
    ["上方 UD", bar.ud, red[bar.upper], { 5: "[5, 6)", 6: "[6, 7)", 7: "≥ 7" }[bar.upper]],
    ["下方 DD", bar.dd, green[bar.lower], { 1: "(-1.3, -1]", 2: "(-1.6, -1.3]", 3: "≤ -1.6" }[bar.lower]],
  ].map(([label, value, color, level]) => {
    const row = node("div", "", "atrline");
    const display = node("span", "");
    if (color) {
      const dot = node("i", "", "dot");
      dot.style.backgroundColor = color;
      display.append(dot);
    }
    display.append(`${value.toFixed(2)}× · ${level || "未分档"}`);
    row.append(node("span", label), display);
    return row;
  }));
  byId("trace").replaceChildren(...bar.trace.map((step) => {
    const detail = node("details", "");
    detail.open = ["QS", "HT", "JGT", "PRICE_OK"].includes(step.id) && !step.passed;
    const head = node("summary", `${step.name} ${step.id}`);
    head.append(node("span", step.passed ? "通过" : "未通过", step.passed ? "passed" : "failed"));
    detail.append(head);
    for (const [name, left, right, passed] of step.comparisons) {
      const row = node("div", "", "compare");
      row.append(node("span", name), node("b", passed ? "通过" : "未通过", passed ? "passed" : "failed"),
                 node("small", `左 ${fmt(left)}　右 ${fmt(right)}`));
      detail.append(row);
    }
    return detail;
  }));
  const raw = [
    ["HHV(H,9)", bar.hh], ["LLV(L,9)", bar.ll], ["RNG", bar.rng], ["RSV", bar.rsv],
    ["K", bar.k], ["D", bar.d], ["J", bar.j], ["EMA(C,10)", bar.ema],
    ["BX", bar.bx], ["HX", bar.hx], ...[14, 28, 57, 114].map((n, i) => [`MA(C,${n})`, bar.averages[i]]),
    ["R1", bar.r1], ["R2", bar.r2], ["R3", bar.r3], ["R12", bar.r12], ["MTR", bar.mtr], ["A14", bar.atr],
  ];
  byId("raw").replaceChildren(...raw.map(([name, value]) => {
    const row = node("div", "");
    row.append(node("span", name), node("b", fmt(value)));
    return row;
  }));
  renderReport(data);
  byId("result").hidden = false;
  drawChart();
}

function renderReport({ stock: selected, bar, stats, analysis, analysis_error: error }) {
  const signed = (value) => `${value >= 0 ? "+" : ""}${value.toFixed(2)}%`;
  byId("reportMeta").textContent = `${bar.date} 已收盘 / 收盘价 ${bar.c.toFixed(2)}`;
  byId("reportTitle").textContent = `${selected.name}（${selected.code}）HBX 日线分析`;
  byId("reportVerdict").textContent = `判定：${bar.verdict}`;
  const box = byId("analysis");
  box.replaceChildren();
  if (error) box.append(node("p", `${error} 本次已退回分析次数。`, "analysis-facts"));
  const volume = stats.relative_volume == null ? "" : `，成交量为前 5 日均量的 ${stats.relative_volume.toFixed(2)} 倍`;
  const shapes = bar.trace.slice(0, 4).map((step) => `${step.name}${step.passed ? "通过" : "未通过"}`).join("、");
  const previousJ = bar.trace[2].comparisons[0][1];
  for (const [title, evidence, key] of [
    ["发生了什么", `当日 ${signed(stats.day)}，前一日 ${signed(stats.prev_day)}，5 日 ${signed(stats.five)}，20 日 ${signed(stats.twenty)}${volume}。`, "event"],
    ["黄白线与回踩", `${shapes}。黄线 ${bar.hx.toFixed(2)}，白线 ${bar.bx.toFixed(2)}。`, "trend"],
    ["KDJ 与短线动能", `K ${bar.k.toFixed(2)}，D ${bar.d.toFixed(2)}，J ${previousJ.toFixed(2)} → ${bar.j.toFixed(2)}。`, "kdj"],
    ["减仓与离场", `减仓${bar.signals.reduce ? "触发" : "未触发"}，离场${bar.signals.exit ? "触发" : "未触发"}。`, "signals"],
    ["ATR 与波动", `ATR ${bar.atr.toFixed(2)}，上方 ${bar.ud.toFixed(2)} 倍${bar.upper ? `（上档 ${bar.upper}）` : "（未分档）"}，下方 ${bar.dd.toFixed(2)} 倍${bar.lower ? `（下档 ${bar.lower}）` : "（未分档）"}。`, "atr"],
    ["接下来观察什么", `此前 20 日区间 ${stats.recent_low.toFixed(2)}–${stats.recent_high.toFixed(2)}。`, "watch"],
  ]) {
    const block = node("section", "", "analysis-block");
    block.append(node("h3", title), node("p", evidence, "analysis-facts"));
    if (analysis?.[key]) block.append(node("p", analysis[key]));
    box.append(block);
  }
}

function drawChart() {
  if (!result || byId("result").hidden) return;
  const canvas = byId("chart"), rows = result.chart, ctx = canvas.getContext("2d");
  const width = canvas.clientWidth, height = canvas.clientHeight, ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  ctx.scale(ratio, ratio);
  const end = width - 48, stride = end / rows.length;
  const low = Math.min(...rows.map((b) => Math.min(b.l * 0.99 - b.atr * 0.25, b.hx, b.bx)));
  const high = Math.max(...rows.map((b) => Math.max(b.h * 1.01 + b.atr * 0.25, b.hx, b.bx)));
  const x = (i) => stride * (i + 0.5);
  const y = (value) => height - 13 - (height - 27) * (value - low) / (high - low);
  const line = (x1, y1, x2, y2, color) => {
    ctx.strokeStyle = color;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  };
  ctx.font = "10px system-ui";
  for (let i = 0; i <= 4; i++) {
    const value = low + i * (high - low) / 4;
    line(0, y(value), end, y(value), "#345064");
    ctx.fillStyle = "#cbdce7";
    ctx.fillText(value.toFixed(2), end + 3, y(value) + 3);
  }
  rows.forEach((bar, i) => {
    const color = bar.c >= bar.o ? "#f18b79" : "#63c0a9";
    line(x(i), y(bar.h), x(i), y(bar.l), color);
    ctx.fillStyle = color;
    const body = Math.max(1, stride * 0.58);
    ctx.fillRect(x(i) - body / 2, Math.min(y(bar.o), y(bar.c)), body, Math.max(1, Math.abs(y(bar.o) - y(bar.c))));
  });
  for (const [key, color] of [["hx", "#ffe080"], ["bx", "#dae7ee"]]) {
    ctx.strokeStyle = color; ctx.lineWidth = 1.65;
    ctx.beginPath();
    rows.forEach((bar, i) => i ? ctx.lineTo(x(i), y(bar[key])) : ctx.moveTo(x(i), y(bar[key])));
    ctx.stroke();
  }
  rows.forEach((bar, i) => {
    for (const [color, price] of [[red[bar.upper], bar.h + bar.atr * 0.25],
                                  [green[bar.lower], bar.l - bar.atr * 0.25]]) {
      if (!color) continue;
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(x(i), y(price), 2.5, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.fillStyle = "#fff";
    if (bar.signals.low) ctx.fillText("34", x(i) - 5, y(bar.l * 0.99) + 7);
    if (bar.signals.reduce) ctx.fillText("35", x(i) - 5, y(bar.h * 1.01));
    if (bar.signals.exit) ctx.fillText("36", x(i) - 5, y(bar.h * 1.01));
  });
  byId("chartDates").replaceChildren(node("span", rows[0].date), node("span", rows.at(-1).date));
}

async function calculateSignal() {
  if (!voucherSuffix) {
    status.textContent = "请先输入兑换码。";
    byId("voucher").focus();
    return;
  }
  busy = true;
  updateButtons();
  byId("result").hidden = true;
  status.textContent = "正在读取已收盘日线、运行公式并生成解读…";
  try {
    result = await post("analyze", { code: stock.value, page_view: document.body.dataset.pageView });
    renderSignal(result);
    status.textContent = `使用 ${result.bars} 根已收盘日线计算`;
  } catch (error) {
    result = undefined;
    byId("result").hidden = true;
    status.textContent = error.message;
    api("wallet").catch(() => {});
  } finally {
    busy = false;
    updateButtons();
  }
}

function post(path, body) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

byId("redeem").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = byId("voucher");
  const notice = byId("redeemStatus");
  redeeming = true;
  updateButtons();
  notice.textContent = "正在检查兑换码…";
  try {
    await post("redeem", { code: input.value.trim() });
    input.value = "";
    notice.textContent = "已记住兑换码。同一码在各设备共享剩余次数。";
  } catch (error) {
    notice.textContent = error.message;
  } finally {
    redeeming = false;
    updateButtons();
  }
});

function invalidate() {
  result = undefined;
  byId("result").hidden = true;
  status.textContent = "";
  updateButtons();
}

byId("picker").addEventListener("submit", (event) => { event.preventDefault(); calculateSignal(); });
industry.addEventListener("change", () => { search.value = ""; invalidate(); refillStocks(); });
search.addEventListener("input", () => { invalidate(); refillStocks(); });
stock.addEventListener("change", () => {
  const selected = stocks.find((item) => item.code === stock.value);
  if (selected) industry.value = selected.industry;
  invalidate();
});
window.addEventListener("resize", drawChart);
api("catalog").then((data) => {
  stocks = data.sort((a, b) => a.code.localeCompare(b.code));
  const preferred = stocks.find((item) => item.code === "600519");
  const industries = [...new Set(stocks.map((item) => item.industry))].sort((a, b) => a.localeCompare(b, "zh-CN"));
  industry.replaceChildren(...industries.map((name) => new Option(name, name)));
  if (preferred) industry.value = preferred.industry;
  industry.disabled = stock.disabled = false;
  refillStocks(preferred?.code);
}).catch((error) => { status.textContent = error.message; });
api("wallet").catch((error) => { status.textContent = error.message; });
window.addEventListener("focus", () => {
  if (!busy && !redeeming) api("wallet").catch(() => {});
});
