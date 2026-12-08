async function readSSE(response, onEvent) {
  if (!response.ok) {
    let detail = "请求失败";
    try { detail = (await response.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });
    let end;
    while ((end = pending.indexOf("\n\n")) >= 0) {
      const block = pending.slice(0, end);
      pending = pending.slice(end + 2);
      const text = block.split("\n").filter(x => x.startsWith("data: ")).map(x => x.slice(6)).join("\n");
      if (text) onEvent(JSON.parse(text));
    }
  }
}

const $ = id => document.getElementById(id);
function node(tag, text, cls) {
  const n = document.createElement(tag);
  n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function logEvent(data) {
  const e = node("div", data.stage + " · " + new Date().toLocaleTimeString(), "event");
  $("events").prepend(e);
  $("raw").textContent = JSON.stringify(data, null, 2);
}
function message(text, role = "assistant") {
  $("messages").append(node("div", text, "message " + role));
  $("messages").scrollTop = $("messages").scrollHeight;
}

let scenarios = [];
let current = null;
let history = [];
let demoStatus = null;

function authPayload() {
  const payload = {};
  const code = ($("access-code")?.value || "").trim();
  if (code) payload.access_code = code;
  const key = ($("byok-key")?.value || "").trim();
  if (key) {
    payload.provider = {
      base_url: ($("byok-url")?.value || "").trim(),
      api_key: key,
      model: ($("byok-model")?.value || "").trim() || "qwen-plus",
    };
  }
  return payload;
}

async function refreshStatus() {
  const r = await fetch("/demo/status");
  if (!r.ok) return;
  demoStatus = await r.json();
  const pill = $("quota-pill");
  if (demoStatus.public_mode) {
    $("access-bar").classList.remove("hidden");
    pill.textContent = `今日共享额度 ${demoStatus.remaining} / ${demoStatus.limit}`;
    pill.classList.toggle("pill-warn", demoStatus.remaining === 0);
    $("access-hint").textContent = demoStatus.code_required
      ? "请输入简历附带的体验口令即可开始建模、求解、IIS 松弛与导出；也可展开下方填写自己的 API Key。"
      : "当前已开启公网演示模式，可直接体验；今日共享额度按北京时间自然日统计。";
    const select = $("byok-url");
    if (select && select.options.length === 0) {
      for (const url of demoStatus.allowed_base_urls || []) {
        const opt = node("option", url);
        opt.value = url;
        select.append(opt);
      }
    }
    if (!demoStatus.server_available) {
      $("access-hint").textContent = "共享模型密钥未配置，请展开下方填写您自己的官方 HTTPS 模型接口。";
    }
  } else {
    pill.textContent = "本机运行模式";
  }
}

async function init() {
  scenarios = await (await fetch("/scenarios")).json();
  for (const row of scenarios) {
    const o = node("option", row.id + " · " + row.category);
    o.value = row.id;
    $("scenario").append(o);
  }
  loadScenario();
  await refreshStatus();
}

function loadScenario() {
  const row = scenarios.find(s => s.id === $("scenario").value);
  if (row) {
    $("question").value = row.question;
    history = [];
  }
}
$("scenario").onchange = loadScenario;

document.querySelectorAll("[data-cat]").forEach(btn => {
  btn.onclick = () => {
    const match = scenarios.find(s => s.category === btn.dataset.cat);
    if (match) {
      $("scenario").value = match.id;
      loadScenario();
    }
  };
});

if ($("byok-clear")) {
  $("byok-clear").onclick = () => {
    $("byok-key").value = "";
    $("byok-state").textContent = "已清除当前页面中的自备 API Key。";
  };
}

function show(d) {
  current = d;
  const s = d.solution || {};
  const v = d.verification || {};
  $("status").textContent = s.status || "失败";
  $("objective").textContent = s.objective == null ? "—" : s.objective.toFixed(2);
  $("verified").textContent = v.checks ? (v.checks.filter(c => c.passed).length + "/" + v.checks.length) : "未通过";
  $("raw").textContent = JSON.stringify({ ir: d.ir, verification: v, trace: d.trace }, null, 2);
  $("exports").classList.remove("hidden");
  const values = s.values || {};
  if (Object.keys(values).length) {
    Plotly.newPlot(
      "chart",
      [{ type: "bar", x: Object.keys(values), y: Object.values(values), marker: { color: "#216e66" } }],
      { margin: { t: 20, l: 45, r: 10, b: 40 }, height: 260, font: { family: "Microsoft YaHei" }, paper_bgcolor: "transparent", plot_bgcolor: "transparent" },
      { responsive: true, displayModeBar: false }
    );
  } else {
    Plotly.purge("chart");
  }
  $("conflict").classList.toggle("hidden", s.status !== "infeasible");
  if (s.conflict) {
    $("conflict-text").textContent = "不可约冲突集合：" + s.conflict.constraint_ids.join(", ") + "。该集合不保证最小基数。";
    $("relax-ids").value = s.conflict.constraint_ids.includes("budget") ? "budget" : s.conflict.constraint_ids[0];
  }
}

async function run(followup) {
  const q = $("question").value.trim();
  if (!q) return;
  if (!followup) history = [];
  $("run").disabled = $("followup").disabled = true;
  message(q, "user");
  try {
    const r = await fetch("/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, scenario_id: followup ? null : $("scenario").value, history, ...authPayload() }),
    });
    await readSSE(r, d => {
      logEvent(d);
      if (d.stage === "result") {
        show(d);
        if (d.ir && Object.keys(d.ir).length) {
          history.push({ role: "user", content: q }, { role: "assistant", content: JSON.stringify(d.ir) });
        }
        message("求解状态：" + (d.solution?.status || d.status));
      }
      if (d.stage === "error") message(d.message, "error");
    });
  } catch (e) {
    message(e.message, "error");
  } finally {
    $("run").disabled = $("followup").disabled = false;
    refreshStatus().catch(() => {});
  }
}

$("run").onclick = () => run(false);
$("followup").onclick = () => run(true);

$("relax").onclick = async () => {
  if (!current) return;
  const r = await fetch("/tasks/" + current.task_id + "/relax", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      constraint_ids: $("relax-ids").value.split(",").map(s => s.trim()).filter(Boolean),
      percentage: 0.25,
    }),
  });
  const d = await r.json();
  if (r.ok) {
    show(d);
    message("已按批准约束放宽 25% 并重新求解：" + (d.solution?.status || "完成"));
  } else {
    message(d.detail || "松弛重算失败", "error");
  }
};

["csv", "python", "json"].forEach(format => {
  $(format).onclick = () => {
    if (current) location.href = "/tasks/" + current.task_id + "/export?format=" + format;
  };
});

$("approve").onclick = async () => {
  if (!current) return;
  const r = await fetch("/tasks/" + current.task_id + "/approve", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Admin-Token": $("admin").value,
    },
    body: JSON.stringify(authPayload()),
  });
  const d = await r.json();
  $("approval-state").textContent = r.ok ? "已保存批准记录；仍需独立回归评测" : (d.detail || "批准失败");
};

init().catch(e => message("服务尚未就绪：" + e.message, "error"));
