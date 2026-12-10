#!/usr/bin/env node
/**
 * Headless Edge/Chrome CDP E2E Smoke Test for Trading Desk & Stock Scout Desk (L2 Trust Gate).
 * Zero external npm dependencies: uses Node 22+/26 native WebSocket + http + child_process.
 *
 * Usage:
 *   node scripts/browser_e2e_smoke.mjs --td-url http://127.0.0.1:18787 --sd-url http://127.0.0.1:18799 [--json] [--screenshots-dir DIR]
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";

const FORBIDDEN_ENUM_PATTERNS = [
  { label: "NIGHT_SESSION", re: /\bNIGHT_SESSION\b/ },
  { label: "PRE_MARKET", re: /\bPRE_MARKET\b/ },
  { label: "AFTER_HOURS", re: /\bAFTER_HOURS\b/ },
  { label: "OFF_HOURS", re: /\bOFF_HOURS\b/ },
  { label: "HOLIDAY_LOCK", re: /\bHOLIDAY_LOCK\b/ },
  { label: "INTRADAY_LOCK", re: /\bINTRADAY_LOCK\b/ },
  { label: "POST_CLOSE_SETTLE", re: /\bPOST_CLOSE_SETTLE\b/ },
  { label: "REBALANCE_WINDOW", re: /\bREBALANCE_WINDOW\b/ },
  { label: "BEAR_LH_LL", re: /\bBEAR_LH_LL\b/ },
  { label: "BEAR_BOS", re: /\bBEAR_BOS\b/ },
  { label: "LEADING", re: /\bLEADING\b/ },
  { label: "pead_gpa", re: /\bpead_gpa\b/ },
  { label: "low_ivol", re: /\blow_ivol\b/ },
  { label: "donchian", re: /\bdonchian\b/ },
  { label: "undefined", re: /(?:^|[^a-zA-Z0-9_])undefined(?:$|[^a-zA-Z0-9_])/ },
  { label: "NaN", re: /(?:^|[^a-zA-Z0-9_])NaN(?:$|[^a-zA-Z0-9_])/ },
  { label: "null%", re: /null%/i },
];

const VIEWPORTS = [
  { name: "desktop_1440", width: 1440, height: 900, mobile: false },
  { name: "mobile_390", width: 390, height: 844, mobile: true },
];

function parseArgs(argv) {
  const out = {
    tdUrl: "",
    sdUrl: "",
    browser: process.env.BROWSER_PATH || "",
    screenshotsDir: "",
    json: false,
    settleMs: 2400,
  };
  for (let i = 2; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--td-url" && argv[i + 1]) out.tdUrl = argv[++i];
    else if (a === "--sd-url" && argv[i + 1]) out.sdUrl = argv[++i];
    else if (a === "--browser" && argv[i + 1]) out.browser = argv[++i];
    else if (a === "--screenshots-dir" && argv[i + 1]) out.screenshotsDir = argv[++i];
    else if (a === "--settle-ms" && argv[i + 1]) out.settleMs = Number(argv[++i]) || 2400;
    else if (a === "--json") out.json = true;
  }
  return out;
}

function findBrowser(preferred) {
  const candidates = [
    preferred,
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
    "/usr/bin/microsoft-edge",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return null;
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchJsonSimple(url, timeoutMs = 4000) {
  const ac = new AbortController();
  const t = setTimeout(() => ac.abort(), timeoutMs);
  try {
    const res = await fetch(url, { signal: ac.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } finally {
    clearTimeout(t);
  }
}

class CDPClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }

  async connect() {
    if (typeof WebSocket !== "function") {
      throw new Error("Global WebSocket not available (requires Node 22+)");
    }
    await new Promise((resolve, reject) => {
      const ws = new WebSocket(this.wsUrl);
      this.ws = ws;
      ws.addEventListener("open", () => resolve());
      ws.addEventListener("error", (err) => reject(new Error(`CDP WS error: ${err?.message || "connect failed"}`)));
      ws.addEventListener("message", (ev) => {
        try {
          const msg = JSON.parse(String(ev.data));
          if (msg.id && this.pending.has(msg.id)) {
            const { resolve: res, reject: rej } = this.pending.get(msg.id);
            this.pending.delete(msg.id);
            if (msg.error) rej(new Error(`CDP ${msg.error.code}: ${msg.error.message}`));
            else res(msg.result);
          } else if (msg.method) {
            const cbs = this.listeners.get(msg.method);
            if (cbs) {
              for (const cb of cbs) cb(msg.params);
            }
          }
        } catch {
          // ignore malformed frames
        }
      });
    });
  }

  on(method, cb) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(cb);
  }

  send(method, params = {}, timeoutMs = 15000) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`CDP timeout on ${method}`));
        }
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (v) => {
          clearTimeout(timer);
          resolve(v);
        },
        reject: (e) => {
          clearTimeout(timer);
          reject(e);
        },
      });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evaluate(expression) {
    const res = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res?.exceptionDetails) {
      const txt = res.exceptionDetails.exception?.description || res.exceptionDetails.text || "Evaluation exception";
      throw new Error(txt);
    }
    return res?.result?.value;
  }

  close() {
    try {
      this.ws?.close();
    } catch {
      // ignore
    }
  }
}

async function launchHeadlessBrowser(browserPath) {
  const debugPort = await getFreePort();
  const tmpProfile = fs.mkdtempSync(path.join(os.tmpdir(), "agy-e2e-edge-"));
  const proc = spawn(
    browserPath,
    [
      "--headless=new",
      "--disable-gpu",
      "--no-first-run",
      "--no-default-browser-check",
      "--disable-extensions",
      "--disable-background-networking",
      "--disable-sync",
      "--mute-audio",
      `--remote-debugging-port=${debugPort}`,
      `--user-data-dir=${tmpProfile}`,
      "about:blank",
    ],
    { stdio: "ignore", windowsHide: true }
  );

  let wsUrl = null;
  const deadline = Date.now() + 18000;
  while (Date.now() < deadline) {
    try {
      const targets = await fetchJsonSimple(`http://127.0.0.1:${debugPort}/json/list`, 1500);
      const page = Array.isArray(targets) ? targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl) : null;
      if (page) {
        wsUrl = page.webSocketDebuggerUrl;
        break;
      }
    } catch {
      // keep polling until browser is up
    }
    await sleep(250);
  }
  if (!wsUrl) {
    try { proc.kill("SIGKILL"); } catch {}
    fs.rmSync(tmpProfile, { recursive: true, force: true });
    throw new Error(`Headless browser did not expose CDP target on port ${debugPort}`);
  }

  const cdp = new CDPClient(wsUrl);
  await cdp.connect();
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Log.enable");

  const cleanup = async () => {
    cdp.close();
    try { proc.kill(); } catch {}
    await sleep(300);
    try { fs.rmSync(tmpProfile, { recursive: true, force: true }); } catch {}
  };

  return { cdp, cleanup };
}

function scanForbiddenEnums(text) {
  const hits = [];
  for (const { label, re } of FORBIDDEN_ENUM_PATTERNS) {
    const m = re.exec(text);
    if (m) {
      const idx = Math.max(0, m.index - 24);
      const ctx = text.slice(idx, m.index + m[0].length + 24).replace(/\s+/g, " ");
      hits.push({ token: label, context: ctx });
    }
  }
  return hits;
}

async function navigateAndCollect(cdp, url, vp, settleMs, screenshotPath = "") {
  const pageErrors = [];
  const consoleErrors = [];

  const onExc = (params) => {
    const desc = params?.exceptionDetails?.exception?.description || params?.exceptionDetails?.text || "Unknown pageerror";
    pageErrors.push(desc);
  };
  const onConsole = (params) => {
    if (params?.type === "error") {
      const msg = (params.args || []).map((a) => a.value ?? a.description ?? "").join(" ");
      consoleErrors.push(msg || "console.error");
    }
  };
  const onLog = (params) => {
    if (params?.entry?.level === "error") {
      consoleErrors.push(`[Log] ${params.entry.text || ""}`);
    }
  };

  cdp.listeners.set("Runtime.exceptionThrown", [onExc]);
  cdp.listeners.set("Runtime.consoleAPICalled", [onConsole]);
  cdp.listeners.set("Log.entryAdded", [onLog]);

  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: vp.width,
    height: vp.height,
    deviceScaleFactor: 1,
    mobile: vp.mobile,
  });

  await cdp.send("Page.navigate", { url });
  await sleep(settleMs);

  const metrics = await cdp.evaluate(`(() => {
    const de = document.documentElement;
    const bodyText = (document.body && document.body.innerText) ? document.body.innerText : "";
    return {
      title: document.title || "",
      innerWidth: window.innerWidth,
      scrollWidth: de ? de.scrollWidth : 0,
      textLen: bodyText.length,
      bodyText,
    };
  })()`);

  if (screenshotPath) {
    const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
    if (shot?.data) {
      fs.mkdirSync(path.dirname(screenshotPath), { recursive: true });
      fs.writeFileSync(screenshotPath, Buffer.from(shot.data, "base64"));
    }
  }

  const overflowPx = Math.max(0, (metrics?.scrollWidth || 0) - (metrics?.innerWidth || vp.width));
  const leaked = scanForbiddenEnums(metrics?.bodyText || "");

  return {
    viewport: vp.name,
    width: vp.width,
    height: vp.height,
    title: metrics?.title || "",
    textLen: metrics?.textLen || 0,
    overflowPx,
    overflowOk: overflowPx <= 2,
    pageErrors,
    consoleErrors,
    leakedEnums: leaked,
    ok:
      (metrics?.textLen || 0) > 100 &&
      overflowPx <= 2 &&
      pageErrors.length === 0 &&
      consoleErrors.length === 0 &&
      leaked.length === 0,
  };
}

/**
 * Start a local fault-injection reverse proxy for Scout Desk that serves `/` and `/api/health` + `/api/auth/status`,
 * while returning HTTP 502 JSON on data APIs (`/api/watchlist`, `/api/picks`, `/api/macro`, `/api/picks/schedule`, etc.).
 */
async function startScout502Proxy(sdUrl) {
  const upstream = new URL(sdUrl);
  const port = await getFreePort();
  const FAULT_PREFIXES = [
    "/api/watchlist",
    "/api/picks",
    "/api/macro",
    "/api/rotation",
    "/api/cn/",
    "/api/us/",
    "/api/extended",
  ];

  const server = http.createServer((req, res) => {
    const reqUrl = req.url || "/";
    const pathname = reqUrl.split("?")[0];
    if (FAULT_PREFIXES.some((p) => pathname.startsWith(p))) {
      const body = JSON.stringify({
        ok: false,
        error: "VPS origin unavailable (502 smoke test)",
        detail: "Simulated 502 Bad Gateway for L2 fault-degradation verification",
      });
      res.writeHead(502, {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      });
      res.end(body);
      return;
    }
    const proxyReq = http.request(
      {
        hostname: upstream.hostname,
        port: upstream.port,
        path: reqUrl,
        method: req.method,
        headers: { ...req.headers, host: upstream.host },
      },
      (proxyRes) => {
        res.writeHead(proxyRes.statusCode || 200, proxyRes.headers);
        proxyRes.pipe(res);
      }
    );
    proxyReq.on("error", (err) => {
      res.writeHead(502, { "Content-Type": "application/json; charset=utf-8" });
      res.end(JSON.stringify({ ok: false, error: err.message }));
    });
    req.pipe(proxyReq);
  });

  await new Promise((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}/`,
    close: () => new Promise((resolve) => server.close(() => resolve())),
  };
}

async function runTradingDeskTabsSmoke(cdp, tdUrl) {
  const pageErrors = [];
  const consoleErrors = [];
  cdp.listeners.set("Runtime.exceptionThrown", [(p) => pageErrors.push(p?.exceptionDetails?.text || "pageerror")]);
  cdp.listeners.set("Runtime.consoleAPICalled", [
    (p) => {
      if (p?.type === "error") consoleErrors.push((p.args || []).map((a) => a.value ?? "").join(" "));
    },
  ]);

  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await cdp.send("Page.navigate", { url: tdUrl });
  await sleep(1800);

  const tabResult = await cdp.evaluate(`(async () => {
    const tabs = Array.from(document.querySelectorAll('[data-tab], .tab-btn, nav button'));
    const clicked = [];
    for (const btn of tabs.slice(0, 6)) {
      if (btn && typeof btn.click === 'function' && btn.offsetParent !== null) {
        btn.click();
        clicked.push((btn.innerText || btn.dataset?.tab || '').trim().slice(0, 24));
        await new Promise((r) => setTimeout(r, 250));
      }
    }
    return { clickedCount: clicked.length, clicked };
  })()`);

  return {
    name: "td_tabs_interactive",
    clickedCount: tabResult?.clickedCount || 0,
    pageErrors,
    consoleErrors,
    ok: pageErrors.length === 0 && consoleErrors.length === 0,
  };
}

async function runScoutTopPickClickDiagnosisSmoke(cdp, sdUrl, screenshotPath = "") {
  const pageErrors = [];
  const consoleErrors = [];
  cdp.listeners.set("Runtime.exceptionThrown", [(p) => pageErrors.push(p?.exceptionDetails?.text || "pageerror")]);
  cdp.listeners.set("Runtime.consoleAPICalled", [
    (p) => {
      if (p?.type === "error") consoleErrors.push((p.args || []).map((a) => a.value ?? "").join(" "));
    },
  ]);
  cdp.listeners.set("Log.entryAdded", []);

  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await cdp.send("Page.navigate", { url: sdUrl });
  await sleep(2400);

  const clickInfo = await cdp.evaluate(`(() => {
    const cards = Array.from(document.querySelectorAll('[data-jump]')).filter(
      (el) => el && el.dataset && el.dataset.jump && el.offsetParent !== null
    );
    if (cards.length === 0) return { found: false, reason: "no visible [data-jump] Top Pick card" };
    // Prefer SPOT if present, otherwise first visible Top Pick card
    const target = cards.find((c) => String(c.dataset.jump).toUpperCase() === "SPOT") || cards[0];
    const sym = String(target.dataset.jump).trim();
    target.click();
    return { found: true, clickedSym: sym, totalCards: cards.length };
  })()`);

  if (!clickInfo?.found) {
    return {
      name: "scout_top_pick_click_diagnosis",
      clickedSym: null,
      hasErrBanner: true,
      hasErrText: true,
      tickerRendered: false,
      reason: clickInfo?.reason || "no card found",
      pageErrors,
      consoleErrors,
      ok: false,
    };
  }

  // Wait up to 25s for real stock diagnosis fetch & DOM render (reject loading skeleton!)
  const clickedSym = clickInfo.clickedSym;
  let state = null;
  const deadline = Date.now() + 25000;
  while (Date.now() < deadline) {
    await sleep(450);
    state = await cdp.evaluate(`(() => {
      const sym = ${JSON.stringify(clickedSym)};
      const errEl = document.getElementById("errorBanner");
      const errCard = document.getElementById("scoutErrorCard");
      const errVisible =
        Boolean(errEl && !errEl.hidden && (errEl.innerText || "").trim().length > 0) ||
        Boolean(errCard && !errCard.hidden && (errCard.innerText || "").trim().length > 0);
      const errBannerText = ((errEl && !errEl.hidden ? errEl.innerText : "") + " " + (errCard && !errCard.hidden ? errCard.innerText : "")).trim();
      const bodyTxt = (document.body && document.body.innerText) ? document.body.innerText : "";
      const symCodeTxt = (document.getElementById("symCode")?.innerText || "").trim();
      const symNameTxt = (document.getElementById("symName")?.innerText || "").trim();
      const symPriceTxt = (document.getElementById("symPrice")?.innerText || "").trim();
      const verdictTxt = (document.getElementById("verdictLabel")?.innerText || "").trim();
      const shortCallTxt = (document.getElementById("heroShortCall")?.innerText || "").trim();
      const busy =
        bodyTxt.includes("正在检索") ||
        shortCallTxt.includes("正在读取实时量化诊断") ||
        verdictTxt === "等待查询" ||
        symCodeTxt === "--";
      const hasErrText = /(检索失败|分析失败|数据解析暂时异常|UnboundLocalError|cannot access local variable|NameError)/.test(bodyTxt);
      const curStateSym = (typeof window.STATE === "object" && window.STATE) ? String(window.STATE.symbol || "") : "";
      const normSym = sym.toUpperCase();
      const codeMatches =
        symCodeTxt.toUpperCase() === normSym ||
        symCodeTxt.toUpperCase().includes(normSym) ||
        curStateSym.toUpperCase() === normSym;
      const payloadHydrated =
        symNameTxt.length > 0 &&
        symNameTxt !== "选择或搜索标的" &&
        symPriceTxt.length > 0 &&
        symPriceTxt !== "--" &&
        verdictTxt.length > 0 &&
        verdictTxt !== "等待查询" &&
        verdictTxt !== "--" &&
        shortCallTxt.length > 0 &&
        !shortCallTxt.includes("正在读取实时量化诊断");
      const tickerRendered = !busy && codeMatches && payloadHydrated;
      return {
        busy,
        errVisible,
        errBannerText,
        hasErrText,
        curStateSym,
        symCodeTxt,
        symPriceTxt,
        verdictTxt,
        tickerRendered,
      };
    })()`);
    if (state && (state.errVisible || state.hasErrText || (!state.busy && state.tickerRendered))) {
      // Give DOM & K-line canvas 450ms to finish painting
      await sleep(450);
      break;
    }
  }

  if (screenshotPath) {
    const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
    if (shot?.data) {
      fs.mkdirSync(path.dirname(screenshotPath), { recursive: true });
      fs.writeFileSync(screenshotPath, Buffer.from(shot.data, "base64"));
    }
  }

  const hasErrBanner = Boolean(state?.errVisible);
  const hasErrText = Boolean(state?.hasErrText);
  const tickerRendered = Boolean(state?.tickerRendered);
  const stillBusy = Boolean(state?.busy);

  return {
    name: "scout_top_pick_click_diagnosis",
    clickedSym,
    curStateSym: state?.curStateSym || "",
    renderedCode: state?.symCodeTxt || "",
    renderedPrice: state?.symPriceTxt || "",
    renderedVerdict: state?.verdictTxt || "",
    stillBusy,
    hasErrBanner,
    errBannerText: state?.errBannerText || "",
    hasErrText,
    tickerRendered,
    pageErrors,
    consoleErrors,
    ok:
      pageErrors.length === 0 &&
      consoleErrors.length === 0 &&
      !stillBusy &&
      !hasErrBanner &&
      !hasErrText &&
      tickerRendered,
  };
}

async function runScoutHistoryRoundtripSmoke(cdp, sdUrl) {
  const pageErrors = [];
  cdp.listeners.set("Runtime.exceptionThrown", [(p) => pageErrors.push(p?.exceptionDetails?.text || "pageerror")]);
  cdp.listeners.set("Runtime.consoleAPICalled", []);
  cdp.listeners.set("Log.entryAdded", []);

  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await cdp.send("Page.navigate", { url: sdUrl });
  await sleep(2200);

  const res = await cdp.evaluate(`(async () => {
    const sel = document.getElementById("picksDateSelect");
    if (!sel) return { skipped: true, reason: "#picksDateSelect not found" };
    const opts = Array.from(sel.options || []).map((o) => o.value).filter((v) => v && v.trim() !== "");
    if (opts.length === 0) return { skipped: true, reason: "no historical date options in #picksDateSelect" };
    const histDate = opts[opts.length - 1];
    sel.value = histDate;
    sel.dispatchEvent(new Event("change", { bubbles: true }));
    await new Promise((r) => setTimeout(r, 700));
    const afterSelect = sel.value;

    // Navigate to stock detail view and then return to picks view
    if (typeof window.switchView === "function") {
      window.switchView("stock");
      await new Promise((r) => setTimeout(r, 400));
      window.switchView("picks");
      await new Promise((r) => setTimeout(r, 800));
    } else {
      const stockTab = document.querySelector('[data-view="stock"], #navStock');
      const picksTab = document.querySelector('[data-view="picks"], #navPicks');
      if (stockTab) stockTab.click();
      await new Promise((r) => setTimeout(r, 400));
      if (picksTab) picksTab.click();
      await new Promise((r) => setTimeout(r, 800));
    }

    const afterReturn = sel.value;
    const stateDate = (typeof window.STATE === "object" && window.STATE) ? (window.STATE.picksDate ?? null) : null;
    return {
      skipped: false,
      histDate,
      afterSelect,
      afterReturn,
      stateDate,
      resetClean: afterReturn === "" && (stateDate === null || stateDate === ""),
    };
  })()`);

  return {
    name: "scout_history_roundtrip",
    ...res,
    pageErrors,
    ok: pageErrors.length === 0 && (res?.skipped ? true : Boolean(res?.resetClean)),
  };
}

async function runScout502DegradationSmoke(cdp, sdUrl, screenshotPath = "") {
  const proxy = await startScout502Proxy(sdUrl);
  const pageErrors = [];
  cdp.listeners.set("Runtime.exceptionThrown", [(p) => pageErrors.push(p?.exceptionDetails?.text || "pageerror")]);
  cdp.listeners.set("Runtime.consoleAPICalled", []);
  cdp.listeners.set("Log.entryAdded", []);

  try {
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await cdp.send("Page.navigate", { url: proxy.url });
    await sleep(2600);

    const check = await cdp.evaluate(`(() => {
      const txt = (document.body && document.body.innerText) ? document.body.innerText : "";
      const hasFalseEmptyWatchlist = txt.includes("暂无自选，右上搜索可随时加入");
      const schedEl = document.getElementById("scheduleBar") || document.getElementById("autoScheduleStatus") || document.querySelector(".schedule-bar");
      const schedText = schedEl ? (schedEl.innerText || "") : "";
      const stuckLoading = schedText.includes("读取中") || /自动推票[^\\n]{0,30}读取中/.test(txt);
      const hasRecoveryCue = /(重试|重新加载|异常|不可用|失败|502|离线|断开)/.test(txt);
      return {
        textLen: txt.length,
        hasFalseEmptyWatchlist,
        stuckLoading,
        hasRecoveryCue,
      };
    })()`);

    if (screenshotPath) {
      const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
      if (shot?.data) {
        fs.mkdirSync(path.dirname(screenshotPath), { recursive: true });
        fs.writeFileSync(screenshotPath, Buffer.from(shot.data, "base64"));
      }
    }

    return {
      name: "scout_502_degradation",
      ...check,
      pageErrors,
      ok:
        pageErrors.length === 0 &&
        !check?.hasFalseEmptyWatchlist &&
        !check?.stuckLoading &&
        Boolean(check?.hasRecoveryCue),
    };
  } finally {
    await proxy.close();
  }
}

async function main() {
  const args = parseArgs(process.argv);
  if (!args.tdUrl && !args.sdUrl) {
    console.error("Usage: node scripts/browser_e2e_smoke.mjs --td-url <url> --sd-url <url> [--json]");
    process.exit(2);
  }

  const browserPath = findBrowser(args.browser);
  if (!browserPath) {
    const out = { ok: false, error: "No Edge/Chrome browser executable found. Set --browser or BROWSER_PATH." };
    console.log(args.json ? JSON.stringify(out, null, 2) : out.error);
    process.exit(2);
  }

  const report = {
    ok: true,
    browser: browserPath,
    checks: [],
  };

  const { cdp, cleanup } = await launchHeadlessBrowser(browserPath);
  try {
    if (args.tdUrl) {
      for (const vp of VIEWPORTS) {
        const shot = args.screenshotsDir ? path.join(args.screenshotsDir, `td_${vp.name}.png`) : "";
        const res = await navigateAndCollect(cdp, args.tdUrl, vp, args.settleMs, shot);
        report.checks.push({ name: `td_${vp.name}`, ...res });
      }
      report.checks.push(await runTradingDeskTabsSmoke(cdp, args.tdUrl));
    }

    if (args.sdUrl) {
      for (const vp of VIEWPORTS) {
        const shot = args.screenshotsDir ? path.join(args.screenshotsDir, `sd_${vp.name}.png`) : "";
        const res = await navigateAndCollect(cdp, args.sdUrl, vp, args.settleMs, shot);
        report.checks.push({ name: `sd_${vp.name}`, ...res });
      }
      const shotClick = args.screenshotsDir ? path.join(args.screenshotsDir, "sd_top_pick_click.png") : "";
      report.checks.push(await runScoutTopPickClickDiagnosisSmoke(cdp, args.sdUrl, shotClick));
      report.checks.push(await runScoutHistoryRoundtripSmoke(cdp, args.sdUrl));
      const shot502 = args.screenshotsDir ? path.join(args.screenshotsDir, "sd_502_degradation.png") : "";
      report.checks.push(await runScout502DegradationSmoke(cdp, args.sdUrl, shot502));
    }
  } finally {
    await cleanup();
  }

  report.ok = report.checks.every((c) => c.ok);

  if (args.json) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.log(`=== Headless Browser E2E Smoke (${path.basename(browserPath)}) ===`);
    for (const c of report.checks) {
      const status = c.ok ? "PASS" : "FAIL";
      const extras = [];
      if (typeof c.overflowPx === "number") extras.push(`overflow=${c.overflowPx}px`);
      if (Array.isArray(c.pageErrors) && c.pageErrors.length) extras.push(`pageErrors=${c.pageErrors.length}`);
      if (Array.isArray(c.consoleErrors) && c.consoleErrors.length) extras.push(`consoleErrors=${c.consoleErrors.length}`);
      if (Array.isArray(c.leakedEnums) && c.leakedEnums.length) {
        extras.push(`leaked=[${c.leakedEnums.map((x) => x.token).join(",")}]`);
      }
      if (c.name === "scout_top_pick_click_diagnosis") {
        extras.push(`clicked=${c.clickedSym} code=${c.renderedCode || "-"} price=${c.renderedPrice || "-"} verdict=${c.renderedVerdict || "-"} busy=${c.stillBusy} errBanner=${c.hasErrBanner} errText=${c.hasErrText} tickerOk=${c.tickerRendered}`);
      }
      if (c.name === "scout_history_roundtrip") {
        extras.push(c.skipped ? `skipped(${c.reason})` : `afterReturn=${JSON.stringify(c.afterReturn)}`);
      }
      if (c.name === "scout_502_degradation") {
        extras.push(`falseEmpty=${c.hasFalseEmptyWatchlist} stuckLoading=${c.stuckLoading} recoveryCue=${c.hasRecoveryCue}`);
      }
      console.log(`  [${status}] ${c.name}: ${extras.join(" | ") || "ok"}`);
    }
    console.log(`OVERALL: ${report.ok ? "PASS" : "FAIL"}`);
  }

  process.exit(report.ok ? 0 : 1);
}

main().catch((err) => {
  console.error("E2E smoke fatal error:", err?.stack || err);
  process.exit(1);
});
