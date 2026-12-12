#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const REPO_ROOT = path.resolve(__dirname, '..');
const WORKER_INDEX_PATH = path.join(REPO_ROOT, 'worker', 'src', 'index.js');
const WORKER_SPA_PATH = path.join(REPO_ROOT, 'worker', 'src', 'spa_html.js');

function loadWorkerModule(sampleHtml = '<!doctype html><html><body>Scout Desk Test SPA</body></html>') {
  const raw = fs.readFileSync(WORKER_INDEX_PATH, 'utf8');
  const transformed = raw
    .replace(/import\s+INDEX_HTML\s+from\s+["']\.\/spa_html\.js["'];?/, 'const INDEX_HTML = globalThis.__TEST_INDEX_HTML__;')
    .replace(/export\s+default\s+\{/, 'globalThis.__WORKER_EXPORT__ = {');

  const sandbox = {
    URL,
    Request,
    Response,
    Headers,
    AbortSignal,
    Uint8Array,
    TextEncoder,
    TextDecoder,
    ReadableStream,
    console,
    setTimeout,
    clearTimeout,
    __TEST_INDEX_HTML__: sampleHtml,
    fetch: async () => {
      throw new Error('Unexpected unmocked fetch');
    },
  };
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);
  vm.runInContext(transformed, ctx, { filename: 'worker/src/index.js' });
  return { worker: ctx.__WORKER_EXPORT__, ctx };
}

(async () => {
  // 0. Sanity: worker files exist locally
  assert.ok(fs.existsSync(WORKER_INDEX_PATH), 'worker/src/index.js missing');
  assert.ok(fs.existsSync(WORKER_SPA_PATH), 'worker/src/spa_html.js missing');

  const { worker, ctx } = loadWorkerModule();
  const baseEnv = {
    VPS_ORIGIN_URL: 'https://origin.example.com/',
    VPS_ORIGIN_SECRET: 'super-secret-origin-token-123456',
  };

  // 1. SPA GET + HEAD + weak ETag + 304 SPA-304 + security headers
  const rRoot = await worker.fetch(new Request('https://scout.example.com/'), baseEnv);
  assert.equal(rRoot.status, 200);
  assert.equal(rRoot.headers.get('x-scout-edge'), 'SPA-HIT');
  assert.equal(rRoot.headers.get('x-content-type-options'), 'nosniff');
  assert.equal(rRoot.headers.get('referrer-policy'), 'strict-origin-when-cross-origin');
  assert.equal(rRoot.headers.get('x-frame-options'), 'SAMEORIGIN');
  const etag = rRoot.headers.get('etag');
  assert.ok(etag && etag.startsWith('W/"scout-html-'), `Expected weak ETag, got ${etag}`);
  assert.equal(rRoot.headers.get('x-spa-etag'), etag, 'Root response must expose X-Spa-Etag');
  assert.ok((await rRoot.text()).includes('Scout Desk Test SPA'));

  const r304 = await worker.fetch(
    new Request('https://scout.example.com/index.html', { headers: { 'If-None-Match': etag } }),
    baseEnv
  );
  assert.equal(r304.status, 304);
  assert.equal(r304.headers.get('x-scout-edge'), 'SPA-304');
  assert.equal(r304.headers.get('x-spa-etag'), etag, '304 response must expose X-Spa-Etag');
  assert.equal(await r304.text(), '');

  const rHead = await worker.fetch(new Request('https://scout.example.com/', { method: 'HEAD' }), baseEnv);
  assert.equal(rHead.status, 200);
  assert.equal(await rHead.text(), '');

  const rPostRoot = await worker.fetch(new Request('https://scout.example.com/', { method: 'POST' }), baseEnv);
  assert.equal(rPostRoot.status, 405);

  // 2. OPTIONS + /favicon.ico + unknown 404
  const rOpt = await worker.fetch(new Request('https://scout.example.com/api/health', { method: 'OPTIONS' }), baseEnv);
  assert.equal(rOpt.status, 204);

  const rFav = await worker.fetch(new Request('https://scout.example.com/favicon.ico'), baseEnv);
  assert.equal(rFav.status, 204);

  const r404 = await worker.fetch(new Request('https://scout.example.com/does-not-exist'), baseEnv);
  assert.equal(r404.status, 404);
  assert.equal((await r404.json()).ok, false);

  // 3. Fail-closed 503 when VPS_ORIGIN_URL or VPS_ORIGIN_SECRET missing
  const rNoUrl = await worker.fetch(new Request('https://scout.example.com/api/health'), { VPS_ORIGIN_SECRET: 'abc' });
  assert.equal(rNoUrl.status, 503);
  assert.equal((await rNoUrl.json()).ok, false);

  const rNoSecret = await worker.fetch(
    new Request('https://scout.example.com/api/health'),
    { VPS_ORIGIN_URL: 'https://origin.example.com' }
  );
  assert.equal(rNoSecret.status, 503);
  assert.equal((await rNoSecret.json()).ok, false);

  // 4. Disallowed HTTP method on /api/* -> 405
  const rPut = await worker.fetch(
    new Request('https://scout.example.com/api/watchlist', { method: 'PUT', body: '{}' }),
    baseEnv
  );
  assert.equal(rPut.status, 405);

  // 5. 2MB request body cap -> 413 (both Content-Length header and streamed body without Content-Length)
  const r413Header = await worker.fetch(
    new Request('https://scout.example.com/api/picks/run', {
      method: 'POST',
      headers: { 'Content-Length': String(2_000_001) },
      body: 'x',
    }),
    baseEnv
  );
  assert.equal(r413Header.status, 413);

  const bigChunk = new Uint8Array(1_100_000);
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(bigChunk);
      controller.enqueue(bigChunk);
      controller.close();
    },
  });
  const r413Stream = await worker.fetch(
    new Request('https://scout.example.com/api/picks/run', {
      method: 'POST',
      body: stream,
      duplex: 'half',
    }),
    baseEnv
  );
  assert.equal(r413Stream.status, 413);

  // 6. Successful /api/* proxy forwarding with origin secret, header allowlist, security headers, and no-store
  let capturedUrl = null;
  let capturedInit = null;
  ctx.fetch = async (url, init) => {
    capturedUrl = String(url);
    capturedInit = init;
    return new Response(JSON.stringify({ ok: true, mode: 'cloud' }), {
      status: 200,
      headers: { 'Content-Type': 'application/json', 'Cache-Control': 'public, max-age=300' },
    });
  };
  const rApi = await worker.fetch(
    new Request('https://scout.example.com/api/picks?market=US', {
      method: 'GET',
      headers: {
        'X-Scout-Passcode': 'my-pass',
        'CF-Connecting-IP': '203.0.113.10',
        'X-Evil-Spoof': 'should-be-dropped',
      },
    }),
    baseEnv
  );
  assert.equal(rApi.status, 200);
  assert.equal(capturedUrl, 'https://origin.example.com/api/picks?market=US');
  assert.equal(capturedInit.headers.get('X-Scout-Origin-Secret'), baseEnv.VPS_ORIGIN_SECRET);
  assert.equal(capturedInit.headers.get('X-Scout-Passcode'), 'my-pass');
  assert.equal(capturedInit.headers.get('CF-Connecting-IP'), '203.0.113.10');
  assert.equal(capturedInit.headers.get('X-Forwarded-Proto'), 'https');
  assert.equal(capturedInit.headers.get('X-Evil-Spoof'), null, 'Unlisted request headers must not be forwarded');
  assert.equal(rApi.headers.get('x-scout-proxy'), 'vps-origin');
  assert.equal(rApi.headers.get('x-spa-etag'), etag, 'Proxied API response must expose X-Spa-Etag');
  assert.equal(rApi.headers.get('cache-control'), 'no-store');
  assert.equal(rApi.headers.get('x-content-type-options'), 'nosniff');
  assert.equal((await rApi.json()).ok, true);

  // 6b. Timeout tiers for slow read endpoints (/api/picks, /api/cn/national_team, /api/picks/ledger >= 45s)
  const timeoutFn = vm.runInContext('timeoutMsForPath', ctx);
  assert.equal(timeoutFn('/api/picks'), 45_000);
  assert.equal(timeoutFn('/api/state'), 45_000);
  assert.equal(timeoutFn('/api/cn/national_team'), 45_000);
  assert.equal(timeoutFn('/api/picks/ledger'), 45_000);
  assert.equal(timeoutFn('/api/picks/run'), 120_000);

  // 7. Upstream network error -> clean JSON 502 (both error and detail fields + X-Spa-Etag)
  ctx.fetch = async () => {
    const err = new Error('connect ETIMEDOUT');
    err.name = 'TimeoutError';
    throw err;
  };
  const r502 = await worker.fetch(new Request('https://scout.example.com/api/health'), baseEnv);
  assert.equal(r502.status, 502);
  assert.equal(r502.headers.get('x-spa-etag'), etag);
  const j502 = await r502.json();
  assert.equal(j502.ok, false);
  assert.ok(j502.error.includes('TimeoutError'));
  assert.equal(j502.detail, j502.error);

  // 8. SPA humanizeText + contract locks + V8 syntax check + spa_html.js byte sync
  const spaHtml = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'index.html'), 'utf8');
  const scriptMatches = [...spaHtml.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  assert.ok(scriptMatches.length > 0, 'Expected inline <script> in frontend/index.html');
  for (let i = 0; i < scriptMatches.length; i++) {
    new vm.Script(scriptMatches[i][1], { filename: `scout-frontend-script-${i}.js` });
  }
  assert.ok(spaHtml.includes('reg.regime === "RISK_ON"'), 'Contract C-02: must check RISK_ON');
  assert.ok(!spaHtml.includes('reg.regime === "OFFENSE"'), 'Contract C-02: must not check OFFENSE');
  assert.ok(spaHtml.includes('STATE.picksData.intraday_radar.elapsed_sec'), 'Contract C-01: top-level intraday_radar.elapsed_sec');
  assert.ok(!spaHtml.includes('<span class="ek-meta mono">LEADING</span>'), 'Contract C-08: no raw LEADING enum in UI');
  assert.ok(spaHtml.includes('id="picksEtfRotationSec"'), 'Phase 3A UI: dedicated etf_top_picks rotation section must exist');
  assert.ok(spaHtml.includes('etf-track-pill'), 'Phase 3A UI: explicit ETF track pill must exist');
  assert.ok(spaHtml.includes('套牢压制 OSR '), 'Phase 3A UI: explicit equity OSR display must exist');
  assert.ok(spaHtml.includes('function formatCritiqueAdjustmentsCn('), 'Phase 3A UI: critique adjustments translator must exist');
  const mHumanize = spaHtml.match(/function humanizeText\(raw\) \{[\s\S]*?\n      \}/);
  assert.ok(mHumanize, 'Expected humanizeText(raw) in frontend/index.html');
  const feCtx = vm.createContext({ RRG_CN: { LEADING: '领涨', IMPROVING: '改善', WEAKENING: '转弱', LAGGING: '滞后', NEUTRAL: '中性' } });
  vm.runInContext(mHumanize[0], feCtx);
  assert.equal(feCtx.humanizeText('NIGHT_SESSION 深V反转 · AI算力链集体修复'), '夜盘 深V反转 · AI算力链集体修复');
  assert.equal(feCtx.humanizeText('23H夜盘 NIGHT_SESSION 回落，PRE_MARKET 观察'), '23H夜盘 回落，盘前 观察');
  assert.equal(feCtx.humanizeText('状态 BELOW_BUY_ZONE_ABOVE_STOP'), '状态 买区下沿 · 贴止损博弈');

  const mActCn = spaHtml.match(/const ACTION_CN = \{[\s\S]*?\n      \};/);
  const mBzCls = spaHtml.match(/function classifyBuyZoneStatus\([\s\S]*?\n      \}/);
  const mBzRes = spaHtml.match(/function resolveCardBuyZoneDisplay\([\s\S]*?\n      \}/);
  assert.ok(mActCn && mBzCls && mBzRes, 'Expected 4-interval buy-zone helpers in frontend/index.html');
  const bzCtx = vm.createContext({});
  vm.runInContext(`${mActCn[0]}\n${mBzCls[0]}\n${mBzRes[0]}`, bzCtx);
  const mrshDisp = bzCtx.resolveCardBuyZoneDisplay({
    conviction_tier: 'A',
    action: 'BUY_NOW',
    action_state: 'IN_BUY_ZONE',
    action_state_label: '已入买区·分批击球',
    trade_plan: { price: 210.65, ideal_buy_low: 211.18, ideal_buy_high: 222.01, stop_loss: 206.51 },
  });
  assert.equal(mrshDisp.zoneStatus, 'BELOW_BUY_ZONE_ABOVE_STOP');
  assert.equal(mrshDisp.actionLabel, '买区下沿 · 贴止损博弈');
  assert.equal(mrshDisp.podSuffix, ' · 下沿博弈');

  const spaJsRaw = fs.readFileSync(WORKER_SPA_PATH, 'utf8');
  const spaJsMatch = spaJsRaw.match(/const\s+INDEX_HTML\s*=\s*("[\s\S]*");\s*\nexport\s+default\s+INDEX_HTML;\s*$/)
    || spaJsRaw.match(/export\s+default\s+("[\s\S]*");\s*$/);
  assert.ok(spaJsMatch, 'Expected INDEX_HTML JSON string in worker/src/spa_html.js');
  assert.equal(JSON.parse(spaJsMatch[1]), spaHtml, 'worker/src/spa_html.js must match frontend/index.html byte-for-byte');

  console.log('PASS: Scout Desk Worker regressions (SPA ETag/304, X-Spa-Etag, 45s timeouts, fail-closed 503, 405, 413 2MB cap, proxy headers, 502, contracts, spa_html sync)');
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
