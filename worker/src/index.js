import INDEX_HTML from "./spa_html.js";

const SECURITY_HEADERS = {
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "strict-origin-when-cross-origin",
};

const CACHE_CONTROL_HTML = "public, max-age=0, must-revalidate";
const ALLOWED_METHODS = new Set(["GET", "HEAD", "POST", "DELETE", "OPTIONS"]);
const MAX_REQUEST_BODY_BYTES = 2_000_000;

let cachedHtmlEtag = null;

function fnv1aHex(str) {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= (c + i) & 0xffff;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return `${str.length.toString(16)}-${(h1 >>> 0).toString(16).padStart(8, "0")}${(h2 >>> 0).toString(16).padStart(8, "0")}`;
}

function getHtmlEtag() {
  if (!cachedHtmlEtag) {
    cachedHtmlEtag = `W/"scout-html-${fnv1aHex(String(INDEX_HTML || ""))}"`;
  }
  return cachedHtmlEtag;
}

function normalizeEtagValue(tag) {
  const trimmed = String(tag || "").trim();
  return trimmed.startsWith("W/") || trimmed.startsWith("w/") ? trimmed.slice(2).trim() : trimmed;
}

function etagMatches(ifNoneMatchHeader, etag) {
  if (!ifNoneMatchHeader || !etag) return false;
  const raw = String(ifNoneMatchHeader).trim();
  if (raw === "*") return true;
  const target = normalizeEtagValue(etag);
  return raw.split(",").some((part) => normalizeEtagValue(part) === target);
}

function jsonError(status, error) {
  return new Response(JSON.stringify({ ok: false, error, detail: error }), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Spa-Etag": getHtmlEtag(),
      ...SECURITY_HEADERS,
    },
  });
}

function timeoutMsForPath(pathname) {
  if (pathname === "/api/picks/run") return 120_000;
  if (pathname === "/api/ai_reason") return 105_000;
  if (pathname === "/api/picks" || pathname === "/api/state" || pathname === "/api/cn/national_team" || pathname === "/api/picks/ledger") return 45_000;
  if (pathname === "/api/news/translate") return 45_000;
  if (pathname.startsWith("/api/stock/")) return 40_000;
  return 25_000;
}

async function proxyToVpsOrigin(request, env, reqUrl) {
  const originRaw = String(env?.VPS_ORIGIN_URL || "").trim().replace(/\/+$/, "");
  if (!originRaw) {
    return jsonError(503, "VPS_ORIGIN_URL 未配置，请先完成 VPS 部署并绑定源站地址。");
  }
  if (!ALLOWED_METHODS.has(request.method)) {
    return jsonError(405, "Method Not Allowed");
  }

  const targetUrl = `${originRaw}${reqUrl.pathname}${reqUrl.search}`;
  const fwdHeaders = new Headers();
  for (const name of ["Accept", "Content-Type", "Cookie", "If-None-Match", "X-Scout-Passcode"]) {
    const val = request.headers.get(name);
    if (val) fwdHeaders.set(name, val);
  }
  const clientIp = request.headers.get("CF-Connecting-IP");
  if (clientIp) fwdHeaders.set("CF-Connecting-IP", clientIp);
  fwdHeaders.set("X-Forwarded-Proto", "https");

  const originSecret = String(env?.VPS_ORIGIN_SECRET || "").trim();
  if (!originSecret && String(env?.ALLOW_INSECURE_NO_ORIGIN_SECRET || "") !== "1") {
    return jsonError(503, "VPS_ORIGIN_SECRET 未配置，边缘代理拒绝匿名转发至源站。");
  }
  if (originSecret) {
    fwdHeaders.set("X-Scout-Origin-Secret", originSecret);
  }

  const timeoutMs = timeoutMsForPath(reqUrl.pathname);
  try {
    const init = {
      method: request.method,
      headers: fwdHeaders,
      redirect: "manual",
    };
    if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
      init.signal = AbortSignal.timeout(timeoutMs);
    }
    if (request.method === "POST" || request.method === "DELETE") {
      const clHeader = request.headers.get("Content-Length");
      if (clHeader !== null) {
        const clNum = Number(clHeader);
        if (Number.isFinite(clNum) && clNum > MAX_REQUEST_BODY_BYTES) {
          return jsonError(413, "请求体超过 2MB 边缘安全上限");
        }
      }
      if (request.body) {
        const reader = request.body.getReader();
        const chunks = [];
        let totalBytes = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value) {
            totalBytes += value.byteLength;
            if (totalBytes > MAX_REQUEST_BODY_BYTES) {
              try {
                await reader.cancel();
              } catch (_) {}
              return jsonError(413, "请求体超过 2MB 边缘安全上限");
            }
            chunks.push(value);
          }
        }
        if (totalBytes > 0) {
          const merged = new Uint8Array(totalBytes);
          let offset = 0;
          for (const ch of chunks) {
            merged.set(ch, offset);
            offset += ch.byteLength;
          }
          init.body = merged.buffer;
        }
      }
    }

    const upstream = await fetch(targetUrl, init);
    const outHeaders = new Headers(upstream.headers);
    for (const [k, v] of Object.entries(SECURITY_HEADERS)) outHeaders.set(k, v);
    outHeaders.set("Cache-Control", "no-store");
    outHeaders.set("X-Scout-Proxy", "vps-origin");
    outHeaders.set("X-Spa-Etag", getHtmlEtag());

    return new Response(request.method === "HEAD" || upstream.status === 304 ? null : upstream.body, {
      status: upstream.status,
      headers: outHeaders,
    });
  } catch (err) {
    return jsonError(502, `VPS 源站暂不可达 (${err?.name || "error"})`);
  }
}

export default {
  async fetch(request, env) {
    try {
      const url = new URL(request.url);
      const path = url.pathname;

      if (request.method === "OPTIONS") {
        return new Response(null, { status: 204, headers: SECURITY_HEADERS });
      }

      if (path === "/" || path === "/index.html") {
        if (request.method !== "GET" && request.method !== "HEAD") {
          return jsonError(405, "Method Not Allowed");
        }
        const htmlEtag = getHtmlEtag();
        const headers = {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": CACHE_CONTROL_HTML,
          "ETag": htmlEtag,
          "X-Spa-Etag": htmlEtag,
          "X-Frame-Options": "SAMEORIGIN",
          "X-Scout-Edge": "SPA-HIT",
          ...SECURITY_HEADERS,
        };
        if (etagMatches(request.headers.get("If-None-Match"), htmlEtag)) {
          headers["X-Scout-Edge"] = "SPA-304";
          return new Response(null, { status: 304, headers });
        }
        return new Response(request.method === "HEAD" ? null : INDEX_HTML, { status: 200, headers });
      }

      if (path === "/favicon.ico") {
        return new Response(null, { status: 204, headers: SECURITY_HEADERS });
      }

      if (path.startsWith("/api/")) {
        return await proxyToVpsOrigin(request, env, url);
      }

      return jsonError(404, "Not Found");
    } catch (_) {
      return jsonError(500, "Internal Server Error");
    }
  },
};
