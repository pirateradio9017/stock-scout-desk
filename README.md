# 筛选台（原个股投研检索台）· Stock Scout Desk

> **定位**：独立本地/云端宽基筛选与个股投研诊断终端（美股 S&P 500 + Nasdaq 100 + 高成长细分龙头 + 97 只全品类/战术 ETF 共 663 只；A 股 沪深 300 + 中证 500 + 中证 1000/科创 100 流动性龙头 + 硬科技专池 + 79 只宽基/行业/跨境/固收 ETF 共 1,025 只；**只研不交易**，绝不连接真实券商下单接口）。直接复用 `quant-research-desk` 的六大机构打法引擎、SEC/新浪 PIT 财报与持久化自选池（`advisor/watchlist.json`），零触碰 `data/raw/`，并与《美股交易台》（`8787`）端口完全隔离。

## 一键启动

- **方式 1（推荐）**：双击 [打开个股投研台.bat](file:///C:/Users/STRIX/.gemini/antigravity/scratch/stock-scout-desk/打开个股投研台.bat)，自动在 `http://127.0.0.1:8799` 启动并在浏览器打开。
- **方式 2（终端启动）**：
  ```powershell
  C:\Users\STRIX\.gemini\antigravity\scratch\quant-research-desk\.venv\Scripts\python.exe C:\Users\STRIX\.gemini\antigravity\scratch\stock-scout-desk\backend\server.py --port 8799
  ```

## 核心功能

1. **全市场即时搜索 + 双向同步自选池**：支持任意美股（如 `CRWD`, `COHR`, `BE`, `SOXL`, `GDXU`, `NVDA`）与 A 股代码/名称检索，页面一键加入或移出 `quant-research-desk/advisor/watchlist.json`。
2. **实时数据、19 大主题实时轮动与大盘水温**：
   - 顶部一行跨资产水温（含 24h `ES=F / NQ=F` 期指 + `SPY / QQQ / SMH / RSP / VIX / 10Y / 黄金` + 当场滤噪领涨主题龙头快捷入口）、实时美股时段标签与基于最新宽基实测广度的大盘气候灯；美股个股与推票自动接入 **24/5 夜盘（Blue Ocean / Bruce ATS）+ 盘前/盘后** 实时价、买卖盘口点差（bps）与跳空风控拦截（不污染日线量价指标）。
   - **交易台同源 19 大美股主题 + 14 大 A 股主题实时轮动引擎（`/api/rotation`）**：美股采用 CNBC 批量主源 + Nasdaq 精准回退 + Robinhood 24/5 夜盘兜底，严格执行以 `SPY` 为锚的 **10 分钟滑动窗口成分对齐**（`>=2` 只同场成交成组、错价 `[0.15x, 3.5x]` 与 `±250%` 熔断）与**三级控噪门禁**；宽基扫描自动补录强势主题池外龙头（零触碰 `quant-research-desk/data/raw/`），纯量子计算等高波事件题材执行 **84 分封顶 + 6% 卫星仓位上限 + 防冲高回落提示**。
3. **交易台融合版：买卖点价格尺 + 顶层组合仓位统筹 + 账户双轨试算**：
   - 顶层组合仓位：结合宏观信用利差、波动率期限结构与全市场广度，动态核定组合建议总仓位（如顺风 `68%–75%` / 震荡精选 `48%–58%` / 逆风防守 `28%–35%`）与机动现金储备；
   - 单票买方角色权重：通过五维真金白银信任分（`0–100`，`A/B/C/D` 四档一票否决硬门控）+ 20 日同源相关性碰撞降仓（`corr >= 0.75`），为入围核心标的分配整数仓位比例与角色徽章（`核心重仓` / `重仓首选` / `晋升主攻` / `卫星博弈` / `底仓对冲` / `突破观察 (0%)` / `0% 规避 / 严禁接刀`），并与实盘账户整股/整手止损预算双轨校核。
4. **高清交互式 K 线图**：90 日蜡烛图，可自由叠加 `BBI`、`EMA20`、`EMA50`、`AVWAP`、买卖参考线与右侧 90 日 OHLCV 筹码分布峰；副图切换成交量 / `MACD(5,15,5)` / `CMF 资金流`。
5. **主线景气 · 估值折价安全垫 · 技术与资金 · DeepSeek 买方二阶推理**：
   - 主线与生态位：全市场自动归集 `M1–M8` 核心产业主线景气分，将候选划分为 `右侧主升`、`错杀回撤`（深幅回撤+估值折价安全垫）、`底部启动`、`防御对冲` 与 `风险警示`（彻底抑制无增长低波防御股虚高霸榜）。
   - 估值与财报安全垫：美股并发核验 Yahoo 远期 PE 与近 5 期历史中位数折价率 + SEC 财报质量；A 股直连腾讯动态/静态 PE、同业中枢折价率与新浪季报现金流含金量。
   - 技术与资金门控：三重硬风控否决门（量价派发否决最高否决权 + 假突破反杀 + 放飞线过热）+ 六大机构打法 + 扣费净盈亏比（美股扣 `20bps` / A 股扣 `25bps` 双边摩擦）。
   - 买方首席合议：配置 `DEEPSEEK_API_KEY` 后自动执行推票组合级买方策略官合议与单股 `deepseek-v4-pro` 五段式交叉研判（`GEMINI_API_KEY` 自动兜底，内置确定性五维买方推理零延迟回退）。
6. **线上 VPS + Cloudflare Worker 常驻部署（与《美股交易台》同构隔离）**：
   - 打包脚本：[pack_vps_bundle.py](file:///C:/Users/STRIX/.gemini/antigravity/scratch/stock-scout-desk/scripts/pack_vps_bundle.py) 生成 `dist/stock-scout-desk-vps.tar.gz`。
   - VPS 安装：[install_vps.sh](file:///C:/Users/STRIX/.gemini/antigravity/scratch/stock-scout-desk/deploy/install_vps.sh) + [stock-scout-desk.service](file:///C:/Users/STRIX/.gemini/antigravity/scratch/stock-scout-desk/deploy/stock-scout-desk.service)（常驻 `/opt/stock-scout-desk`、`127.0.0.1:8799`、Caddy 自动 HTTPS `scout.<IP>.sslip.io`，自动复用同机 `DEEPSEEK_API_KEY`）。
   - Cloudflare Worker 发布：[deploy_worker.py](file:///C:/Users/STRIX/.gemini/antigravity/scratch/stock-scout-desk/scripts/deploy_worker.py) 发布至 `https://stock-scout-desk.pirateradio9017.workers.dev/`，内置 `X-Scout-Origin-Secret` 源站隔离校验与 `SCOUT_PASSCODE` 服务端 `HMAC-SHA256 HttpOnly` 30 天口令锁。
7. **每日定时推票页（全市场精选 + 硬科技专榜 + ETF 专榜 + 底部强势放量）**：
   - 顶部一键切换「每日推票」，每只精选推票自动附带命中打法、基本面/量价依据、红队最弱一环、精确买卖止损位及按 `$500,000 USD` / `¥1,000,000 CNY` 试算的参考股数；点击任意代码直接跳转个股 K 线深度页。
   - **内置北京时间定时调度器**（服务运行期间自动触发，可在页面随时修改保存）：
     - A 股工作日 **`14:50`**（尾盘全天量能定型、缩短 T+1 隔夜暴露；可改为 `14:45` 留更充裕挂单时间）
     - 美股工作日 **`22:00`**（盘前挂单预案）与 **`23:15`**（冬令时开盘 45 分钟避开假动作、量价确认）
   - 如需在未开浏览器窗口时也由系统准时后台产票，可运行一次 [安装每日定时推票.ps1](file:///C:/Users/STRIX/.gemini/antigravity/scratch/stock-scout-desk/安装每日定时推票.ps1) 注册 Windows 计划任务。
