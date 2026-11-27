// Self-contained zero-CDN Control Center Web UI for `llm-engine-5090 router` (served at `GET /ui`).
// Features:
// - Live RTX 5090 VRAM gauge, queue depth, prefix cache & hot-swap telemetry (2s non-blocking poll)
// - One-click Exclusive Max-Speed (Hot-Swap) vs Simultaneous Dual-Model (Co-Resident) switcher
// - Per-model Load/Swap/Unload + full option tuning (mode, kv, swa_kv, ctx, embed_on_host, offload_layers, MTP, effort, sampling, ablation)
// - Interactive Streaming Playground with Single Model & Side-by-Side Dual Compare modes

pub const favicon_svg: []const u8 =
    \\<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
    \\  <defs>
    \\    <radialGradient id="bg" cx="50%" cy="24%" r="72%">
    \\      <stop offset="0%" stop-color="#142a4e"/>
    \\      <stop offset="100%" stop-color="#0a0f1b"/>
    \\    </radialGradient>
    \\    <linearGradient id="rim" x1="0%" y1="0%" x2="100%" y2="100%">
    \\      <stop offset="0%" stop-color="#38bdf8"/>
    \\      <stop offset="100%" stop-color="#818cf8"/>
    \\    </linearGradient>
    \\  </defs>
    \\  <rect x="3" y="3" width="58" height="58" rx="14" fill="url(#bg)" stroke="url(#rim)" stroke-width="2.2"/>
    \\  <g stroke="#38bdf8" stroke-width="2" stroke-linecap="round" opacity="0.8">
    \\    <line x1="20" y1="9" x2="20" y2="14"/><line x1="28" y1="9" x2="28" y2="14"/><line x1="36" y1="9" x2="36" y2="14"/><line x1="44" y1="9" x2="44" y2="14"/>
    \\    <line x1="20" y1="50" x2="20" y2="55"/><line x1="28" y1="50" x2="28" y2="55"/><line x1="36" y1="50" x2="36" y2="55"/><line x1="44" y1="50" x2="44" y2="55"/>
    \\  </g>
    \\  <g stroke="#818cf8" stroke-width="2" stroke-linecap="round" opacity="0.8">
    \\    <line x1="9" y1="20" x2="14" y2="20"/><line x1="9" y1="28" x2="14" y2="28"/><line x1="9" y1="36" x2="14" y2="36"/><line x1="9" y1="44" x2="14" y2="44"/>
    \\    <line x1="50" y1="20" x2="55" y2="20"/><line x1="50" y1="28" x2="55" y2="28"/><line x1="50" y1="36" x2="55" y2="36"/><line x1="50" y1="44" x2="55" y2="44"/>
    \\  </g>
    \\  <rect x="14" y="14" width="36" height="36" rx="7" fill="#0f182c" stroke="#38bdf8" stroke-width="2"/>
    \\  <polygon points="35,18 24,33 32,33 28.5,46 40.5,30.5 32.5,30.5" fill="#38efd2"/>
    \\  <circle cx="19.5" cy="19.5" r="2.6" fill="#38bdf8"/>
    \\  <circle cx="44.5" cy="44.5" r="2.6" fill="#a78bfa"/>
    \\</svg>
;

pub const html: []const u8 =
    \\<!DOCTYPE html>
    \\<html lang="en">
    \\<head>
    \\<meta charset="UTF-8">
    \\<meta name="viewport" content="width=device-width,initial-scale=1">
    \\<title>llm-engine-5090 · Control Center</title>
    \\<link rel="icon" type="image/svg+xml" href="/favicon.svg">
    \\<style>
    \\:root{
    \\  --bg:#0b0f17;--surface:#121826;--surface2:#182133;--border:#26324a;
    \\  --text:#e6edf7;--muted:#8b9bb8;--accent:#38bdf8;--accent2:#818cf8;
    \\  --green:#22c55e;--amber:#f59e0b;--red:#ef4444;--r:12px;
    \\  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    \\}
    \\*{box-sizing:border-box}
    \\body{margin:0;background:radial-gradient(1200px 500px at 50% -120px,#17233b 0%,var(--bg) 62%);
    \\  color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;font-size:14px;line-height:1.45}
    \\.wrap{max-width:1420px;margin:0 auto;padding:18px 20px 56px}
    \\header{display:flex;flex-wrap:wrap;gap:14px;align-items:center;justify-content:space-between;
    \\  background:var(--surface);border:1px solid var(--border);border-radius:var(--r);padding:14px 18px;margin-bottom:14px}
    \\.brand{display:flex;align-items:center;gap:10px}
    \\.dot{width:10px;height:10px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green)}
    \\h1{margin:0;font-size:17px;font-weight:700;letter-spacing:-.01em}
    \\.sub{color:var(--muted);font-size:12px}
    \\.vram-box{min-width:290px;flex:1;max-width:440px}
    \\.vram-top{display:flex;justify-content:space-between;font-size:12px;margin-bottom:5px;font-family:var(--mono)}
    \\.bar{height:10px;background:#0d1320;border:1px solid var(--border);border-radius:999px;overflow:hidden}
    \\.bar-fill{height:100%;width:0%;background:var(--green);transition:width .35s ease,background .35s ease}
    \\.pills{display:flex;flex-wrap:wrap;gap:7px;align-items:center}
    \\.pill{background:var(--surface2);border:1px solid var(--border);border-radius:999px;padding:4px 10px;font-size:12px;font-family:var(--mono);color:var(--muted)}
    \\.pill b{color:var(--text)}
    \\.pill.ok{border-color:#1d4e34;color:#86efac;background:#0e261a}
    \\.pill.dual{border-color:#3730a3;color:#c7d2fe;background:#1e1b4b}
    \\.pill.warn{border-color:#78350f;color:#fcd34d;background:#2a1a08}
    \\.ctrl-bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;
    \\  background:var(--surface);border:1px solid var(--border);border-radius:var(--r);padding:12px 16px;margin-bottom:16px}
    \\.btn-group{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
    \\button{cursor:pointer;border:1px solid var(--border);background:var(--surface2);color:var(--text);
    \\  padding:7px 13px;border-radius:8px;font-size:13px;font-weight:600;transition:all .15s}
    \\button:hover:not(:disabled){border-color:var(--accent);background:#1d2a42}
    \\button:disabled{opacity:.5;cursor:not-allowed}
    \\button.primary{background:linear-gradient(135deg,#0284c7,#4f46e5);border-color:#38bdf8;color:#fff}
    \\button.primary:hover:not(:disabled){filter:brightness(1.12)}
    \\button.dual-btn{background:linear-gradient(135deg,#4f46e5,#7c3aed);border-color:#a78bfa;color:#fff}
    \\button.danger{border-color:#7f1d1d;color:#fca5a5;background:#261014}
    \\button.danger:hover:not(:disabled){border-color:var(--red);background:#3a1318}
    \\button.sm{padding:5px 10px;font-size:12px}
    \\.toggle{display:inline-flex;align-items:center;gap:7px;font-size:13px;color:var(--text);cursor:pointer;user-select:none}
    \\.toggle input{accent-color:var(--accent);width:16px;height:16px;cursor:pointer}
    \\.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px;margin-bottom:18px}
    \\@media(max-width:960px){.grid{grid-template-columns:1fr}}
    \\.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--r);padding:16px;display:flex;flex-direction:column;gap:12px}
    \\.card.loaded{border-color:#22c55e66;box-shadow:0 0 0 1px #22c55e22 inset}
    \\.card-hd{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
    \\.card-title{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
    \\.card-title h2{margin:0;font-size:16px}
    \\.badge{font-size:11px;font-family:var(--mono);padding:2px 8px;border-radius:999px;border:1px solid var(--border);text-transform:uppercase}
    \\.badge.on{background:#0e2a1b;border-color:#16a34a;color:#4ade80}
    \\.badge.off{background:#191f2e;border-color:#334155;color:var(--muted)}
    \\.badge.arch{background:#172554;border-color:#3b82f6;color:#93c5fd}
    \\.stats{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}
    \\@media(max-width:600px){.stats{grid-template-columns:repeat(2,1fr)}}
    \\.stat{background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:7px 9px}
    \\.stat .k{font-size:11px;color:var(--muted)}
    \\.stat .v{font-size:13px;font-weight:700;font-family:var(--mono)}
    \\.form-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
    \\@media(max-width:640px){.form-grid{grid-template-columns:repeat(2,1fr)}}
    \\.fld{display:flex;flex-direction:column;gap:4px}
    \\.fld label{font-size:11px;color:var(--muted);display:flex;justify-content:space-between}
    \\.fld select,.fld input[type=number],.fld input[type=text],textarea{
    \\  background:#0d1320;border:1px solid var(--border);color:var(--text);border-radius:7px;padding:6px 8px;font-size:13px;font-family:var(--mono)}
    \\.fld input[type=range]{width:100%;accent-color:var(--accent)}
    \\.fld.span2{grid-column:span 2}
    \\.fld.span3{grid-column:span 3}
    \\.chk-row{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:4px 0}
    \\.est-row{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;
    \\  background:#0d1320;border:1px solid var(--border);border-radius:8px;padding:8px 11px;font-size:12px;font-family:var(--mono)}
    \\.dirty-tag{color:var(--amber);font-size:11px;font-weight:600;display:none}
    \\.dirty-tag.show{display:inline}
    \\.pg{background:var(--surface);border:1px solid var(--border);border-radius:var(--r);padding:16px}
    \\.pg-hd{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:12px}
    \\.pg-inputs{display:grid;grid-template-columns:1fr 140px;gap:10px;margin-bottom:10px}
    \\@media(max-width:720px){.pg-inputs{grid-template-columns:1fr}}
    \\textarea{width:100%;min-height:74px;resize:vertical;font-family:inherit}
    \\.panes{display:grid;grid-template-columns:1fr;gap:12px;margin-top:12px}
    \\.panes.dual{grid-template-columns:repeat(2,minmax(0,1fr))}
    \\@media(max-width:900px){.panes.dual{grid-template-columns:1fr}}
    \\.pane{background:#0d1320;border:1px solid var(--border);border-radius:10px;padding:12px;min-height:180px;display:flex;flex-direction:column;gap:8px}
    \\.pane-hd{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;border-bottom:1px solid var(--border);padding-bottom:7px;font-size:12px;font-family:var(--mono)}
    \\details.think{background:#121a2b;border:1px solid #24314a;border-radius:7px;padding:6px 10px;font-size:12px;color:var(--muted)}
    \\details.think summary{cursor:pointer;font-weight:600;color:#93c5fd}
    \\details.think pre{white-space:pre-wrap;margin:6px 0 0;font-family:var(--mono);font-size:11.5px;max-height:220px;overflow:auto}
    \\.out{white-space:pre-wrap;word-break:break-word;font-size:13.5px;flex:1}
    \\#toast{position:fixed;right:18px;bottom:18px;max-width:420px;z-index:99;display:flex;flex-direction:column;gap:8px}
    \\.tmsg{background:#141e33;border:1px solid var(--accent);color:var(--text);padding:10px 14px;border-radius:10px;
    \\  box-shadow:0 8px 24px rgba(0,0,0,.45);font-size:13px}
    \\.tmsg.err{border-color:var(--red);color:#fecaca}
    \\</style>
    \\</head>
    \\<body>
    \\<div class="wrap">
    \\  <header>
    \\    <div class="brand">
    \\      <img src="/favicon.svg" alt="llm-engine-5090" width="34" height="34" style="border-radius:8px;flex-shrink:0">
    \\      <span class="dot" id="hdr-dot"></span>
    \\      <div>
    \\        <h1>llm-engine-5090 · Control Center</h1>
    \\        <div class="sub" id="hdr-sub">RTX 5090 Blackwell · Single-Endpoint Multi-Model Router</div>
    \\      </div>
    \\    </div>
    \\    <div class="vram-box">
    \\      <div class="vram-top">
    \\        <span id="vram-label">VRAM: -- / -- MiB</span>
    \\        <span id="vram-free">Free: -- MiB</span>
    \\      </div>
    \\      <div class="bar"><div class="bar-fill" id="vram-fill"></div></div>
    \\    </div>
    \\    <div class="pills">
    \\      <span class="pill" id="pill-mode">Mode: <b>--</b></span>
    \\      <span class="pill" id="pill-queue">Queue: <b>0</b></span>
    \\      <span class="pill" id="pill-swaps">Swaps: <b>0</b></span>
    \\      <span class="pill" id="pill-up">Up: <b>0s</b></span>
    \\    </div>
    \\  </header>
    \\
    \\  <div class="ctrl-bar">
    \\    <div class="btn-group">
    \\      <button class="primary" id="btn-preset-ex" onclick="applyPreset('exclusive_max',false)">Exclusive Max-Speed (Hot-Swap)</button>
    \\      <button class="dual-btn" id="btn-preset-dual" onclick="applyPreset('dual_simultaneous',true)">Simultaneous Dual-Model (Load Both)</button>
    \\      <label class="toggle"><input type="checkbox" id="chk-cores" onchange="toggleCoResident(this.checked)"> Co-Resident Mode</label>
    \\    </div>
    \\    <div class="btn-group">
    \\      <button class="sm" onclick="copyText(location.origin + '/v1','OpenAI Base URL')">Copy API URL</button>
    \\      <button class="sm" onclick="loadAll()">Load All</button>
    \\      <button class="sm" onclick="clearCache()">Clear Prefix Cache</button>
    \\      <button class="sm danger" onclick="unloadModel('')">Unload All</button>
    \\    </div>
    \\  </div>
    \\
    \\  <div id="est-banner" class="est-row" style="margin-bottom:14px;display:none"></div>
    \\  <div class="grid" id="cards"></div>
    \\
    \\  <section class="pg">
    \\    <div class="pg-hd">
    \\      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
    \\        <h2 style="margin:0;font-size:16px">Streaming Chat Playground</h2>
    \\        <label class="toggle"><input type="radio" name="pgmode" value="single" checked onchange="setPgMode('single')"> Single Model</label>
    \\        <label class="toggle"><input type="radio" name="pgmode" value="dual" onchange="setPgMode('dual')"> Side-by-Side Dual Compare</label>
    \\        <select id="pg-model" style="background:#0d1320;border:1px solid var(--border);color:var(--text);border-radius:7px;padding:5px 8px;font-family:var(--mono)"></select>
    \\      </div>
    \\      <div class="btn-group">
    \\        <button class="primary" id="btn-send" onclick="runPlayground()">Send</button>
    \\        <button class="danger sm" id="btn-stop" onclick="stopPlayground()" disabled>Stop</button>
    \\      </div>
    \\    </div>
    \\    <div class="pg-inputs">
    \\      <textarea id="pg-prompt" placeholder="Enter prompt... (Ctrl+Enter to send)">Explain in 3 concise bullets why Blackwell sm_120a NVFP4 + speculative decoding shines on RTX 5090.</textarea>
    \\      <div style="display:flex;flex-direction:column;gap:8px">
    \\        <div class="fld"><label>max_tokens</label><input type="number" id="pg-maxtok" value="256" min="16" max="8192"></div>
    \\        <div class="fld"><label>effort override</label>
    \\          <select id="pg-effort"><option value="">(route default)</option><option value="none">none</option><option value="low">low</option><option value="medium">medium</option><option value="high">high</option></select>
    \\        </div>
    \\      </div>
    \\    </div>
    \\    <div class="panes" id="pg-panes"></div>
    \\  </section>
    \\</div>
    \\<div id="toast"></div>
    \\<script>
    \\let lastData = null;
    \\const dirtyRoutes = new Set();
    \\const formDrafts = {};
    \\let pgMode = 'single';
    \\let aborters = [];
    \\
    \\function toast(msg, isErr=false){
    \\  const box = document.getElementById('toast');
    \\  const el = document.createElement('div');
    \\  el.className = 'tmsg' + (isErr ? ' err' : '');
    \\  el.textContent = msg;
    \\  box.appendChild(el);
    \\  setTimeout(()=>{ el.remove(); }, 4500);
    \\}
    \\
    \\function copyText(val, label){
    \\  navigator.clipboard?.writeText(val).then(()=>toast(`Copied ${label}: ${val}`)).catch(()=>toast(`${label}: ${val}`));
    \\}
    \\
    \\function fmtUp(s){
    \\  s = Math.max(0, Math.floor(s||0));
    \\  const h = Math.floor(s/3600), m = Math.floor((s%3600)/60), sec = s%60;
    \\  return h ? `${h}h ${m}m` : (m ? `${m}m ${sec}s` : `${sec}s`);
    \\}
    \\
    \\function estRouteGiB(r){
    \\  const ctxK = (Number(r.ctx)||32768)/1024;
    \\  const kvMult = r.kv==='bf16' ? 4.0 : (r.kv==='fp8' ? 2.0 : 1.0);
    \\  if(r.arch==='inkling2'){
    \\    let w = (r.mode==='exact' ? 18.6 : 16.9);
    \\    if(r.embed_on_host) w -= 0.86;
    \\    const off = Number(r.offload_layers)||0;
    \\    const mx = Math.min(off, 4), nv = Math.max(0, off - 4);
    \\    w -= mx * 1.02 + nv * 0.50;
    \\    const swa = (r.swa_kv==='bf16' ? 0.34 : (r.swa_kv==='fp8' ? 0.18 : 0.10));
    \\    const glob = 0.011 * ctxK * kvMult;
    \\    return Math.max(2.0, w + swa + glob + 0.55);
    \\  } else if(r.arch==='raon1'){
    \\    let w = (r.mode==='exact' ? 29.2 : 26.95);
    \\    const mla = 0.004 * ctxK * (r.kv==='bf16' ? 2.0 : 1.0);
    \\    return w + mla + 0.65;
    \\  } else {
    \\    let w = 18.6;
    \\    if(r.embed_on_host) w -= 2.59;
    \\    const off = Number(r.offload_layers)||0;
    \\    w -= off * 0.135;
    \\    const kv = 0.020 * ctxK * kvMult;
    \\    return Math.max(3.0, w + kv + 0.70);
    \\  }
    \\}
    \\
    \\async function apiPost(url, payload){
    \\  const r = await fetch(url, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload||{})});
    \\  const txt = await r.text();
    \\  let j = {};
    \\  try{ j = JSON.parse(txt); }catch(_){ j = {raw:txt}; }
    \\  if(!r.ok) throw new Error(j.error?.message || `HTTP ${r.status}`);
    \\  return j;
    \\}
    \\
    \\async function applyPreset(preset, loadAllFlag){
    \\  toast(`Applying preset "${preset}"${loadAllFlag?' (loading models, may take ~20-35s)...':''}`);
    \\  try{
    \\    const res = await apiPost('/v1/router/preset', {preset, load_all: !!loadAllFlag});
    \\    dirtyRoutes.clear();
    \\    toast(`Preset applied: ${res.preset || preset}`);
    \\    await poll();
    \\  }catch(e){ toast('Preset failed: '+e.message, true); }
    \\}
    \\
    \\async function toggleCoResident(enabled){
    \\  try{
    \\    await apiPost('/v1/router/config', {co_resident: !!enabled});
    \\    toast(`Co-Resident Mode: ${enabled ? 'ON' : 'OFF'}`);
    \\    await poll();
    \\  }catch(e){ toast('Config failed: '+e.message, true); }
    \\}
    \\
    \\async function loadModel(id){
    \\  toast(`Loading ${id}...`);
    \\  try{
    \\    const r = await apiPost('/v1/router/preload', {model: id});
    \\    toast(`Loaded ${r.model || id} in ${((r.load_ms||0)/1000).toFixed(1)}s`);
    \\    await poll();
    \\  }catch(e){ toast(`Load ${id} failed: `+e.message, true); }
    \\}
    \\
    \\async function loadAll(){
    \\  if(!lastData) return;
    \\  for(const r of lastData.routes){
    \\    if(!r.loaded) await loadModel(r.id);
    \\  }
    \\}
    \\
    \\async function unloadModel(id){
    \\  try{
    \\    await apiPost('/v1/router/unload', id ? {model: id} : {});
    \\    toast(id ? `Unloaded ${id}` : 'Unloaded all models');
    \\    await poll();
    \\  }catch(e){ toast('Unload failed: '+e.message, true); }
    \\}
    \\
    \\async function clearCache(){
    \\  try{
    \\    await apiPost('/v1/router/cache/clear', {});
    \\    toast('Cleared prefix caches');
    \\    await poll();
    \\  }catch(e){ toast('Clear cache failed: '+e.message, true); }
    \\}
    \\
    \\function readCardForm(id){
    \\  const p = id.replace(/[^a-zA-Z0-9_-]/g,'_');
    \\  const g = k => document.getElementById(`f_${p}_${k}`);
    \\  return {
    \\    model: id,
    \\    mode: g('mode')?.value,
    \\    kv: g('kv')?.value,
    \\    swa_kv: g('swa_kv')?.value,
    \\    ctx: Number(g('ctx')?.value || 32768),
    \\    embed_on_host: !!g('embed_on_host')?.checked,
    \\    offload_layers: Number(g('offload_layers')?.value || 0),
    \\    use_mtp: !!g('use_mtp')?.checked,
    \\    mtp_k: Number(g('mtp_k')?.value || 4),
    \\    effort: g('effort')?.value || 'medium',
    \\    temperature: Number(g('temperature')?.value || 0.7),
    \\    top_p: Number(g('top_p')?.value || 0.95),
    \\    top_k: Number(g('top_k')?.value || 20),
    \\    ablation_enabled: !!g('ablation_enabled')?.checked,
    \\  };
    \\}
    \\
    \\function onFieldChange(id){
    \\  dirtyRoutes.add(id);
    \\  formDrafts[id] = readCardForm(id);
    \\  const p = id.replace(/[^a-zA-Z0-9_-]/g,'_');
    \\  const dt = document.getElementById(`dirty_${p}`);
    \\  if(dt) dt.classList.add('show');
    \\  const offV = document.getElementById(`offv_${p}`);
    \\  if(offV) offV.textContent = formDrafts[id].offload_layers + 'L';
    \\  updateEstimates();
    \\}
    \\
    \\async function saveRoute(id, reload){
    \\  const cfg = readCardForm(id);
    \\  cfg.reload = !!reload;
    \\  toast(`${reload ? 'Applying & reloading' : 'Saving'} ${id}...`);
    \\  try{
    \\    await apiPost('/v1/router/config', cfg);
    \\    dirtyRoutes.delete(id);
    \\    delete formDrafts[id];
    \\    toast(`${id} ${reload ? 'reloaded' : 'config saved'}`);
    \\    await poll();
    \\  }catch(e){ toast(`Save ${id} failed: `+e.message, true); }
    \\}
    \\
    \\function updateEstimates(){
    \\  if(!lastData) return;
    \\  let sum = 0;
    \\  for(const r of lastData.routes){
    \\    const cur = formDrafts[r.id] ? {...r, ...formDrafts[r.id]} : r;
    \\    const est = estRouteGiB(cur);
    \\    sum += est;
    \\    const p = r.id.replace(/[^a-zA-Z0-9_-]/g,'_');
    \\    const el = document.getElementById(`est_${p}`);
    \\    if(el) el.textContent = `Est. VRAM: ~${est.toFixed(2)} GiB`;
    \\  }
    \\  const b = document.getElementById('est-banner');
    \\  if(lastData.routes.length > 1){
    \\    b.style.display = 'flex';
    \\    const ok = sum <= 28.8;
    \\    b.innerHTML = `<span>Combined Dual-Model Estimate: <b style="color:${ok?'var(--green)':'var(--red)'}">${sum.toFixed(2)} GiB</b> / ~28.8 GiB usable RTX 5090 VRAM</span>`
    \\      + `<span style="color:${ok?'#86efac':'#fca5a5'}">${ok ? 'FITS SIMULTANEOUSLY (0s switch)' : 'Increase offload_layers or lower ctx to fit both!'}</span>`;
    \\  }
    \\}
    \\
    \\function renderCards(data){
    \\  const host = document.getElementById('cards');
    \\  const existingIds = [...host.querySelectorAll('.card')].map(c=>c.dataset.id).join(',');
    \\  const nextIds = data.routes.map(r=>r.id).join(',');
    \\  if(existingIds !== nextIds){
    \\    host.innerHTML = '';
    \\    const sel = document.getElementById('pg-model');
    \\    sel.innerHTML = '';
    \\    for(const r of data.routes){
    \\      const opt = document.createElement('option');
    \\      opt.value = r.id; opt.textContent = r.id;
    \\      sel.appendChild(opt);
    \\      const p = r.id.replace(/[^a-zA-Z0-9_-]/g,'_');
    \\      const maxOff = r.arch==='inkling2' ? 24 : (r.arch==='raon1' ? 0 : 64);
    \\      const card = document.createElement('div');
    \\      card.className = 'card';
    \\      card.dataset.id = r.id;
    \\      card.innerHTML = `
    \\        <div class="card-hd">
    \\          <div class="card-title">
    \\            <h2>${r.id}</h2>
    \\            <span class="badge arch">${r.arch}</span>
    \\            <span class="badge off" id="st_${p}">UNLOADED</span>
    \\            <span class="dirty-tag" id="dirty_${p}">● unsaved</span>
    \\          </div>
    \\          <div class="btn-group">
    \\            <button class="sm primary" onclick="loadModel('${r.id}')">Load / Swap</button>
    \\            <button class="sm danger" onclick="unloadModel('${r.id}')">Unload</button>
    \\          </div>
    \\        </div>
    \\        <div class="sub" id="al_${p}">Aliases: ${(r.aliases||[]).join(', ')}</div>
    \\        <div class="stats">
    \\          <div class="stat"><div class="k">Requests</div><div class="v" id="m_req_${p}">0</div></div>
    \\          <div class="stat"><div class="k">Avg Lat</div><div class="v" id="m_avg_${p}">0ms</div></div>
    \\          <div class="stat"><div class="k">Last Load</div><div class="v" id="m_ld_${p}">0ms</div></div>
    \\          <div class="stat"><div class="k">Prefix Hits</div><div class="v" id="m_ph_${p}">--</div></div>
    \\          <div class="stat"><div class="k">Errors</div><div class="v" id="m_err_${p}">0</div></div>
    \\        </div>
    \\        <div class="form-grid">
    \\          <div class="fld"><label>Mode</label>
    \\            <select id="f_${p}_mode" onchange="onFieldChange('${r.id}')"><option value="fp8">fp8</option><option value="exact">exact</option></select>
    \\          </div>
    \\          <div class="fld"><label>Global KV</label>
    \\            <select id="f_${p}_kv" onchange="onFieldChange('${r.id}')"><option value="q4">q4</option><option value="fp8">fp8</option><option value="bf16">bf16</option></select>
    \\          </div>
    \\          <div class="fld" style="${r.arch==='inkling2'?'':'opacity:.45'}"><label>SWA KV</label>
    \\            <select id="f_${p}_swa_kv" ${r.arch==='inkling2'?'':'disabled'} onchange="onFieldChange('${r.id}')"><option value="bf16">bf16</option><option value="fp8">fp8</option><option value="q4">q4</option></select>
    \\          </div>
    \\          <div class="fld"><label>Context</label>
    \\            <select id="f_${p}_ctx" onchange="onFieldChange('${r.id}')">
    \\              <option value="16384">16K</option><option value="32768">32K</option><option value="65536">64K</option>
    \\              <option value="131072">128K</option><option value="262144">256K</option><option value="524288">512K</option>
    \\            </select>
    \\          </div>
    \\          <div class="fld"><label>Effort</label>
    \\            <select id="f_${p}_effort" onchange="onFieldChange('${r.id}')">
    \\              <option value="none">none</option><option value="low">low</option><option value="medium">medium</option><option value="high">high</option><option value="xhigh">xhigh</option><option value="max">max</option>
    \\            </select>
    \\          </div>
    \\          <div class="fld"><label>MTP Draft K</label>
    \\            <input type="number" id="f_${p}_mtp_k" min="0" max="8" value="4" onchange="onFieldChange('${r.id}')">
    \\          </div>
    \\          <div class="fld"><label>Temp</label><input type="number" step="0.05" min="0" max="2" id="f_${p}_temperature" onchange="onFieldChange('${r.id}')"></div>
    \\          <div class="fld"><label>Top-P</label><input type="number" step="0.01" min="0.05" max="1" id="f_${p}_top_p" onchange="onFieldChange('${r.id}')"></div>
    \\          <div class="fld"><label>Top-K</label><input type="number" min="0" max="200" id="f_${p}_top_k" onchange="onFieldChange('${r.id}')"></div>
    \\          <div class="fld span3">
    \\            <label><span>Host Offload Layers (0..${maxOff})</span><b id="offv_${p}">0L</b></label>
    \\            <input type="range" id="f_${p}_offload_layers" min="0" max="${maxOff}" value="0" oninput="onFieldChange('${r.id}')">
    \\          </div>
    \\        </div>
    \\        <div class="chk-row">
    \\          <label class="toggle"><input type="checkbox" id="f_${p}_embed_on_host" onchange="onFieldChange('${r.id}')"> Embed on Host RAM</label>
    \\          <label class="toggle"><input type="checkbox" id="f_${p}_use_mtp" onchange="onFieldChange('${r.id}')"> Speculative MTP</label>
    \\          <label class="toggle"><input type="checkbox" id="f_${p}_ablation_enabled" onchange="onFieldChange('${r.id}')"> Ablation</label>
    \\        </div>
    \\        <div class="est-row">
    \\          <span id="est_${p}">Est. VRAM: --</span>
    \\          <div class="btn-group">
    \\            <button class="sm" onclick="saveRoute('${r.id}',false)">Save Only</button>
    \\            <button class="sm primary" onclick="saveRoute('${r.id}',true)">Apply & Reload</button>
    \\          </div>
    \\        </div>`;
    \\      host.appendChild(card);
    \\    }
    \\    renderPgPanes();
    \\  }
    \\  for(const r of data.routes){
    \\    const p = r.id.replace(/[^a-zA-Z0-9_-]/g,'_');
    \\    const card = host.querySelector(`.card[data-id="${r.id}"]`);
    \\    if(card) card.classList.toggle('loaded', !!r.loaded);
    \\    const st = document.getElementById(`st_${p}`);
    \\    if(st){ st.textContent = r.loaded ? 'LOADED' : 'UNLOADED'; st.className = 'badge ' + (r.loaded ? 'on' : 'off'); }
    \\    document.getElementById(`m_req_${p}`).textContent = r.requests_total ?? 0;
    \\    document.getElementById(`m_avg_${p}`).textContent = (r.avg_request_ms ?? 0) + 'ms';
    \\    document.getElementById(`m_ld_${p}`).textContent = r.last_load_ms ? ((r.last_load_ms/1000).toFixed(1)+'s') : '--';
    \\    document.getElementById(`m_err_${p}`).textContent = r.errors_total ?? 0;
    \\    const ph = document.getElementById(`m_ph_${p}`);
    \\    if(ph){
    \\      if(r.prefix_cache_slots_max > 0){
    \\        ph.textContent = `${r.prefix_cache_hits||0} (${r.prefix_cache_slots_used||0}/${r.prefix_cache_slots_max})`;
    \\      } else { ph.textContent = '--'; }
    \\    }
    \\    if(!dirtyRoutes.has(r.id)){
    \\      const setV = (k,v)=>{ const el=document.getElementById(`f_${p}_${k}`); if(el && v!==undefined) el.value = String(v); };
    \\      const setC = (k,v)=>{ const el=document.getElementById(`f_${p}_${k}`); if(el) el.checked = !!v; };
    \\      setV('mode', r.mode); setV('kv', r.kv); setV('swa_kv', r.swa_kv);
    \\      setV('ctx', r.ctx); setV('effort', r.effort); setV('mtp_k', r.mtp_k);
    \\      setV('temperature', r.temperature); setV('top_p', r.top_p); setV('top_k', r.top_k);
    \\      setV('offload_layers', r.offload_layers ?? 0);
    \\      const offV = document.getElementById(`offv_${p}`);
    \\      if(offV) offV.textContent = (r.offload_layers ?? 0) + 'L';
    \\      setC('embed_on_host', r.embed_on_host);
    \\      setC('use_mtp', r.use_mtp);
    \\      setC('ablation_enabled', r.ablation_enabled);
    \\      const abEl = document.getElementById(`f_${p}_ablation_enabled`);
    \\      if(abEl) abEl.disabled = (r.has_ablation_file === false);
    \\      const dt = document.getElementById(`dirty_${p}`);
    \\      if(dt) dt.classList.remove('show');
    \\    }
    \\  }
    \\  updateEstimates();
    \\}
    \\
    \\async function poll(){
    \\  try{
    \\    const r = await fetch('/v1/router/metrics');
    \\    const d = await r.json();
    \\    lastData = d;
    \\    document.getElementById('hdr-dot').style.background = 'var(--green)';
    \\    const used = d.vram_used_mb||0, total = d.vram_total_mb||32607, free = d.vram_free_mb||Math.max(0,total-used);
    \\    const pct = total > 0 ? Math.min(100, (used*100)/total) : 0;
    \\    document.getElementById('vram-label').textContent = `VRAM: ${used} / ${total} MiB (${pct.toFixed(1)}%)`;
    \\    document.getElementById('vram-free').textContent = `Free: ${free} MiB`;
    \\    const fill = document.getElementById('vram-fill');
    \\    fill.style.width = pct.toFixed(1) + '%';
    \\    fill.style.background = pct > 90 ? 'var(--red)' : (pct > 75 ? 'var(--amber)' : 'var(--green)');
    \\    const pm = document.getElementById('pill-mode');
    \\    pm.className = 'pill ' + (d.co_resident ? 'dual' : 'ok');
    \\    pm.innerHTML = `Mode: <b>${d.co_resident ? 'Dual Co-Resident' : 'Exclusive Hot-Swap'}</b>`;
    \\    document.getElementById('chk-cores').checked = !!d.co_resident;
    \\    document.getElementById('pill-queue').innerHTML = `Queue: <b>${d.queue_depth||0}</b>${d.busy?' (busy)':''}`;
    \\    document.getElementById('pill-swaps').innerHTML = `Swaps: <b>${d.hot_swaps_total||0}</b>`;
    \\    document.getElementById('pill-up').innerHTML = `Up: <b>${fmtUp(d.uptime_seconds)}</b>`;
    \\    renderCards(d);
    \\  }catch(e){
    \\    document.getElementById('hdr-dot').style.background = 'var(--red)';
    \\  }
    \\}
    \\
    \\function setPgMode(m){
    \\  pgMode = m;
    \\  document.getElementById('pg-model').style.display = (m==='single' ? '' : 'none');
    \\  renderPgPanes();
    \\}
    \\
    \\function renderPgPanes(){
    \\  const wrap = document.getElementById('pg-panes');
    \\  wrap.className = 'panes' + (pgMode==='dual' ? ' dual' : '');
    \\  const models = pgMode==='dual'
    \\    ? (lastData?.routes?.slice(0,2).map(r=>r.id) || ['inkling-2-mini','qwen3.8-27b'])
    \\    : [document.getElementById('pg-model').value || lastData?.routes?.[0]?.id || 'inkling-2-mini'];
    \\  wrap.innerHTML = models.map((m,i)=>`
    \\    <div class="pane">
    \\      <div class="pane-hd"><b>${m}</b><span id="pstat_${i}" style="color:var(--muted)">Ready</span></div>
    \\      <details class="think" id="pthink_${i}" style="display:none"><summary>Reasoning</summary><pre id="pthink_txt_${i}"></pre></details>
    \\      <div class="out" id="pout_${i}"></div>
    \\    </div>`).join('');
    \\}
    \\
    \\function stopPlayground(){
    \\  for(const a of aborters) a.abort();
    \\  aborters = [];
    \\  document.getElementById('btn-stop').disabled = true;
    \\  document.getElementById('btn-send').disabled = false;
    \\}
    \\
    \\async function streamOne(model, prompt, maxTok, effort, idx, signal){
    \\  const statEl = document.getElementById(`pstat_${idx}`);
    \\  const outEl = document.getElementById(`pout_${idx}`);
    \\  const thBox = document.getElementById(`pthink_${idx}`);
    \\  const thTxt = document.getElementById(`pthink_txt_${idx}`);
    \\  statEl.textContent = 'Queued / Prefilling...';
    \\  outEl.textContent = ''; thTxt.textContent = ''; thBox.style.display = 'none';
    \\  const t0 = performance.now();
    \\  let tFirst = 0, chunks = 0, usage = null;
    \\  const body = {model, messages:[{role:'user',content:prompt}], max_tokens:maxTok, stream:true};
    \\  if(effort) body.reasoning_effort = effort;
    \\  try{
    \\    const resp = await fetch('/v1/chat/completions', {
    \\      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body), signal
    \\    });
    \\    if(!resp.ok){
    \\      statEl.textContent = `HTTP ${resp.status}`;
    \\      outEl.textContent = await resp.text();
    \\      return;
    \\    }
    \\    const reader = resp.body.getReader();
    \\    const dec = new TextDecoder();
    \\    let buf = '';
    \\    while(true){
    \\      const {done, value} = await reader.read();
    \\      if(done) break;
    \\      buf += dec.decode(value, {stream:true});
    \\      let nl;
    \\      while((nl = buf.indexOf('\n')) >= 0){
    \\        const line = buf.slice(0, nl).trim();
    \\        buf = buf.slice(nl + 1);
    \\        if(!line.startsWith('data:')) continue;
    \\        const payload = line.slice(5).trim();
    \\        if(payload === '[DONE]') continue;
    \\        try{
    \\          const j = JSON.parse(payload);
    \\          const d = j.choices?.[0]?.delta;
    \\          if(d?.reasoning_content){
    \\            if(!tFirst) tFirst = performance.now();
    \\            thBox.style.display = '';
    \\            thTxt.textContent += d.reasoning_content;
    \\            chunks++;
    \\          }
    \\          if(d?.content){
    \\            if(!tFirst) tFirst = performance.now();
    \\            outEl.textContent += d.content;
    \\            chunks++;
    \\          }
    \\          if(j.usage) usage = j.usage;
    \\          const dt = Math.max(1, performance.now() - (tFirst || t0));
    \\          const toks = usage?.completion_tokens || chunks;
    \\          const ttft = tFirst ? Math.round(tFirst - t0) : Math.round(performance.now() - t0);
    \\          const tps = (toks * 1000 / dt).toFixed(1);
    \\          statEl.textContent = `TTFT ${ttft}ms · ${tps} tok/s` + (usage ? ` · p=${usage.prompt_tokens} (cached ${usage.prompt_tokens_details?.cached_tokens||0}) gen=${usage.completion_tokens}` : '');
    \\        }catch(_){}
    \\      }
    \\    }
    \\  }catch(e){
    \\    if(e.name !== 'AbortError') statEl.textContent = 'Error: ' + e.message;
    \\    else statEl.textContent = 'Stopped';
    \\  }
    \\}
    \\
    \\async function runPlayground(){
    \\  const prompt = document.getElementById('pg-prompt').value.trim();
    \\  if(!prompt) return;
    \\  const maxTok = Number(document.getElementById('pg-maxtok').value || 256);
    \\  const effort = document.getElementById('pg-effort').value;
    \\  renderPgPanes();
    \\  const models = pgMode==='dual'
    \\    ? (lastData?.routes?.slice(0,2).map(r=>r.id) || ['inkling-2-mini','qwen3.8-27b'])
    \\    : [document.getElementById('pg-model').value || lastData?.routes?.[0]?.id || 'inkling-2-mini'];
    \\  aborters = models.map(()=>new AbortController());
    \\  document.getElementById('btn-send').disabled = true;
    \\  document.getElementById('btn-stop').disabled = false;
    \\  await Promise.all(models.map((m,i)=>streamOne(m, prompt, maxTok, effort, i, aborters[i].signal)));
    \\  document.getElementById('btn-send').disabled = false;
    \\  document.getElementById('btn-stop').disabled = true;
    \\  aborters = [];
    \\}
    \\
    \\document.getElementById('pg-prompt').addEventListener('keydown', e=>{
    \\  if((e.ctrlKey || e.metaKey) && e.key==='Enter') runPlayground();
    \\});
    \\poll();
    \\setInterval(poll, 2000);
    \\</script>
    \\</body>
    \\</html>
    \\
;
