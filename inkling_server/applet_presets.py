"""Prebuilt everyday-life inline applets for Inkling Studio.

Each preset is a complete, 100% offline, dark-themed HTML+CSS+JS snippet using:
- Inkling Studio's preloaded CSS variables (--bg, --surface, --text, --muted, --accent, --border)
- window.__INKLING_CONFIG__ for instant parameterization on launch
- window.inklingState.load / save for persistent per-thread state
- window.inklingNotify(title, message) for toast + chime + desktop alerts
- Clean element IDs & labels for agent DOM inspection/control (applet_inspect / applet_act)
"""

from __future__ import annotations

from typing import Any

APPLET_PRESETS: list[dict[str, Any]] = [
    {
        "id": "timer",
        "name": "Countdown Timer & Clock",
        "category": "time",
        "description": "Live local clock + visual countdown ring timer with quick presets, pause/reset, and notification ping when finished.",
        "default_config": {"seconds": 60, "label": "Timer", "autoStart": False, "notifyOnFinish": True},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:12px}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.title{font-weight:600;font-size:15px}
.clock{font:12px/1 Consolas,monospace;color:var(--muted);background:var(--surface);border:1px solid var(--border);padding:4px 8px;border-radius:99px}
.ring-wrap{display:flex;align-items:center;justify-content:center;gap:18px;flex-wrap:wrap;padding:6px 0}
.ring{position:relative;width:136px;height:136px;display:grid;place-items:center}
.ring svg{position:absolute;inset:0;transform:rotate(-90deg)}
.ring-bg{fill:none;stroke:rgba(190,224,239,.14);stroke-width:8}
.ring-fg{fill:none;stroke:var(--accent);stroke-width:8;stroke-linecap:round;transition:stroke-dashoffset .25s linear}
.time-readout{font:600 28px/1 Consolas,monospace;letter-spacing:.03em}
.sub-readout{font-size:11px;color:var(--muted);margin-top:4px;text-align:center}
.controls{display:flex;flex-direction:column;gap:8px;min-width:190px;flex:1}
.row{display:flex;gap:6px;flex-wrap:wrap}
.row button{flex:1;min-width:54px;cursor:pointer}
.btn-primary{background:linear-gradient(135deg,#c8f6ea,#87d0c9);color:#13353d;border-color:transparent;font-weight:600}
.presets button{font-size:12px;padding:5px 8px}
.custom{display:flex;gap:6px;align-items:center}
.custom input{width:70px;text-align:center}
.done-banner{padding:8px 10px;border-radius:9px;background:rgba(140,232,194,.14);border:1px solid rgba(140,232,194,.4);color:#baf7dd;font-size:12.5px;display:none}
.done-banner.show{display:block}
</style>
<div class="wrap">
  <div class="top"><span class="title" id="timer-label">Timer</span><span class="clock" id="live-clock">--:--:--</span></div>
  <div class="ring-wrap">
    <div class="ring">
      <svg viewBox="0 0 120 120" width="136" height="136"><circle class="ring-bg" cx="60" cy="60" r="52"/><circle class="ring-fg" id="ring-fg" cx="60" cy="60" r="52" stroke-dasharray="326.73" stroke-dashoffset="0"/></svg>
      <div><div class="time-readout" id="time-display">01:00</div><div class="sub-readout" id="status-text">Ready</div></div>
    </div>
    <div class="controls">
      <div class="row"><button id="start-btn" class="btn-primary">Start</button><button id="reset-btn">Reset</button><button id="ping-btn" title="Send test notification">Ping</button></div>
      <div class="row presets"><button data-sec="60">1m</button><button data-sec="300">5m</button><button data-sec="600">10m</button><button data-sec="1500">25m</button></div>
      <div class="custom"><input id="min-input" type="number" min="0" max="999" value="1" aria-label="Minutes"><span>m</span><input id="sec-input" type="number" min="0" max="59" value="0" aria-label="Seconds"><span>s</span><button id="set-btn">Set</button></div>
    </div>
  </div>
  <div class="done-banner" id="done-banner">Time's up!</div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const C = 326.73;
const initSec = Math.max(1, Number(cfg.seconds) || 60);
const st = window.inklingState.load({ total: initSec, remaining: initSec, running: Boolean(cfg.autoStart), endAt: cfg.autoStart ? Date.now() + initSec * 1000 : null, label: cfg.label || 'Timer' });
const notifyOnFinish = cfg.notifyOnFinish !== false;
const $ = (id) => document.getElementById(id);
$('timer-label').textContent = st.label || 'Timer';
$('min-input').value = Math.floor(st.total / 60);
$('sec-input').value = st.total % 60;
function fmt(s){ s = Math.max(0, Math.ceil(s)); const h = Math.floor(s/3600), m = Math.floor((s%3600)/60), r = s%60; return (h ? String(h).padStart(2,'0')+':' : '') + String(m).padStart(2,'0') + ':' + String(r).padStart(2,'0'); }
function save(){ window.inklingState.save(st); }
function draw(){
  $('live-clock').textContent = new Date().toLocaleTimeString([], { hour:'2-digit', minute:'2-digit', second:'2-digit' });
  let rem = st.remaining;
  if (st.running && st.endAt) {
    rem = Math.max(0, (st.endAt - Date.now()) / 1000);
    st.remaining = rem;
    if (rem <= 0) {
      st.running = false; st.endAt = null; st.remaining = 0; save();
      $('done-banner').textContent = (st.label || 'Timer') + ' finished!';
      $('done-banner').classList.add('show');
      if (notifyOnFinish && window.inklingNotify) window.inklingNotify(st.label || 'Timer', 'Time is up!');
    }
  }
  $('time-display').textContent = fmt(rem);
  $('status-text').textContent = st.running ? 'Running' : rem <= 0 ? 'Finished' : 'Paused';
  $('start-btn').textContent = st.running ? 'Pause' : (rem <= 0 ? 'Restart' : 'Start');
  const frac = st.total > 0 ? Math.max(0, Math.min(1, rem / st.total)) : 0;
  $('ring-fg').style.strokeDashoffset = String(C * (1 - frac));
}
function setSeconds(s){ s = Math.max(1, Math.round(s)); st.total = s; st.remaining = s; st.running = false; st.endAt = null; $('done-banner').classList.remove('show'); $('min-input').value = Math.floor(s/60); $('sec-input').value = s%60; save(); draw(); }
$('start-btn').onclick = () => {
  $('done-banner').classList.remove('show');
  if (st.running) { st.remaining = Math.max(0, (st.endAt - Date.now()) / 1000); st.running = false; st.endAt = null; }
  else { if (st.remaining <= 0) st.remaining = st.total; st.running = true; st.endAt = Date.now() + st.remaining * 1000; }
  save(); draw();
};
$('reset-btn').onclick = () => setSeconds(st.total);
$('ping-btn').onclick = () => { if (window.inklingNotify) window.inklingNotify(st.label || 'Timer', 'Test ping from your timer applet!'); };
$('set-btn').onclick = () => setSeconds((Number($('min-input').value)||0)*60 + (Number($('sec-input').value)||0));
document.querySelectorAll('[data-sec]').forEach((b) => b.onclick = () => setSeconds(Number(b.dataset.sec)));
draw();
setInterval(draw, 250);
</script>""",
    },
    {
        "id": "pomodoro",
        "name": "Pomodoro Focus Studio",
        "category": "productivity",
        "description": "Focus / Short Break / Long Break Pomodoro timer with task label, completed cycles counter, and automatic phase alerts.",
        "default_config": {"focusMinutes": 25, "shortBreakMinutes": 5, "longBreakMinutes": 15, "task": "Deep work"},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:12px}
.tabs{display:flex;gap:6px}.tabs button{flex:1;cursor:pointer;font-size:12px}
.tabs button.active{background:rgba(163,232,223,.2);border-color:rgba(163,232,223,.5);color:#e6fffc;font-weight:600}
.center{display:flex;flex-direction:column;align-items:center;gap:6px;padding:8px 0}
.big{font:700 40px/1 Consolas,monospace;letter-spacing:.04em}
.bar{width:100%;height:6px;border-radius:99px;background:rgba(190,224,239,.14);overflow:hidden}
.bar span{display:block;height:100%;background:linear-gradient(90deg,#66adb4,#a3e8df);transition:width .25s linear}
.row{display:flex;gap:8px;align-items:center}.row input{flex:1}
.btn-primary{background:linear-gradient(135deg,#c8f6ea,#87d0c9);color:#13353d;border-color:transparent;font-weight:600;cursor:pointer}
.meta{display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}
</style>
<div class="wrap">
  <div class="tabs"><button id="tab-focus" data-mode="focus">Focus</button><button id="tab-short" data-mode="short">Short Break</button><button id="tab-long" data-mode="long">Long Break</button></div>
  <div class="row"><input id="task-input" placeholder="What are you focusing on?" aria-label="Focus task"></div>
  <div class="center"><div class="big" id="clock">25:00</div><div class="bar"><span id="prog" style="width:100%"></span></div></div>
  <div class="row"><button id="toggle-btn" class="btn-primary" style="flex:2">Start Focus</button><button id="reset-btn" style="flex:1">Reset</button><button id="skip-btn" style="flex:1">Next</button></div>
  <div class="meta"><span id="cycles">Completed pomodoros: 0</span><span id="phase-note">Ready</span></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const durs = { focus: (Number(cfg.focusMinutes)||25)*60, short: (Number(cfg.shortBreakMinutes)||5)*60, long: (Number(cfg.longBreakMinutes)||15)*60 };
const st = window.inklingState.load({ mode:'focus', remaining:durs.focus, running:false, endAt:null, cycles:0, task:cfg.task||'Deep work' });
const $ = (id) => document.getElementById(id);
$('task-input').value = st.task;
const save = () => window.inklingState.save(st);
function fmt(s){ s=Math.max(0,Math.ceil(s)); return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0'); }
function switchMode(mode, auto=false){
  st.mode = mode; st.remaining = durs[mode]; st.running = auto; st.endAt = auto ? Date.now() + st.remaining*1000 : null; save(); draw();
}
function nextPhase(notify=false){
  if (st.mode === 'focus') {
    st.cycles += 1;
    const nxt = st.cycles % 4 === 0 ? 'long' : 'short';
    if (notify && window.inklingNotify) window.inklingNotify('Focus complete!', 'Great job on "' + (st.task||'focus') + '" — time for a ' + (nxt==='long'?'long':'short') + ' break.');
    switchMode(nxt, false);
  } else {
    if (notify && window.inklingNotify) window.inklingNotify('Break over!', 'Ready for your next focus session?');
    switchMode('focus', false);
  }
}
function draw(){
  if (st.running && st.endAt) {
    st.remaining = Math.max(0, (st.endAt - Date.now())/1000);
    if (st.remaining <= 0) { nextPhase(true); return; }
  }
  $('clock').textContent = fmt(st.remaining);
  $('prog').style.width = (100 * Math.max(0, Math.min(1, st.remaining / durs[st.mode]))).toFixed(1) + '%';
  $('toggle-btn').textContent = st.running ? 'Pause' : (st.mode === 'focus' ? 'Start Focus' : 'Start Break');
  $('cycles').textContent = 'Completed pomodoros: ' + st.cycles;
  $('phase-note').textContent = st.running ? 'In progress' : 'Paused';
  document.querySelectorAll('[data-mode]').forEach((b) => b.classList.toggle('active', b.dataset.mode === st.mode));
}
$('toggle-btn').onclick = () => {
  if (st.running) { st.remaining = Math.max(0, (st.endAt - Date.now())/1000); st.running = false; st.endAt = null; }
  else { st.running = true; st.endAt = Date.now() + st.remaining*1000; }
  save(); draw();
};
$('reset-btn').onclick = () => switchMode(st.mode, false);
$('skip-btn').onclick = () => nextPhase(false);
$('task-input').oninput = (e) => { st.task = e.target.value; save(); };
document.querySelectorAll('[data-mode]').forEach((b) => b.onclick = () => switchMode(b.dataset.mode, false));
draw(); setInterval(draw, 300);
</script>""",
    },
    {
        "id": "todo",
        "name": "Checklist & Task Tracker",
        "category": "productivity",
        "description": "Persistent task checklist with priorities, filters (All / Active / Done), progress bar, and instant add/check/remove.",
        "default_config": {"title": "Today's Tasks", "items": []},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.head{display:flex;justify-content:space-between;align-items:center}
.head strong{font-size:14.5px}.pct{font-size:12px;color:var(--accent)}
.bar{height:5px;border-radius:99px;background:rgba(190,224,239,.14);overflow:hidden}.bar span{display:block;height:100%;background:linear-gradient(90deg,#66adb4,#a3e8df);transition:width .2s}
.add{display:flex;gap:6px}.add input{flex:1}.add select{width:84px}
.filters{display:flex;gap:6px;align-items:center}.filters button{font-size:11.5px;padding:4px 9px;cursor:pointer}.filters button.active{background:rgba(163,232,223,.2);border-color:rgba(163,232,223,.45)}
.filters .clear{margin-left:auto;color:var(--muted)}
.list{display:flex;flex-direction:column;gap:5px}
.item{display:flex;align-items:center;gap:8px;padding:7px 9px;border-radius:9px;background:var(--surface);border:1px solid var(--border)}
.item.done .txt{text-decoration:line-through;color:var(--muted)}
.txt{flex:1;font-size:13px}.prio{font-size:10.5px;padding:2px 6px;border-radius:99px;text-transform:uppercase}
.prio.high{background:rgba(248,113,113,.18);color:#fca5a5}.prio.med{background:rgba(251,191,36,.16);color:#fde68a}.prio.low{background:rgba(163,232,223,.14);color:#a3e8df}
.del{border:0;background:none;color:var(--muted);padding:2px 6px;cursor:pointer}
.empty{font-size:12px;color:var(--muted);text-align:center;padding:12px}
</style>
<div class="wrap">
  <div class="head"><strong id="list-title">Today's Tasks</strong><span class="pct" id="progress-label">0/0 done</span></div>
  <div class="bar"><span id="progress-bar" style="width:0%"></span></div>
  <form class="add" id="add-form"><input id="new-task" placeholder="Add a task..." aria-label="New task"><select id="new-prio" aria-label="Priority"><option value="med">Med</option><option value="high">High</option><option value="low">Low</option></select><button type="submit" id="add-btn">Add</button></form>
  <div class="filters"><button data-f="all" class="active">All</button><button data-f="active">Active</button><button data-f="done">Done</button><button class="clear" id="clear-done">Clear done</button></div>
  <div class="list" id="task-list"></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const seed = Array.isArray(cfg.items) ? cfg.items.map((it, i) => typeof it === 'string' ? { id: String(i+1), text: it, done: false, prio: 'med' } : { id: String(i+1), text: it.text||'', done: Boolean(it.done), prio: it.prio||'med' }) : [];
const st = window.inklingState.load({ title: cfg.title || "Today's Tasks", filter: 'all', items: seed });
const $ = (id) => document.getElementById(id);
$('list-title').textContent = st.title;
const save = () => window.inklingState.save(st);
function render(){
  const done = st.items.filter((i) => i.done).length, total = st.items.length;
  $('progress-label').textContent = done + '/' + total + ' done';
  $('progress-bar').style.width = total ? Math.round(100*done/total)+'%' : '0%';
  document.querySelectorAll('[data-f]').forEach((b) => b.classList.toggle('active', b.dataset.f === st.filter));
  const list = $('task-list'); list.replaceChildren();
  const visible = st.items.filter((i) => st.filter === 'all' ? true : st.filter === 'done' ? i.done : !i.done);
  if (!visible.length) { const e = document.createElement('div'); e.className='empty'; e.textContent = total ? 'No matching tasks.' : 'No tasks yet — add one above!'; list.append(e); return; }
  visible.forEach((item) => {
    const row = document.createElement('div'); row.className = 'item' + (item.done ? ' done' : '');
    const cb = document.createElement('input'); cb.type='checkbox'; cb.checked = item.done; cb.setAttribute('aria-label', item.text);
    cb.onchange = () => { item.done = cb.checked; save(); render(); };
    const txt = document.createElement('span'); txt.className='txt'; txt.textContent = item.text;
    const pr = document.createElement('span'); pr.className='prio ' + (item.prio||'med'); pr.textContent = item.prio||'med';
    const del = document.createElement('button'); del.className='del'; del.type='button'; del.textContent='×'; del.setAttribute('aria-label', 'Delete ' + item.text);
    del.onclick = () => { st.items = st.items.filter((x) => x.id !== item.id); save(); render(); };
    row.append(cb, txt, pr, del); list.append(row);
  });
}
$('add-form').onsubmit = (e) => {
  e.preventDefault(); const v = $('new-task').value.trim(); if (!v) return;
  st.items.unshift({ id: String(Date.now()) + Math.random(), text: v, done: false, prio: $('new-prio').value });
  $('new-task').value = ''; save(); render();
};
$('clear-done').onclick = () => { st.items = st.items.filter((i) => !i.done); save(); render(); };
document.querySelectorAll('[data-f]').forEach((b) => b.onclick = () => { st.filter = b.dataset.f; save(); render(); });
render();
</script>""",
    },
    {
        "id": "calculator",
        "name": "Scientific Calculator",
        "category": "math",
        "description": "Expression & keypad calculator supporting trig, powers, roots, logs, percentages, and a clickable calculation history tape.",
        "default_config": {"expression": ""},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.disp{display:flex;flex-direction:column;gap:4px;padding:10px 12px;border-radius:10px;background:var(--surface);border:1px solid var(--border)}
.disp input{border:0;background:transparent;padding:2px 0;font:16px/1.3 Consolas,monospace;width:100%;outline:none}
.res{font:600 22px/1.2 Consolas,monospace;color:var(--accent);text-align:right;min-height:26px}
.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:6px}
.grid button{padding:8px 4px;cursor:pointer;font-size:13px}.eq{background:linear-gradient(135deg,#c8f6ea,#87d0c9);color:#13353d;border-color:transparent;font-weight:700}
.hist{display:flex;flex-direction:column;gap:4px;max-height:110px;overflow:auto}
.hrow{display:flex;justify-content:space-between;font:12px/1.4 Consolas,monospace;padding:4px 8px;border-radius:7px;background:rgba(255,255,255,.04);cursor:pointer;color:var(--muted)}
.hrow:hover{background:rgba(163,232,223,.12);color:var(--text)}
</style>
<div class="wrap">
  <div class="disp"><input id="expr" placeholder="e.g. (125 * 1.08) / 4 or sqrt(2)" aria-label="Math expression"><div class="res" id="result">0</div></div>
  <div class="grid" id="keys"></div>
  <div class="hist" id="history"></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const st = window.inklingState.load({ expr: cfg.expression || '', history: [] });
const $ = (id) => document.getElementById(id);
const keys = ['C','(',')','^','⌫','sin(','cos(','sqrt(','pi','/','7','8','9','%','*','4','5','6','ln(','-','1','2','3','log(','+','0','.','e','Ans','='];
function safeEval(raw){
  const clean = raw.replace(/\^/g,'**').replace(/(\d+(?:\.\d+)?)%/g,'($1/100)');
  if (!/^[0-9+\-*/().,\s%a-zA-Z_*]+$/.test(clean)) throw new Error('Invalid chars');
  const scope = { sin:Math.sin, cos:Math.cos, tan:Math.tan, sqrt:Math.sqrt, abs:Math.abs, log:Math.log10, ln:Math.log, pi:Math.PI, e:Math.E, Ans: Number(st.history[0]?.val || 0) };
  const fn = Function(...Object.keys(scope), '"use strict"; return (' + clean + ');');
  const v = fn(...Object.values(scope));
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error('NaN');
  return Math.round(v * 1e10) / 1e10;
}
function renderHist(){
  const box = $('history'); box.replaceChildren();
  st.history.slice(0, 8).forEach((h) => {
    const r = document.createElement('div'); r.className='hrow';
    r.innerHTML = '<span></span><strong></strong>';
    r.firstChild.textContent = h.expr; r.lastChild.textContent = '= ' + h.val;
    r.onclick = () => { $('expr').value = h.expr; updatePreview(); };
    box.append(r);
  });
}
function updatePreview(){
  const raw = $('expr').value.trim(); st.expr = raw;
  if (!raw) { $('result').textContent = '0'; return; }
  try { $('result').textContent = String(safeEval(raw)); } catch { $('result').textContent = '…'; }
}
function commit(){
  const raw = $('expr').value.trim(); if (!raw) return;
  try {
    const val = safeEval(raw); $('result').textContent = String(val);
    st.history.unshift({ expr: raw, val: String(val) }); st.history = st.history.slice(0, 12);
    window.inklingState.save(st); renderHist();
  } catch { $('result').textContent = 'Error'; }
}
keys.forEach((k) => {
  const b = document.createElement('button'); b.textContent = k; if (k==='=') b.className='eq';
  b.onclick = () => {
    if (k==='C') { $('expr').value=''; updatePreview(); }
    else if (k==='⌫') { $('expr').value=$('expr').value.slice(0,-1); updatePreview(); }
    else if (k==='=') commit();
    else { $('expr').value += k; updatePreview(); }
  };
  $('keys').append(b);
});
$('expr').value = st.expr;
$('expr').oninput = updatePreview;
$('expr').onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); commit(); } };
renderHist(); updatePreview();
</script>""",
    },
    {
        "id": "unit_converter",
        "name": "Everyday Unit Converter",
        "category": "utility",
        "description": "Instant bidirectional converter for Length, Weight, Temperature, Cooking Volume, Speed, and Data Size.",
        "default_config": {"category": "length", "value": 1, "from": "km", "to": "mi"},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.cats{display:flex;gap:5px;flex-wrap:wrap}.cats button{font-size:11.5px;padding:4px 9px;cursor:pointer}
.cats button.active{background:rgba(163,232,223,.2);border-color:rgba(163,232,223,.48);color:#e8fffc;font-weight:600}
.grid{display:grid;grid-template-columns:1fr auto 1fr;gap:8px;align-items:end}
.col{display:flex;flex-direction:column;gap:6px}.col input{font:600 18px/1.2 Consolas,monospace}
.swap{height:38px;cursor:pointer}
.note{font-size:12px;color:var(--muted)}
</style>
<div class="wrap">
  <div class="cats" id="cats"></div>
  <div class="grid">
    <div class="col"><select id="from-unit" aria-label="From unit"></select><input id="from-val" type="number" step="any" value="1" aria-label="Input value"></div>
    <button id="swap-btn" class="swap" title="Swap units">⇄</button>
    <div class="col"><select id="to-unit" aria-label="To unit"></select><input id="to-val" type="number" step="any" aria-label="Converted value"></div>
  </div>
  <div class="note" id="formula"></div>
</div>
<script>
const CATS = {
  length: { label:'Length', units:{ m:1, km:1000, cm:0.01, mm:0.001, mi:1609.344, yd:0.9144, ft:0.3048, in:0.0254 } },
  weight: { label:'Weight', units:{ kg:1, g:0.001, mg:1e-6, lb:0.45359237, oz:0.02834952 } },
  temp:   { label:'Temperature', units:{ C:'C', F:'F', K:'K' } },
  volume: { label:'Cooking', units:{ L:1, mL:0.001, cup:0.236588, tbsp:0.0147868, tsp:0.00492892, fl_oz:0.0295735, gal:3.78541 } },
  speed:  { label:'Speed', units:{ 'km/h':1/3.6, 'mph':0.44704, 'm/s':1, knots:0.514444 } },
  data:   { label:'Data', units:{ B:1, KB:1024, MB:1048576, GB:1073741824, TB:1099511627776 } },
};
const cfg = window.__INKLING_CONFIG__ || {};
const initCat = CATS[cfg.category] ? cfg.category : 'length';
const st = window.inklingState.load({ cat: initCat, from: cfg.from || Object.keys(CATS[initCat].units)[0], to: cfg.to || Object.keys(CATS[initCat].units)[1], val: cfg.value ?? 1 });
const $ = (id) => document.getElementById(id);
function convert(v, from, to, cat){
  if (cat === 'temp') {
    const c = from==='C' ? v : from==='F' ? (v-32)*5/9 : v-273.15;
    return to==='C' ? c : to==='F' ? c*9/5+32 : c+273.15;
  }
  const u = CATS[cat].units;
  return v * u[from] / u[to];
}
function fmt(n){ return Number.isFinite(n) ? String(Math.round(n*1e6)/1e6) : ''; }
function buildUnits(){
  const keys = Object.keys(CATS[st.cat].units);
  if (!keys.includes(st.from)) st.from = keys[0];
  if (!keys.includes(st.to)) st.to = keys[1] || keys[0];
  ['from-unit','to-unit'].forEach((id) => {
    const sel = $(id); sel.replaceChildren();
    keys.forEach((k) => { const o = document.createElement('option'); o.value=k; o.textContent=k; sel.append(o); });
  });
  $('from-unit').value = st.from; $('to-unit').value = st.to; $('from-val').value = st.val;
  document.querySelectorAll('[data-cat]').forEach((b) => b.classList.toggle('active', b.dataset.cat === st.cat));
  update('from');
}
function update(dir){
  if (dir === 'from') {
    const v = parseFloat($('from-val').value); st.val = $('from-val').value;
    $('to-val').value = Number.isFinite(v) ? fmt(convert(v, st.from, st.to, st.cat)) : '';
  } else {
    const v = parseFloat($('to-val').value);
    const back = Number.isFinite(v) ? fmt(convert(v, st.to, st.from, st.cat)) : '';
    $('from-val').value = back; st.val = back;
  }
  $('formula').textContent = '1 ' + st.from + ' = ' + fmt(convert(1, st.from, st.to, st.cat)) + ' ' + st.to;
  window.inklingState.save(st);
}
Object.entries(CATS).forEach(([k, info]) => {
  const b = document.createElement('button'); b.dataset.cat = k; b.textContent = info.label;
  b.onclick = () => { st.cat = k; buildUnits(); };
  $('cats').append(b);
});
$('from-unit').onchange = (e) => { st.from = e.target.value; update('from'); };
$('to-unit').onchange = (e) => { st.to = e.target.value; update('from'); };
$('from-val').oninput = () => update('from');
$('to-val').oninput = () => update('to');
$('swap-btn').onclick = () => { [st.from, st.to] = [st.to, st.from]; $('from-unit').value=st.from; $('to-unit').value=st.to; update('from'); };
buildUnits();
</script>""",
    },
    {
        "id": "world_clock",
        "name": "World Clock & Meeting Planner",
        "category": "time",
        "description": "Live ticking world clocks across cities with a 24-hour meeting overlap scrubber slider and 12h/24h toggle.",
        "default_config": {"zones": ["America/New_York", "America/Los_Angeles", "Europe/London", "Asia/Tokyo"], "hour24": False},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.row{display:flex;gap:6px;align-items:center}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:8px}
.card{padding:10px;border-radius:10px;background:var(--surface);border:1px solid var(--border)}
.city{font-size:12px;color:var(--muted)}.tm{font:600 19px/1.25 Consolas,monospace;margin-top:3px}.dt{font-size:11px;color:var(--muted);margin-top:2px}
.badge{display:inline-block;margin-top:4px;font-size:10px;padding:1px 6px;border-radius:99px}
.work{background:rgba(140,232,194,.16);color:#9ff3cf}.off{background:rgba(148,169,187,.14);color:var(--muted)}
.scrub{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted)}.scrub input{flex:1}
</style>
<div class="wrap">
  <div class="top"><strong>World Clock</strong><div class="row"><button id="fmt-btn">12h / 24h</button><button id="now-btn">Now</button></div></div>
  <div class="scrub"><span>Offset: <strong id="off-lbl">Live</strong></span><input id="offset" type="range" min="-12" max="12" step="0.5" value="0" aria-label="Hour offset"></div>
  <div class="cards" id="cards"></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const localTz = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
const defaultZones = Array.isArray(cfg.zones) && cfg.zones.length ? cfg.zones : [localTz, 'America/New_York', 'Europe/London', 'Asia/Tokyo'];
const st = window.inklingState.load({ zones: [...new Set(defaultZones)], hour24: Boolean(cfg.hour24), offsetHrs: 0 });
const $ = (id) => document.getElementById(id);
$('offset').value = st.offsetHrs;
function draw(){
  const d = new Date(Date.now() + st.offsetHrs * 3600000);
  $('off-lbl').textContent = st.offsetHrs === 0 ? 'Live' : (st.offsetHrs > 0 ? '+' : '') + st.offsetHrs + 'h';
  const box = $('cards'); box.replaceChildren();
  st.zones.forEach((tz) => {
    const c = document.createElement('div'); c.className='card';
    try {
      const time = new Intl.DateTimeFormat([], { timeZone: tz, hour:'2-digit', minute:'2-digit', second: st.offsetHrs===0?'2-digit':undefined, hour12: !st.hour24 }).format(d);
      const day = new Intl.DateTimeFormat([], { timeZone: tz, weekday:'short', month:'short', day:'numeric' }).format(d);
      const hr = Number(new Intl.DateTimeFormat('en-US', { timeZone: tz, hour:'numeric', hour12:false }).format(d));
      const work = hr >= 9 && hr < 18;
      c.innerHTML = '<div class="city"></div><div class="tm"></div><div class="dt"></div><span class="badge '+(work?'work':'off')+'">'+(work?'Work hours':'Off hours')+'</span>';
      c.children[0].textContent = tz.replace(/_/g,' '); c.children[1].textContent = time; c.children[2].textContent = day;
    } catch { c.textContent = tz; }
    box.append(c);
  });
}
$('offset').oninput = (e) => { st.offsetHrs = Number(e.target.value); window.inklingState.save(st); draw(); };
$('now-btn').onclick = () => { st.offsetHrs = 0; $('offset').value = 0; window.inklingState.save(st); draw(); };
$('fmt-btn').onclick = () => { st.hour24 = !st.hour24; window.inklingState.save(st); draw(); };
draw(); setInterval(() => { if (st.offsetHrs === 0) draw(); }, 1000);
</script>""",
    },
    {
        "id": "habit_tracker",
        "name": "Weekly Habit Tracker",
        "category": "lifestyle",
        "description": "7-day interactive habit grid (Mon–Sun) with streaks, weekly completion score, and add/remove habits.",
        "default_config": {"habits": ["Drink water", "Walk 20 min", "Read 15 min"]},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center}
.score{font-size:12px;color:var(--accent)}
.add{display:flex;gap:6px}.add input{flex:1}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{padding:6px 4px;text-align:center;border-bottom:1px solid var(--border)}
th:first-child,td:first-child{text-align:left;padding-left:4px}
.cell{width:26px;height:26px;border-radius:7px;padding:0;display:inline-grid;place-items:center;cursor:pointer;font-size:13px}
.cell.on{background:rgba(140,232,194,.24);border-color:rgba(140,232,194,.6);color:#a7f8d6}
.del{border:0;background:none;color:var(--muted);padding:2px 5px;cursor:pointer}
</style>
<div class="wrap">
  <div class="top"><strong>Weekly Habit Tracker</strong><span class="score" id="score">0% this week</span></div>
  <form class="add" id="add-form"><input id="habit-in" placeholder="Add a habit..." aria-label="New habit"><button type="submit">Add</button></form>
  <table><thead><tr><th>Habit</th><th>M</th><th>T</th><th>W</th><th>T</th><th>F</th><th>S</th><th>S</th><th></th></tr></thead><tbody id="body"></tbody></table>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const seed = (Array.isArray(cfg.habits) ? cfg.habits : ['Drink water','Walk 20 min','Read 15 min']).map((h,i) => ({ id:String(i+1), name:String(h), days:[false,false,false,false,false,false,false] }));
const st = window.inklingState.load({ habits: seed });
const $ = (id) => document.getElementById(id);
const save = () => window.inklingState.save(st);
function render(){
  let checked = 0, total = st.habits.length * 7;
  const tb = $('body'); tb.replaceChildren();
  st.habits.forEach((h) => {
    const tr = document.createElement('tr');
    const nameTd = document.createElement('td'); nameTd.textContent = h.name; tr.append(nameTd);
    h.days.forEach((on, idx) => {
      if (on) checked++;
      const td = document.createElement('td');
      const b = document.createElement('button'); b.type='button'; b.className='cell'+(on?' on':''); b.textContent = on ? '✓' : '';
      b.setAttribute('aria-label', h.name + ' day ' + (idx+1));
      b.onclick = () => { h.days[idx] = !h.days[idx]; save(); render(); };
      td.append(b); tr.append(td);
    });
    const delTd = document.createElement('td');
    const del = document.createElement('button'); del.type='button'; del.className='del'; del.textContent='×';
    del.onclick = () => { st.habits = st.habits.filter((x) => x.id !== h.id); save(); render(); };
    delTd.append(del); tr.append(delTd);
    tb.append(tr);
  });
  $('score').textContent = (total ? Math.round(100*checked/total) : 0) + '% this week (' + checked + '/' + total + ')';
}
$('add-form').onsubmit = (e) => {
  e.preventDefault(); const v = $('habit-in').value.trim(); if (!v) return;
  st.habits.push({ id:String(Date.now()), name:v, days:[false,false,false,false,false,false,false] });
  $('habit-in').value=''; save(); render();
};
render();
</script>""",
    },
    {
        "id": "expense_splitter",
        "name": "Bill & Tip Splitter",
        "category": "finance",
        "description": "Split a restaurant or group bill cleanly with tax %, tip presets (15/18/20/25%), and live per-person totals.",
        "default_config": {"subtotal": 84, "taxPct": 8, "tipPct": 18, "people": 3},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
label{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--muted)}
.pills{display:flex;gap:5px}.pills button{flex:1;font-size:12px;padding:5px;cursor:pointer}
.pills button.active{background:rgba(163,232,223,.2);border-color:rgba(163,232,223,.5);color:#e8fffc;font-weight:600}
.out{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.stat{padding:10px;border-radius:10px;background:var(--surface);border:1px solid var(--border);text-align:center}
.stat small{display:block;font-size:11px;color:var(--muted)}.stat strong{display:block;font:700 19px/1.3 Consolas,monospace;color:var(--accent);margin-top:2px}
</style>
<div class="wrap">
  <div class="grid">
    <label>Subtotal ($)<input id="subtotal" type="number" min="0" step="0.01"></label>
    <label>People<input id="people" type="number" min="1" max="50" step="1"></label>
    <label>Tax (%)<input id="tax" type="number" min="0" max="40" step="0.25"></label>
    <label>Tip (%)<input id="tip" type="number" min="0" max="100" step="1"></label>
  </div>
  <div class="pills"><button data-tip="15">15%</button><button data-tip="18">18%</button><button data-tip="20">20%</button><button data-tip="25">25%</button></div>
  <div class="out">
    <div class="stat"><small>Tip</small><strong id="tip-amt">$0.00</strong></div>
    <div class="stat"><small>Total</small><strong id="total-amt">$0.00</strong></div>
    <div class="stat"><small>Per person</small><strong id="each-amt">$0.00</strong></div>
  </div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const st = window.inklingState.load({ subtotal: Number(cfg.subtotal)||84, taxPct: Number(cfg.taxPct ?? 8), tipPct: Number(cfg.tipPct ?? 18), people: Math.max(1, Number(cfg.people)||3) });
const $ = (id) => document.getElementById(id);
const money = (n) => '$' + (Number.isFinite(n) ? n : 0).toFixed(2);
function sync(){
  $('subtotal').value = st.subtotal; $('tax').value = st.taxPct; $('tip').value = st.tipPct; $('people').value = st.people;
  const tax = st.subtotal * (st.taxPct/100), tip = st.subtotal * (st.tipPct/100), total = st.subtotal + tax + tip, each = total / Math.max(1, st.people);
  $('tip-amt').textContent = money(tip); $('total-amt').textContent = money(total); $('each-amt').textContent = money(each);
  document.querySelectorAll('[data-tip]').forEach((b) => b.classList.toggle('active', Number(b.dataset.tip) === Number(st.tipPct)));
  window.inklingState.save(st);
}
['subtotal','tax','tip','people'].forEach((id) => $(id).oninput = () => {
  st.subtotal = Math.max(0, Number($('subtotal').value)||0);
  st.taxPct = Math.max(0, Number($('tax').value)||0);
  st.tipPct = Math.max(0, Number($('tip').value)||0);
  st.people = Math.max(1, Math.round(Number($('people').value)||1));
  sync();
});
document.querySelectorAll('[data-tip]').forEach((b) => b.onclick = () => { st.tipPct = Number(b.dataset.tip); sync(); });
sync();
</script>""",
    },
    {
        "id": "budget_tracker",
        "name": "Quick Budget Tracker",
        "category": "finance",
        "description": "Track spending against a target budget with categories, live remaining bar, and quick expense logging.",
        "default_config": {"budget": 500, "title": "Weekly Budget", "expenses": []},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.rem{font:600 14px/1 Consolas,monospace;color:var(--accent)}.rem.over{color:#fca5a5}
.bar{height:7px;border-radius:99px;background:rgba(190,224,239,.14);overflow:hidden}.bar span{display:block;height:100%;background:linear-gradient(90deg,#66adb4,#a3e8df);transition:width .2s}
.bar span.over{background:linear-gradient(90deg,#f87171,#fca5a5)}
.row{display:flex;gap:6px;flex-wrap:wrap}.row input[type=text]{flex:2;min-width:120px}.row input[type=number]{width:90px}
.list{display:flex;flex-direction:column;gap:5px;max-height:170px;overflow:auto}
.item{display:flex;align-items:center;gap:8px;padding:6px 9px;border-radius:8px;background:var(--surface);border:1px solid var(--border);font-size:12.5px}
.cat{font-size:10.5px;padding:2px 6px;border-radius:99px;background:rgba(163,232,223,.14);color:var(--accent)}
.amt{margin-left:auto;font:600 12.5px/1 Consolas,monospace}.del{border:0;background:none;color:var(--muted);padding:2px 5px;cursor:pointer}
</style>
<div class="wrap">
  <div class="top"><strong id="b-title">Weekly Budget</strong><span class="rem" id="rem-lbl">$500.00 left</span></div>
  <div class="bar"><span id="b-bar" style="width:0%"></span></div>
  <form class="row" id="exp-form"><input id="e-name" type="text" placeholder="Expense (e.g. Coffee)"><input id="e-amt" type="number" min="0.01" step="0.01" placeholder="$"><select id="e-cat"><option>Food</option><option>Transit</option><option>Bills</option><option>Shopping</option><option>Fun</option><option>Other</option></select><button type="submit">Add</button></form>
  <div class="list" id="exp-list"></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const st = window.inklingState.load({ title: cfg.title||'Weekly Budget', budget: Math.max(1, Number(cfg.budget)||500), expenses: Array.isArray(cfg.expenses)?cfg.expenses:[] });
const $ = (id) => document.getElementById(id);
$('b-title').textContent = st.title;
const save = () => window.inklingState.save(st);
function render(){
  const spent = st.expenses.reduce((a,x) => a + (Number(x.amount)||0), 0);
  const left = st.budget - spent;
  const pct = Math.min(100, Math.round(100 * spent / st.budget));
  $('rem-lbl').textContent = (left >= 0 ? '$' + left.toFixed(2) + ' left' : '$' + Math.abs(left).toFixed(2) + ' over') + ' · $' + spent.toFixed(2) + '/$' + st.budget;
  $('rem-lbl').classList.toggle('over', left < 0);
  $('b-bar').style.width = pct + '%'; $('b-bar').classList.toggle('over', left < 0);
  const list = $('exp-list'); list.replaceChildren();
  st.expenses.forEach((x) => {
    const r = document.createElement('div'); r.className='item';
    r.innerHTML = '<span class="cat"></span><span></span><span class="amt"></span><button type="button" class="del">×</button>';
    r.children[0].textContent = x.cat || 'Other'; r.children[1].textContent = x.name; r.children[2].textContent = '$' + Number(x.amount).toFixed(2);
    r.children[3].onclick = () => { st.expenses = st.expenses.filter((e) => e.id !== x.id); save(); render(); };
    list.append(r);
  });
}
$('exp-form').onsubmit = (e) => {
  e.preventDefault(); const name = $('e-name').value.trim(), amt = Number($('e-amt').value);
  if (!name || !Number.isFinite(amt) || amt <= 0) return;
  st.expenses.unshift({ id: String(Date.now()), name, amount: amt, cat: $('e-cat').value });
  $('e-name').value=''; $('e-amt').value=''; save(); render();
};
render();
</script>""",
    },
    {
        "id": "scratchpad",
        "name": "Quick Scratchpad & Word Counter",
        "category": "writing",
        "description": "Persistent dark-themed notepad with live word/character/reading-time count, timestamp insertion, and instant copy.",
        "default_config": {"title": "Scratchpad", "text": ""},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:8px}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.btns{display:flex;gap:6px}.btns button{font-size:11.5px;padding:4px 9px;cursor:pointer}
textarea{width:100%;min-height:150px;resize:vertical;line-height:1.55}
.foot{display:flex;justify-content:space-between;font-size:11.5px;color:var(--muted)}
</style>
<div class="wrap">
  <div class="top"><strong id="pad-title">Scratchpad</strong><div class="btns"><button id="stamp-btn">+ Timestamp</button><button id="copy-btn">Copy</button><button id="clear-btn">Clear</button></div></div>
  <textarea id="pad" placeholder="Jot down notes, drafts, meeting bullets..."></textarea>
  <div class="foot"><span id="counts">0 words · 0 chars</span><span id="read-time">0 min read</span></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const st = window.inklingState.load({ title: cfg.title || 'Scratchpad', text: cfg.text || '' });
const $ = (id) => document.getElementById(id);
$('pad-title').textContent = st.title;
$('pad').value = st.text;
function update(){
  const t = $('pad').value; st.text = t;
  const words = t.trim() ? t.trim().split(/\s+/).length : 0;
  $('counts').textContent = words + (words===1?' word':' words') + ' · ' + t.length + ' chars';
  $('read-time').textContent = Math.max(1, Math.ceil(words/220)) + ' min read';
  window.inklingState.save(st);
}
$('pad').oninput = update;
$('stamp-btn').onclick = () => { const ts = '[' + new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'}) + '] '; $('pad').value += ($('pad').value && !$('pad').value.endsWith('\n') ? '\n' : '') + ts; update(); $('pad').focus(); };
$('copy-btn').onclick = async () => { try { await navigator.clipboard.writeText($('pad').value); $('copy-btn').textContent='Copied'; setTimeout(()=>$('copy-btn').textContent='Copy',1200); } catch {} };
$('clear-btn').onclick = () => { $('pad').value = ''; update(); };
update();
</script>""",
    },
    {
        "id": "decision_wheel",
        "name": "Quick Decision Picker",
        "category": "lifestyle",
        "description": "Can't decide what to eat, watch, or tackle next? Add choices, spin an animated picker, and track picks.",
        "default_config": {"title": "What's next?", "options": ["Tacos", "Sushi", "Pasta", "Burgers"]},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center}
.stage{padding:16px;border-radius:11px;background:var(--surface);border:1px solid var(--border);text-align:center}
.winner{font:700 22px/1.3 inherit;color:var(--accent);min-height:30px}
.row{display:flex;gap:6px}.row input{flex:1}
.btn-primary{background:linear-gradient(135deg,#c8f6ea,#87d0c9);color:#13353d;border-color:transparent;font-weight:600;cursor:pointer}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:4px 9px;border-radius:99px;background:var(--surface);border:1px solid var(--border);font-size:12px}
.chip button{border:0;background:none;color:var(--muted);padding:0 2px;cursor:pointer}
</style>
<div class="wrap">
  <div class="top"><strong id="d-title">What's next?</strong><button id="spin-btn" class="btn-primary">Pick One</button></div>
  <div class="stage"><div class="winner" id="winner">Press Pick One!</div></div>
  <form class="row" id="opt-form"><input id="opt-in" placeholder="Add an option..."><button type="submit">Add</button></form>
  <div class="chips" id="chips"></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const st = window.inklingState.load({ title: cfg.title || "What's next?", options: Array.isArray(cfg.options)&&cfg.options.length ? cfg.options : ['Tacos','Sushi','Pasta','Burgers'], last: '' });
const $ = (id) => document.getElementById(id);
$('d-title').textContent = st.title;
if (st.last) $('winner').textContent = st.last;
const save = () => window.inklingState.save(st);
function render(){
  const box = $('chips'); box.replaceChildren();
  st.options.forEach((opt, i) => {
    const c = document.createElement('span'); c.className='chip';
    const s = document.createElement('span'); s.textContent = opt;
    const b = document.createElement('button'); b.type='button'; b.textContent='×';
    b.onclick = () => { st.options.splice(i,1); save(); render(); };
    c.append(s, b); box.append(c);
  });
}
$('opt-form').onsubmit = (e) => { e.preventDefault(); const v = $('opt-in').value.trim(); if (!v) return; st.options.push(v); $('opt-in').value=''; save(); render(); };
$('spin-btn').onclick = () => {
  if (!st.options.length) return;
  let ticks = 12;
  const iv = setInterval(() => {
    const pick = st.options[Math.floor(Math.random() * st.options.length)];
    $('winner').textContent = pick;
    if (--ticks <= 0) { clearInterval(iv); st.last = pick; save(); }
  }, 65);
};
render();
</script>""",
    },
]

APPLET_PRESETS_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in APPLET_PRESETS}


def list_applet_presets(include_html: bool = True) -> list[dict[str, Any]]:
    if include_html:
        return [dict(p) for p in APPLET_PRESETS]
    return [{k: v for k, v in p.items() if k != "html"} for p in APPLET_PRESETS]


def get_applet_preset(preset_id: str) -> dict[str, Any]:
    key = (preset_id or "").strip().lower()
    if key not in APPLET_PRESETS_BY_ID:
        available = ", ".join(APPLET_PRESETS_BY_ID.keys())
        raise KeyError(f"Unknown applet preset '{preset_id}'. Available presets: {available}")
    return dict(APPLET_PRESETS_BY_ID[key])
