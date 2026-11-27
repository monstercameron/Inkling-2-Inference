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
    {
        "id": "stopwatch",
        "name": "Precision Stopwatch & Laps",
        "category": "time",
        "description": "High-precision stopwatch with millisecond readout, Start/Pause/Reset, Lap split tracking (fastest/slowest highlighted), and one-click copy.",
        "default_config": {"title": "Stopwatch", "autoStart": False},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center}
.readout{text-align:center;padding:12px 8px;border-radius:11px;background:var(--surface);border:1px solid var(--border)}
.big{font:700 34px/1 Consolas,monospace;letter-spacing:.03em;color:var(--accent)}
.sub{font:12px/1.3 Consolas,monospace;color:var(--muted);margin-top:4px}
.row{display:flex;gap:6px}.row button{flex:1;cursor:pointer}
.btn-primary{background:linear-gradient(135deg,#c8f6ea,#87d0c9);color:#13353d;border-color:transparent;font-weight:600}
.laps{display:flex;flex-direction:column;gap:4px;max-height:140px;overflow:auto}
.lrow{display:flex;justify-content:space-between;align-items:center;padding:5px 9px;border-radius:8px;background:var(--surface);border:1px solid var(--border);font:12px/1.3 Consolas,monospace}
.badge{font-size:10px;padding:1px 6px;border-radius:99px;font-family:system-ui,sans-serif}
.badge.fast{background:rgba(140,232,194,.2);color:#9ff3d1}.badge.slow{background:rgba(248,113,113,.2);color:#fca5a5}
</style>
<div class="wrap">
  <div class="top"><strong id="sw-title">Stopwatch</strong><button id="copy-laps" type="button" style="font-size:11.5px;padding:4px 8px">Copy laps</button></div>
  <div class="readout"><div class="big" id="elapsed">00:00.00</div><div class="sub" id="lap-cur">Lap 1 · 00:00.00</div></div>
  <div class="row"><button id="toggle-btn" class="btn-primary">Start</button><button id="lap-btn" disabled>Lap</button><button id="reset-btn">Reset</button></div>
  <div class="laps" id="laps"></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const st = window.inklingState.load({ title: cfg.title || 'Stopwatch', baseMs: 0, startedAt: cfg.autoStart ? Date.now() : null, laps: [] });
const $ = (id) => document.getElementById(id);
$('sw-title').textContent = st.title;
const save = () => window.inklingState.save(st);
function nowMs(){ return st.baseMs + (st.startedAt ? Date.now() - st.startedAt : 0); }
function fmt(ms){
  ms = Math.max(0, Math.floor(ms));
  const cs = Math.floor((ms % 1000) / 10), s = Math.floor(ms / 1000) % 60, m = Math.floor(ms / 60000) % 60, h = Math.floor(ms / 3600000);
  return (h ? String(h).padStart(2,'0')+':' : '') + String(m).padStart(2,'0') + ':' + String(s).padStart(2,'0') + '.' + String(cs).padStart(2,'0');
}
function renderLaps(){
  const box = $('laps'); box.replaceChildren();
  if (!st.laps.length) return;
  const splits = st.laps.map((l) => l.split);
  const minS = splits.length > 1 ? Math.min(...splits) : -1;
  const maxS = splits.length > 1 ? Math.max(...splits) : -1;
  st.laps.forEach((l, i) => {
    const r = document.createElement('div'); r.className = 'lrow';
    const left = document.createElement('span'); left.textContent = '#' + (st.laps.length - i);
    const mid = document.createElement('span'); mid.textContent = '+' + fmt(l.split);
    const right = document.createElement('span'); right.textContent = fmt(l.total);
    if (l.split === minS) { const b = document.createElement('span'); b.className='badge fast'; b.textContent='Fast'; left.append(' ', b); }
    else if (l.split === maxS) { const b = document.createElement('span'); b.className='badge slow'; b.textContent='Slow'; left.append(' ', b); }
    r.append(left, mid, right); box.append(r);
  });
}
function draw(){
  const tot = nowMs();
  const prevTotal = st.laps.length ? st.laps[0].total : 0;
  $('elapsed').textContent = fmt(tot);
  $('lap-cur').textContent = 'Lap ' + (st.laps.length + 1) + ' · ' + fmt(tot - prevTotal);
  const running = Boolean(st.startedAt);
  $('toggle-btn').textContent = running ? 'Pause' : (tot > 0 ? 'Resume' : 'Start');
  $('lap-btn').disabled = !running;
}
$('toggle-btn').onclick = () => {
  if (st.startedAt) { st.baseMs += Date.now() - st.startedAt; st.startedAt = null; }
  else { st.startedAt = Date.now(); }
  save(); draw();
};
$('lap-btn').onclick = () => {
  if (!st.startedAt) return;
  const tot = nowMs(), prev = st.laps.length ? st.laps[0].total : 0;
  st.laps.unshift({ total: tot, split: tot - prev });
  save(); renderLaps(); draw();
};
$('reset-btn').onclick = () => { st.baseMs = 0; st.startedAt = null; st.laps = []; save(); renderLaps(); draw(); };
$('copy-laps').onclick = async () => {
  const txt = st.laps.map((l, i) => 'Lap ' + (st.laps.length - i) + ': +' + fmt(l.split) + ' (' + fmt(l.total) + ')').join('\n') || fmt(nowMs());
  try { await navigator.clipboard.writeText(txt); $('copy-laps').textContent = 'Copied'; setTimeout(() => $('copy-laps').textContent = 'Copy laps', 1200); } catch {}
};
renderLaps(); draw(); setInterval(draw, 45);
</script>""",
    },
    {
        "id": "slider",
        "name": "Interactive Live Slider",
        "category": "controls",
        "description": "Precision range slider with live value readout, quick preset buttons, optional mute/reset, and native Inkling Action bridge for controlling local OS APIs (volume, brightness) or smart-home dimmers.",
        "default_config": {"title": "Control Slider", "min": 0, "max": 100, "step": 1, "value": 50, "unit": "%", "presets": [0, 25, 50, 75, 100], "action": "", "readAction": "", "debounceMs": 90},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.title{font-weight:600;font-size:14.5px}
.pill{font-size:11px;padding:3px 8px;border-radius:99px;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.pill.ok{color:#9ff3d1;border-color:rgba(140,232,194,.4)}.pill.err{color:#fca5a5;border-color:rgba(248,113,113,.45)}
.stage{padding:12px 14px;border-radius:11px;background:var(--surface);border:1px solid var(--border);display:flex;flex-direction:column;gap:10px}
.val-row{display:flex;justify-content:space-between;align-items:baseline}
.val{font:700 30px/1 Consolas,monospace;color:var(--accent)}
.bounds{font-size:11.5px;color:var(--muted)}
input[type=range]{width:100%;accent-color:#8ce8c2;cursor:pointer;padding:0;border:0;background:transparent;height:24px}
.row{display:flex;gap:6px;flex-wrap:wrap}
.row button{flex:1;min-width:44px;font-size:12px;padding:5px 8px;cursor:pointer}
.row button.active{background:rgba(163,232,223,.22);border-color:rgba(163,232,223,.55);color:#e8fffc;font-weight:600}
</style>
<div class="wrap">
  <div class="top"><span class="title" id="s-title">Control Slider</span><span class="pill" id="s-status">Ready</span></div>
  <div class="stage">
    <div class="val-row"><div class="val" id="s-val">50%</div><div class="bounds" id="s-bounds">0 – 100%</div></div>
    <input id="s-range" type="range" min="0" max="100" step="1" value="50" aria-label="Slider value">
    <div class="row" id="s-presets"></div>
  </div>
  <div class="row" id="s-tools">
    <button id="s-dec" type="button">− Step</button>
    <button id="s-mute" type="button" style="display:none">Mute</button>
    <button id="s-inc" type="button">+ Step</button>
    <button id="s-sync" type="button" style="display:none">Refresh</button>
  </div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const minV = Number.isFinite(Number(cfg.min)) ? Number(cfg.min) : 0;
const maxV = Number.isFinite(Number(cfg.max)) ? Number(cfg.max) : 100;
const stepV = Number(cfg.step) > 0 ? Number(cfg.step) : 1;
const unit = cfg.unit !== undefined ? String(cfg.unit) : '%';
const actionName = String(cfg.action || '').trim();
const readAction = String(cfg.readAction || '').trim();
const debounceMs = Math.max(20, Number(cfg.debounceMs) || 90);
const presets = Array.isArray(cfg.presets) ? cfg.presets : [minV, Math.round(minV + (maxV-minV)*0.25), Math.round(minV + (maxV-minV)*0.5), Math.round(minV + (maxV-minV)*0.75), maxV];
const st = window.inklingState.load({ value: Number.isFinite(Number(cfg.value)) ? Number(cfg.value) : Math.round((minV+maxV)/2), muted: Boolean(cfg.muted) });
const $ = (id) => document.getElementById(id);
const range = $('s-range');
range.min = String(minV); range.max = String(maxV); range.step = String(stepV);
$('s-title').textContent = cfg.title || cfg.label || 'Control Slider';
$('s-bounds').textContent = minV + unit + ' – ' + maxV + unit;
if (readAction) $('s-sync').style.display = '';
if (cfg.showMute || /vol|audio|sound/i.test($('s-title').textContent)) $('s-mute').style.display = '';
function setStatus(txt, cls){ const el = $('s-status'); el.textContent = txt; el.className = 'pill' + (cls ? ' ' + cls : ''); }
function draw(){
  range.value = String(st.value);
  $('s-val').textContent = (st.muted ? 'Muted · ' : '') + st.value + unit;
  $('s-mute').textContent = st.muted ? 'Unmute' : 'Mute';
  $('s-mute').classList.toggle('active', Boolean(st.muted));
  document.querySelectorAll('#s-presets button').forEach((b) => b.classList.toggle('active', Number(b.dataset.v) === Number(st.value)));
}
let timer = null;
async function dispatch(extra){
  window.inklingState.save(st);
  if (!actionName || !window.inklingAction) { setStatus('Local', ''); return; }
  setStatus('Applying…', '');
  const payload = Object.assign({ value: Number(st.value), muted: Boolean(st.muted) }, cfg.payload || {}, extra || {});
  const res = await window.inklingAction(actionName, payload);
  if (res && res.ok) {
    if (res.value !== undefined && Number.isFinite(Number(res.value))) st.value = Number(res.value);
    if (res.muted !== undefined) st.muted = Boolean(res.muted);
    window.inklingState.save(st); draw();
    setStatus('Synced', 'ok');
  } else {
    setStatus((res && res.error) ? String(res.error).slice(0, 38) : 'Error', 'err');
  }
}
function scheduleDispatch(){ clearTimeout(timer); timer = setTimeout(() => dispatch(), debounceMs); }
async function syncRead(){
  if (!readAction || !window.inklingAction) return;
  setStatus('Reading…', '');
  const res = await window.inklingAction(readAction, cfg.readPayload || {});
  if (res && res.ok) {
    const v = res.value !== undefined ? res.value : (res.volume !== undefined ? res.volume : (res.data && res.data.value));
    if (v !== undefined && Number.isFinite(Number(v))) st.value = Number(v);
    if (res.muted !== undefined) st.muted = Boolean(res.muted);
    window.inklingState.save(st); draw();
    setStatus('Live', 'ok');
  } else {
    setStatus((res && res.error) ? String(res.error).slice(0, 38) : 'Offline', 'err');
  }
}
const pbox = $('s-presets');
presets.forEach((p) => {
  const b = document.createElement('button'); b.type='button'; b.dataset.v = String(p); b.textContent = p + unit;
  b.onclick = () => { st.value = Number(p); st.muted = false; draw(); dispatch(); };
  pbox.append(b);
});
range.oninput = (e) => { st.value = Number(e.target.value); if (st.value > minV) st.muted = false; draw(); scheduleDispatch(); };
range.onchange = (e) => { clearTimeout(timer); st.value = Number(e.target.value); draw(); dispatch(); };
$('s-dec').onclick = () => { st.value = Math.max(minV, Number((st.value - stepV).toFixed(4))); draw(); dispatch(); };
$('s-inc').onclick = () => { st.value = Math.min(maxV, Number((st.value + stepV).toFixed(4))); draw(); dispatch(); };
$('s-mute').onclick = () => { st.muted = !st.muted; draw(); dispatch({ muted: st.muted }); };
$('s-sync').onclick = () => syncRead();
draw();
if (actionName) setStatus('Linked: ' + actionName, 'ok');
if (readAction) syncRead();
</script>""",
    },
    {
        "id": "toggle",
        "name": "Switch & Toggle Deck",
        "category": "controls",
        "description": "Single or multi-switch toggle panel with animated switches, status readouts, and native Inkling Action bridge for lights, smart plugs, mute, dark mode, or feature flags.",
        "default_config": {"title": "Switches", "items": [{"id": "power", "label": "Power", "on": False, "action": "", "readAction": ""}]},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:9px}
.top{display:flex;justify-content:space-between;align-items:center}
.pill{font-size:11px;padding:3px 8px;border-radius:99px;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.pill.ok{color:#9ff3d1;border-color:rgba(140,232,194,.4)}.pill.err{color:#fca5a5;border-color:rgba(248,113,113,.45)}
.list{display:flex;flex-direction:column;gap:7px}
.row{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:10px 12px;border-radius:10px;background:var(--surface);border:1px solid var(--border)}
.info{display:flex;flex-direction:column;gap:2px}
.name{font-weight:600;font-size:13.5px}.sub{font-size:11.5px;color:var(--muted)}
.sw{position:relative;width:46px;height:26px;border-radius:99px;background:rgba(190,224,239,.18);border:1px solid var(--border);cursor:pointer;transition:background .18s;padding:0;flex-shrink:0}
.sw::after{content:'';position:absolute;top:2px;left:2px;width:20px;height:20px;border-radius:50%;background:#dbeff7;transition:transform .18s}
.sw.on{background:linear-gradient(135deg,#8ce8c2,#66adb4);border-color:transparent}
.sw.on::after{transform:translateX(20px);background:#0c242b}
</style>
<div class="wrap">
  <div class="top"><strong id="t-title">Switches</strong><span class="pill" id="t-status">Ready</span></div>
  <div class="list" id="t-list"></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const seedItems = Array.isArray(cfg.items) && cfg.items.length
  ? cfg.items
  : [{ id: cfg.id || 'switch_1', label: cfg.label || cfg.title || 'Power', subtitle: cfg.subtitle || '', on: Boolean(cfg.on ?? cfg.value), action: cfg.action || '', readAction: cfg.readAction || '', payload: cfg.payload || {} }];
const st = window.inklingState.load({ items: seedItems.map((it, i) => ({ id: it.id || ('sw_'+i), label: it.label || ('Switch '+(i+1)), subtitle: it.subtitle || '', on: Boolean(it.on), action: it.action || cfg.action || '', readAction: it.readAction || cfg.readAction || '', payload: it.payload || {} })) });
const $ = (id) => document.getElementById(id);
$('t-title').textContent = cfg.title || 'Switches';
function setStatus(txt, cls){ const el=$('t-status'); el.textContent=txt; el.className='pill'+(cls?' '+cls:''); }
function render(){
  const box = $('t-list'); box.replaceChildren();
  st.items.forEach((item) => {
    const row = document.createElement('div'); row.className = 'row';
    const info = document.createElement('div'); info.className = 'info';
    const nm = document.createElement('span'); nm.className = 'name'; nm.textContent = item.label;
    const sub = document.createElement('span'); sub.className = 'sub'; sub.textContent = item.subtitle || (item.on ? 'On' : 'Off');
    info.append(nm, sub);
    const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'sw' + (item.on ? ' on' : '');
    btn.setAttribute('role', 'switch'); btn.setAttribute('aria-checked', String(item.on)); btn.setAttribute('aria-label', item.label);
    btn.onclick = async () => {
      item.on = !item.on;
      window.inklingState.save(st); render();
      if (!item.action || !window.inklingAction) { setStatus(item.label + ': ' + (item.on ? 'On' : 'Off'), 'ok'); return; }
      setStatus('Updating…', '');
      const res = await window.inklingAction(item.action, Object.assign({ id: item.id, on: item.on, value: item.on }, item.payload || {}));
      if (res && res.ok) {
        if (res.on !== undefined) item.on = Boolean(res.on);
        else if (res.muted !== undefined) item.on = Boolean(res.muted);
        window.inklingState.save(st); render();
        setStatus('Synced', 'ok');
      } else {
        setStatus((res && res.error) ? String(res.error).slice(0, 36) : 'Error', 'err');
      }
    };
    row.append(info, btn); box.append(row);
  });
}
async function syncAll(){
  for (const item of st.items) {
    if (item.readAction && window.inklingAction) {
      const res = await window.inklingAction(item.readAction, Object.assign({ id: item.id }, item.payload || {}));
      if (res && res.ok) {
        if (res.on !== undefined) item.on = Boolean(res.on);
        else if (res.muted !== undefined) item.on = Boolean(res.muted);
        else if (typeof res.value === 'boolean') item.on = res.value;
      }
    }
  }
  window.inklingState.save(st); render();
}
render(); syncAll();
</script>""",
    },
    {
        "id": "button_pad",
        "name": "Action Button Pad",
        "category": "controls",
        "description": "Customizable macro & remote-control button grid wired to Inkling Actions (scenes, media controls, Wake-on-LAN, scripts, webhooks) with live response log.",
        "default_config": {"title": "Quick Actions", "columns": 3, "buttons": [{"label": "Action 1", "action": "", "payload": {}}, {"label": "Action 2", "action": "", "payload": {}}, {"label": "Action 3", "action": "", "payload": {}}]},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center}
.pill{font-size:11px;padding:3px 8px;border-radius:99px;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.pill.ok{color:#9ff3d1;border-color:rgba(140,232,194,.4)}.pill.err{color:#fca5a5;border-color:rgba(248,113,113,.45)}
.grid{display:grid;gap:8px}
.pad-btn{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;padding:12px 8px;border-radius:10px;background:var(--surface);border:1px solid var(--border);color:var(--text);cursor:pointer;font-weight:600;font-size:13px;transition:transform .08s,background .15s}
.pad-btn:active{transform:scale(.97)}
.pad-btn.primary{background:linear-gradient(135deg,rgba(200,246,234,.22),rgba(135,208,201,.18));border-color:rgba(163,232,223,.45)}
.pad-btn.danger{background:rgba(248,113,113,.14);border-color:rgba(248,113,113,.4);color:#fecaca}
.pad-btn .ic{font-size:18px;line-height:1}
.log{font:11.5px/1.4 Consolas,monospace;color:var(--muted);padding:7px 9px;border-radius:8px;background:rgba(0,0,0,.22);border:1px solid var(--border);min-height:28px;white-space:pre-wrap;word-break:break-word}
</style>
<div class="wrap">
  <div class="top"><strong id="bp-title">Quick Actions</strong><span class="pill" id="bp-status">Ready</span></div>
  <div class="grid" id="bp-grid"></div>
  <div class="log" id="bp-log">Press a button to run its action.</div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const buttons = Array.isArray(cfg.buttons) && cfg.buttons.length ? cfg.buttons : [{ label: 'Ping', icon: '⚡', action: cfg.action || '', payload: cfg.payload || {} }];
const cols = Math.max(1, Math.min(4, Number(cfg.columns) || Math.min(3, buttons.length)));
const st = window.inklingState.load({ lastLog: '' });
const $ = (id) => document.getElementById(id);
$('bp-title').textContent = cfg.title || 'Quick Actions';
$('bp-grid').style.gridTemplateColumns = 'repeat(' + cols + ', minmax(0, 1fr))';
if (st.lastLog) $('bp-log').textContent = st.lastLog;
function setStatus(txt, cls){ const el=$('bp-status'); el.textContent=txt; el.className='pill'+(cls?' '+cls:''); }
buttons.forEach((b) => {
  const el = document.createElement('button');
  el.type = 'button';
  el.className = 'pad-btn' + (b.tone === 'primary' ? ' primary' : b.tone === 'danger' ? ' danger' : '');
  if (b.icon) { const ic = document.createElement('span'); ic.className='ic'; ic.textContent = b.icon; el.append(ic); }
  const lb = document.createElement('span'); lb.textContent = b.label || 'Run'; el.append(lb);
  el.onclick = async () => {
    const act = b.action || cfg.action || '';
    const ts = new Date().toLocaleTimeString([], { hour:'2-digit', minute:'2-digit', second:'2-digit' });
    if (!act || !window.inklingAction) {
      st.lastLog = '[' + ts + '] Pressed "' + (b.label || 'Button') + '" (no backend action linked)';
      $('bp-log').textContent = st.lastLog; window.inklingState.save(st); setStatus('Clicked', 'ok'); return;
    }
    setStatus('Running…', '');
    const res = await window.inklingAction(act, b.payload || { button: b.label });
    if (res && res.ok) {
      const summary = res.message || (res.value !== undefined ? String(res.value) : JSON.stringify(res.data ?? res).slice(0, 140));
      st.lastLog = '[' + ts + '] ' + b.label + ' → ' + summary;
      setStatus('Done', 'ok');
    } else {
      st.lastLog = '[' + ts + '] ' + b.label + ' error: ' + ((res && res.error) || 'Failed');
      setStatus('Error', 'err');
    }
    $('bp-log').textContent = st.lastLog;
    window.inklingState.save(st);
  };
  $('bp-grid').append(el);
});
</script>""",
    },
    {
        "id": "color_picker",
        "name": "Smart Light & Color Controller",
        "category": "controls",
        "description": "RGB color picker, warm-to-cool Kelvin presets, brightness slider, and power switch wired to Inkling Actions (WLED, Philips Hue, Home Assistant, LIFX).",
        "default_config": {"title": "Smart Light", "hex": "#8ce8c2", "brightness": 80, "on": True, "action": "", "readAction": ""},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.pill{font-size:11px;padding:3px 8px;border-radius:99px;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.pill.ok{color:#9ff3d1;border-color:rgba(140,232,194,.4)}.pill.err{color:#fca5a5;border-color:rgba(248,113,113,.45)}
.card{display:flex;flex-direction:column;gap:10px;padding:12px;border-radius:11px;background:var(--surface);border:1px solid var(--border)}
.head-row{display:flex;align-items:center;gap:10px}
.swatch-preview{width:42px;height:42px;border-radius:10px;border:1px solid var(--border);flex-shrink:0}
.hex-meta{flex:1;font:12.5px/1.35 Consolas,monospace}
.swatches{display:flex;gap:6px;flex-wrap:wrap}
.dot{width:26px;height:26px;border-radius:50%;border:2px solid rgba(255,255,255,.22);cursor:pointer;padding:0}
input[type=range]{width:100%;accent-color:#8ce8c2;padding:0;border:0;background:transparent}
.brow{display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}
</style>
<div class="wrap">
  <div class="top"><strong id="c-title">Smart Light</strong><div style="display:flex;gap:6px;align-items:center"><button id="c-power" type="button" style="font-size:12px;padding:4px 10px">On</button><span class="pill" id="c-status">Ready</span></div></div>
  <div class="card">
    <div class="head-row">
      <div class="swatch-preview" id="c-prev"></div>
      <div class="hex-meta"><div id="c-hex">#8CE8C2</div><div style="color:var(--muted)" id="c-rgb">rgb(140, 232, 194)</div></div>
      <input id="c-pick" type="color" value="#8ce8c2" aria-label="Pick color" style="width:44px;height:36px;padding:2px;cursor:pointer">
    </div>
    <div class="swatches" id="c-swatches"></div>
    <div class="brow"><span>Brightness</span><strong id="c-bval">80%</strong></div>
    <input id="c-bright" type="range" min="1" max="100" value="80" aria-label="Brightness">
  </div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const actionName = String(cfg.action || '').trim();
const st = window.inklingState.load({ hex: cfg.hex || '#8ce8c2', brightness: Number(cfg.brightness) || 80, on: cfg.on !== false });
const $ = (id) => document.getElementById(id);
$('c-title').textContent = cfg.title || 'Smart Light';
const palette = ['#ffd4a3','#fff1e0','#d8eeff','#ff6b6b','#ffa94d','#ffd43b','#8ce8c2','#4dabf7','#b197fc','#f06595'];
function hexToRgb(h){ const n = parseInt(h.replace('#',''), 16); return { r:(n>>16)&255, g:(n>>8)&255, b:n&255 }; }
function setStatus(txt, cls){ const el=$('c-status'); el.textContent=txt; el.className='pill'+(cls?' '+cls:''); }
function draw(){
  const rgb = hexToRgb(st.hex);
  $('c-prev').style.background = st.on ? st.hex : '#1a2634';
  $('c-prev').style.opacity = st.on ? String(0.25 + 0.75 * (st.brightness/100)) : '0.4';
  $('c-hex').textContent = st.hex.toUpperCase();
  $('c-rgb').textContent = 'rgb(' + rgb.r + ', ' + rgb.g + ', ' + rgb.b + ')';
  $('c-pick').value = st.hex;
  $('c-bright').value = String(st.brightness);
  $('c-bval').textContent = st.brightness + '%';
  $('c-power').textContent = st.on ? 'Power: On' : 'Power: Off';
}
let timer = null;
async function send(){
  window.inklingState.save(st);
  if (!actionName || !window.inklingAction) { setStatus('Local', ''); return; }
  setStatus('Sending…', '');
  const rgb = hexToRgb(st.hex);
  const res = await window.inklingAction(actionName, Object.assign({ on: st.on, hex: st.hex, r: rgb.r, g: rgb.g, b: rgb.b, brightness: st.brightness }, cfg.payload || {}));
  setStatus(res && res.ok ? 'Synced' : ((res && res.error) ? String(res.error).slice(0,32) : 'Error'), res && res.ok ? 'ok' : 'err');
}
function sched(){ clearTimeout(timer); timer = setTimeout(send, 100); }
palette.forEach((h) => {
  const b = document.createElement('button'); b.type='button'; b.className='dot'; b.style.background=h; b.title=h;
  b.onclick = () => { st.hex = h; st.on = true; draw(); send(); };
  $('c-swatches').append(b);
});
$('c-pick').oninput = (e) => { st.hex = e.target.value; st.on = true; draw(); sched(); };
$('c-bright').oninput = (e) => { st.brightness = Number(e.target.value); st.on = true; draw(); sched(); };
$('c-power').onclick = () => { st.on = !st.on; draw(); send(); };
draw();
</script>""",
    },
    {
        "id": "thermostat",
        "name": "Smart Thermostat Dial",
        "category": "controls",
        "description": "Climate control panel with target vs current temperature readout, +/- controls, HVAC mode selector (Heat/Cool/Auto/Off), and Inkling Action bridge.",
        "default_config": {"title": "Thermostat", "target": 71, "current": 70, "min": 55, "max": 85, "unit": "°F", "mode": "Auto", "modes": ["Heat", "Cool", "Auto", "Off"], "action": "", "readAction": ""},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center}
.pill{font-size:11px;padding:3px 8px;border-radius:99px;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.pill.ok{color:#9ff3d1;border-color:rgba(140,232,194,.4)}.pill.err{color:#fca5a5;border-color:rgba(248,113,113,.45)}
.dial{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px;border-radius:12px;background:var(--surface);border:1px solid var(--border)}
.step-btn{width:46px;height:46px;border-radius:50%;font-size:22px;font-weight:700;cursor:pointer}
.mid{text-align:center}
.target{font:700 36px/1 Consolas,monospace;color:var(--accent)}
.cur{font-size:12px;color:var(--muted);margin-top:4px}
.modes{display:flex;gap:6px}.modes button{flex:1;font-size:12px;cursor:pointer}
.modes button.active{background:rgba(163,232,223,.22);border-color:rgba(163,232,223,.55);color:#e8fffc;font-weight:600}
</style>
<div class="wrap">
  <div class="top"><strong id="th-title">Thermostat</strong><span class="pill" id="th-status">Ready</span></div>
  <div class="dial">
    <button class="step-btn" id="th-down" type="button" aria-label="Decrease temperature">−</button>
    <div class="mid"><div class="target" id="th-target">71°F</div><div class="cur" id="th-cur">Current: 70°F · Auto</div></div>
    <button class="step-btn" id="th-up" type="button" aria-label="Increase temperature">+</button>
  </div>
  <div class="modes" id="th-modes"></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const minT = Number(cfg.min) || 55, maxT = Number(cfg.max) || 85, unit = cfg.unit || '°F';
const modes = Array.isArray(cfg.modes) && cfg.modes.length ? cfg.modes : ['Heat', 'Cool', 'Auto', 'Off'];
const actionName = String(cfg.action || '').trim(), readAction = String(cfg.readAction || '').trim();
const st = window.inklingState.load({ target: Number(cfg.target) || 71, current: Number(cfg.current) || 70, mode: cfg.mode || modes[0] });
const $ = (id) => document.getElementById(id);
$('th-title').textContent = cfg.title || 'Thermostat';
function setStatus(txt, cls){ const el=$('th-status'); el.textContent=txt; el.className='pill'+(cls?' '+cls:''); }
function draw(){
  $('th-target').textContent = st.mode === 'Off' ? 'OFF' : (st.target + unit);
  $('th-cur').textContent = 'Current: ' + st.current + unit + ' · ' + st.mode;
  document.querySelectorAll('#th-modes button').forEach((b) => b.classList.toggle('active', b.dataset.m === st.mode));
}
async function send(){
  window.inklingState.save(st);
  if (!actionName || !window.inklingAction) { setStatus('Local', ''); return; }
  setStatus('Applying…', '');
  const res = await window.inklingAction(actionName, Object.assign({ target: st.target, mode: st.mode, unit }, cfg.payload || {}));
  setStatus(res && res.ok ? 'Synced' : ((res && res.error) ? String(res.error).slice(0,32) : 'Error'), res && res.ok ? 'ok' : 'err');
}
modes.forEach((m) => {
  const b = document.createElement('button'); b.type='button'; b.dataset.m = m; b.textContent = m;
  b.onclick = () => { st.mode = m; draw(); send(); };
  $('th-modes').append(b);
});
$('th-down').onclick = () => { st.target = Math.max(minT, st.target - 1); draw(); send(); };
$('th-up').onclick = () => { st.target = Math.min(maxT, st.target + 1); draw(); send(); };
draw();
if (readAction && window.inklingAction) {
  window.inklingAction(readAction, cfg.readPayload || {}).then((res) => {
    if (res && res.ok) {
      if (res.target !== undefined) st.target = Number(res.target);
      if (res.current !== undefined) st.current = Number(res.current);
      if (res.mode) st.mode = String(res.mode);
      window.inklingState.save(st); draw(); setStatus('Live', 'ok');
    }
  });
}
</script>""",
    },
    {
        "id": "media_remote",
        "name": "Media & Volume Remote",
        "category": "controls",
        "description": "Transport deck (Prev, Play/Pause, Next, Stop, Mute) plus live volume slider wired to Windows media/audio APIs or network players (Spotify, Roku, Kodi, Sonos).",
        "default_config": {"title": "Media Remote", "volume": 50, "muted": False, "action": "", "volumeAction": "", "readAction": ""},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center}
.pill{font-size:11px;padding:3px 8px;border-radius:99px;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.pill.ok{color:#9ff3d1;border-color:rgba(140,232,194,.4)}.pill.err{color:#fca5a5;border-color:rgba(248,113,113,.45)}
.deck{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.deck button{padding:11px 6px;font-size:15px;cursor:pointer;border-radius:10px}
.play{background:linear-gradient(135deg,#c8f6ea,#87d0c9);color:#13353d;border-color:transparent;font-weight:700}
.vol{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:10px;background:var(--surface);border:1px solid var(--border)}
.vol input{flex:1;accent-color:#8ce8c2;border:0;background:transparent;padding:0}
.vol-num{font:600 13px/1 Consolas,monospace;color:var(--accent);min-width:38px;text-align:right}
</style>
<div class="wrap">
  <div class="top"><strong id="mr-title">Media Remote</strong><span class="pill" id="mr-status">Ready</span></div>
  <div class="deck">
    <button type="button" data-cmd="prev" title="Previous">⏮</button>
    <button type="button" data-cmd="play_pause" class="play" title="Play / Pause">⏯</button>
    <button type="button" data-cmd="next" title="Next">⏭</button>
    <button type="button" data-cmd="stop" title="Stop">⏹</button>
  </div>
  <div class="vol">
    <button id="mr-mute" type="button" style="padding:5px 9px;font-size:13px">🔊</button>
    <input id="mr-vol" type="range" min="0" max="100" value="50" aria-label="Volume">
    <span class="vol-num" id="mr-vtxt">50%</span>
  </div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const actionName = String(cfg.action || '').trim();
const volAction = String(cfg.volumeAction || cfg.action || '').trim();
const readAction = String(cfg.readAction || '').trim();
const st = window.inklingState.load({ volume: Number.isFinite(Number(cfg.volume)) ? Number(cfg.volume) : 50, muted: Boolean(cfg.muted) });
const $ = (id) => document.getElementById(id);
$('mr-title').textContent = cfg.title || 'Media Remote';
function setStatus(txt, cls){ const el=$('mr-status'); el.textContent=txt; el.className='pill'+(cls?' '+cls:''); }
function draw(){ $('mr-vol').value = String(st.volume); $('mr-vtxt').textContent = st.muted ? 'MUTE' : (st.volume + '%'); $('mr-mute').textContent = st.muted ? '🔇' : '🔊'; }
async function sendCmd(cmd, extra){
  if (!actionName || !window.inklingAction) { setStatus(cmd, ''); return; }
  setStatus('Sending…', '');
  const res = await window.inklingAction(actionName, Object.assign({ command: cmd }, extra || {}));
  setStatus(res && res.ok ? cmd : ((res && res.error) ? String(res.error).slice(0,30) : 'Error'), res && res.ok ? 'ok' : 'err');
}
let vTimer = null;
async function sendVol(){
  window.inklingState.save(st);
  if (!volAction || !window.inklingAction) return;
  const res = await window.inklingAction(volAction, { command: 'volume', value: st.volume, muted: st.muted });
  if (res && res.ok) setStatus('Vol ' + st.volume + '%', 'ok');
  else setStatus((res && res.error) ? String(res.error).slice(0,30) : 'Error', 'err');
}
document.querySelectorAll('[data-cmd]').forEach((b) => b.onclick = () => sendCmd(b.dataset.cmd));
$('mr-mute').onclick = () => { st.muted = !st.muted; draw(); sendVol(); };
$('mr-vol').oninput = (e) => { st.volume = Number(e.target.value); st.muted = false; draw(); clearTimeout(vTimer); vTimer = setTimeout(sendVol, 90); };
draw();
if (readAction && window.inklingAction) {
  window.inklingAction(readAction, {}).then((res) => {
    if (res && res.ok) {
      if (res.value !== undefined) st.volume = Number(res.value);
      if (res.muted !== undefined) st.muted = Boolean(res.muted);
      draw(); setStatus('Live', 'ok');
    }
  });
}
</script>""",
    },
    {
        "id": "status_monitor",
        "name": "Live Telemetry & Status Monitor",
        "category": "controls",
        "description": "Auto-refreshing sensor & system telemetry dashboard (CPU/RAM/GPU, LAN service pings, Home Assistant sensors) powered by an Inkling readAction.",
        "default_config": {"title": "Live Monitor", "readAction": "", "pollMs": 3000, "metrics": []},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(115px,1fr));gap:8px}
.tile{padding:10px 11px;border-radius:10px;background:var(--surface);border:1px solid var(--border);display:flex;flex-direction:column;gap:3px}
.k{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.v{font:700 20px/1.2 Consolas,monospace;color:var(--accent)}
.s{font-size:11px;color:var(--muted)}
.tile.warn .v{color:#fde68a}.tile.err .v{color:#fca5a5}
.foot{display:flex;justify-content:space-between;align-items:center;font-size:11.5px;color:var(--muted)}
</style>
<div class="wrap">
  <div class="top"><strong id="sm-title">Live Monitor</strong><button id="sm-refresh" type="button" style="font-size:12px;padding:4px 10px">Refresh</button></div>
  <div class="grid" id="sm-grid"></div>
  <div class="foot"><span id="sm-state">Idle</span><span id="sm-time">--:--:--</span></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const readAction = String(cfg.readAction || cfg.action || '').trim();
const pollMs = Number(cfg.pollMs) > 0 ? Math.max(1000, Number(cfg.pollMs)) : 0;
const st = window.inklingState.load({ metrics: Array.isArray(cfg.metrics) ? cfg.metrics : [] });
const $ = (id) => document.getElementById(id);
$('sm-title').textContent = cfg.title || 'Live Monitor';
function render(){
  const g = $('sm-grid'); g.replaceChildren();
  const list = st.metrics || [];
  if (!list.length) {
    const empty = document.createElement('div'); empty.className='tile'; empty.textContent = readAction ? 'Waiting for first reading…' : 'Link a readAction to stream live metrics.';
    g.append(empty); return;
  }
  list.forEach((m) => {
    const t = document.createElement('div'); t.className = 'tile' + (m.status === 'warn' ? ' warn' : m.status === 'err' ? ' err' : '');
    const k = document.createElement('div'); k.className='k'; k.textContent = m.label || m.key || 'Metric';
    const v = document.createElement('div'); v.className='v'; v.textContent = String(m.value ?? '—') + (m.unit || '');
    t.append(k, v);
    if (m.detail) { const s = document.createElement('div'); s.className='s'; s.textContent = m.detail; t.append(s); }
    g.append(t);
  });
}
async function poll(){
  if (!readAction || !window.inklingAction) return;
  $('sm-state').textContent = 'Refreshing…';
  const res = await window.inklingAction(readAction, cfg.payload || {});
  $('sm-time').textContent = new Date().toLocaleTimeString([], { hour:'2-digit', minute:'2-digit', second:'2-digit' });
  if (res && res.ok) {
    if (Array.isArray(res.metrics)) st.metrics = res.metrics;
    else {
      const skip = new Set(['ok','action','duration_ms','stdout']);
      const src = (res.data && typeof res.data === 'object' && !Array.isArray(res.data)) ? res.data : res;
      st.metrics = Object.entries(src).filter(([k]) => !skip.has(k)).map(([k, v]) => ({ label: k, value: typeof v === 'object' ? JSON.stringify(v) : v }));
    }
    window.inklingState.save(st); render();
    $('sm-state').textContent = 'Live (' + (res.duration_ms || 0) + ' ms)';
  } else {
    $('sm-state').textContent = (res && res.error) ? String(res.error).slice(0, 48) : 'Error';
  }
}
$('sm-refresh').onclick = poll;
render();
if (readAction) { poll(); if (pollMs) setInterval(poll, pollMs); }
</script>""",
    },
    {
        "id": "control_panel",
        "name": "Composite Automation Control Panel",
        "category": "controls",
        "description": "Unified multi-widget control board mixing sliders, toggles, buttons, and live readouts in one card for room dashboards or PC control strips.",
        "default_config": {"title": "Control Panel", "controls": []},
        "html": r"""<style>
.wrap{display:flex;flex-direction:column;gap:10px}
.top{display:flex;justify-content:space-between;align-items:center}
.pill{font-size:11px;padding:3px 8px;border-radius:99px;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.pill.ok{color:#9ff3d1;border-color:rgba(140,232,194,.4)}.pill.err{color:#fca5a5;border-color:rgba(248,113,113,.45)}
.stack{display:flex;flex-direction:column;gap:8px}
.block{padding:10px 12px;border-radius:10px;background:var(--surface);border:1px solid var(--border);display:flex;flex-direction:column;gap:6px}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px}
.val{font:600 13px/1 Consolas,monospace;color:var(--accent)}
input[type=range]{width:100%;accent-color:#8ce8c2;border:0;background:transparent;padding:0}
.sw{position:relative;width:44px;height:24px;border-radius:99px;background:rgba(190,224,239,.18);border:1px solid var(--border);cursor:pointer;padding:0}
.sw::after{content:'';position:absolute;top:2px;left:2px;width:18px;height:18px;border-radius:50%;background:#dbeff7;transition:transform .16s}
.sw.on{background:linear-gradient(135deg,#8ce8c2,#66adb4);border-color:transparent}.sw.on::after{transform:translateX(20px);background:#0c242b}
.btn-row{display:flex;gap:6px;flex-wrap:wrap}.btn-row button{flex:1;min-width:80px;cursor:pointer}
</style>
<div class="wrap">
  <div class="top"><strong id="cp-title">Control Panel</strong><span class="pill" id="cp-status">Ready</span></div>
  <div class="stack" id="cp-stack"></div>
</div>
<script>
const cfg = window.__INKLING_CONFIG__ || {};
const controls = Array.isArray(cfg.controls) ? cfg.controls : [];
const st = window.inklingState.load({ values: {} });
const $ = (id) => document.getElementById(id);
$('cp-title').textContent = cfg.title || 'Control Panel';
function setStatus(txt, cls){ const el=$('cp-status'); el.textContent=txt; el.className='pill'+(cls?' '+cls:''); }
async function run(act, payload){
  if (!act || !window.inklingAction) { setStatus('Local', ''); return null; }
  setStatus('Running…', '');
  const res = await window.inklingAction(act, payload || {});
  setStatus(res && res.ok ? 'Synced' : ((res && res.error) ? String(res.error).slice(0,34) : 'Error'), res && res.ok ? 'ok' : 'err');
  return res;
}
controls.forEach((c, idx) => {
  const id = c.id || ('ctl_' + idx);
  const block = document.createElement('div'); block.className = 'block';
  const kind = String(c.type || 'button').toLowerCase();
  if (kind === 'slider') {
    const unit = c.unit !== undefined ? String(c.unit) : '%';
    let cur = st.values[id] !== undefined ? Number(st.values[id]) : (Number(c.value) || 0);
    const row = document.createElement('div'); row.className = 'row';
    const lb = document.createElement('span'); lb.textContent = c.label || 'Slider';
    const valEl = document.createElement('span'); valEl.className = 'val'; valEl.textContent = cur + unit;
    row.append(lb, valEl);
    const inp = document.createElement('input'); inp.type='range'; inp.min=String(c.min ?? 0); inp.max=String(c.max ?? 100); inp.step=String(c.step ?? 1); inp.value=String(cur);
    let tm = null;
    inp.oninput = (e) => { cur = Number(e.target.value); st.values[id] = cur; valEl.textContent = cur + unit; window.inklingState.save(st); clearTimeout(tm); tm = setTimeout(() => run(c.action, Object.assign({ id, value: cur }, c.payload || {})), 90); };
    block.append(row, inp);
    if (c.readAction && window.inklingAction) {
      window.inklingAction(c.readAction, c.readPayload || {}).then((r) => {
        if (r && r.ok && r.value !== undefined) { cur = Number(r.value); inp.value = String(cur); valEl.textContent = cur + unit; }
      });
    }
  } else if (kind === 'toggle') {
    let on = st.values[id] !== undefined ? Boolean(st.values[id]) : Boolean(c.on ?? c.value);
    const row = document.createElement('div'); row.className = 'row';
    const lb = document.createElement('span'); lb.textContent = c.label || 'Toggle';
    const sw = document.createElement('button'); sw.type='button'; sw.className = 'sw' + (on ? ' on' : '');
    sw.onclick = async () => { on = !on; st.values[id] = on; sw.className = 'sw' + (on ? ' on' : ''); window.inklingState.save(st); await run(c.action, Object.assign({ id, on, value: on }, c.payload || {})); };
    row.append(lb, sw); block.append(row);
    if (c.readAction && window.inklingAction) {
      window.inklingAction(c.readAction, c.readPayload || {}).then((r) => {
        if (r && r.ok && (r.on !== undefined || r.muted !== undefined)) { on = Boolean(r.on ?? r.muted); sw.className = 'sw' + (on ? ' on' : ''); }
      });
    }
  } else if (kind === 'buttons' && Array.isArray(c.buttons)) {
    if (c.label) { const lb = document.createElement('div'); lb.style.fontSize='12px'; lb.style.color='var(--muted)'; lb.textContent = c.label; block.append(lb); }
    const br = document.createElement('div'); br.className = 'btn-row';
    c.buttons.forEach((b) => {
      const btn = document.createElement('button'); btn.type='button'; btn.textContent = (b.icon ? b.icon + ' ' : '') + (b.label || 'Run');
      btn.onclick = () => run(b.action || c.action, b.payload || { button: b.label });
      br.append(btn);
    });
    block.append(br);
  } else {
    const row = document.createElement('div'); row.className = 'row';
    const lb = document.createElement('span'); lb.textContent = c.label || 'Action';
    const btn = document.createElement('button'); btn.type='button'; btn.textContent = c.buttonLabel || 'Run';
    btn.onclick = () => run(c.action, Object.assign({ id }, c.payload || {}));
    row.append(lb, btn); block.append(row);
  }
  $('cp-stack').append(block);
});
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
