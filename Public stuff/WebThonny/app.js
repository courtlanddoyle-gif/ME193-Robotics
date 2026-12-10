// WebThonny: a Python editor, shell and debugger in the browser, on Pyodide, with LEGO Education preloaded.

const $ = (s) => document.querySelector(s);
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private window */ } },
};

let py = null, rt = null;
let ready = false, running = false, jediReady = false;

const SAMPLE = `# Python in your browser, with LEGO Education (lelib) preloaded.
# Press F5 (the green button) to run. A Bluetooth picker opens: choose your hub.
# See the Examples menu for more.
import time
from lelib import doubleMotor

dm = doubleMotor()
dm.connect()                 # pick your Double Motor
dm.move_steps(2)             # forward two steps
time.sleep(1)                # fine here: the page keeps running
dm.turn_right(90)
dm.stop()
`;

const EXAMPLES = [
  ["ex1_single_motor.py", "1. Single Motor: spin", `# Single Motor: spin it, run it, reverse it.
import time
from lelib import singleMotor

sm = singleMotor()
sm.connect()                 # pick your Single Motor

sm.set_speed(60)
sm.spin(2)                   # two full turns

sm.run(50)                   # run until we say stop
time.sleep(2)
sm.run(-50)                  # negative = the other way
time.sleep(2)
sm.stop()
print("done")
`],
  ["ex2_double_motor_square.py", "2. Double Motor: drive a square", `# Double Motor: drive a square with steps and turns.
from lelib import doubleMotor

dm = doubleMotor()
dm.connect()                 # pick your Double Motor
dm.set_speed(50)

for side in range(4):
    dm.move_steps(2)         # one step = half a wheel turn
    dm.turn_right(90)

dm.stop()
print("back where we started?")
`],
  ["ex3_color_sensor.py", "3. Color Sensor: read colors", `# Color Sensor: print what it sees, twice a second for ten seconds.
import time
from lelib import colorSensor

cs = colorSensor()
cs.connect()                 # pick your Color Sensor

for i in range(20):
    print(cs.detect_color(), "| reflection:", cs.reflection(), "| rgb:", cs.raw_rgb())
    time.sleep(0.5)
`],
  ["ex4_controller_drive.py", "4. Controller: drive a Double Motor", `# Controller + Double Motor: the two levers set the left and right wheel speeds.
# You will be asked to pick two hubs, one after the other.
from lelib import controller, doubleMotor

dm = doubleMotor()
dm.connect()                 # pick the Double Motor first

ctrl = controller()
ctrl.connect()               # then the Controller

print("Push the levers! (about 10 seconds)")
ctrl.drive(dm, t=100)        # 100 updates, 0.1 s each
dm.stop()
`],
  ["ex5_color_traffic_light.py", "5. Color Sensor + Double Motor: traffic light", `# Show a color to the Color Sensor: green = go, red = stop, blue = spin.
import time
from lelib import colorSensor, doubleMotor

cs = colorSensor()
cs.connect()                 # pick the Color Sensor first
dm = doubleMotor()
dm.connect()                 # then the Double Motor

print("Show it Green, Red or Blue. About 30 seconds. Press Stop to end early.")
for i in range(150):
    color = cs.detect_color()
    if color == "Green":
        dm.movement_move_tank(40, 40)
    elif color == "Red":
        dm.motor_stop()
    elif color == "Blue":
        dm.movement_move_tank(40, -40)
    time.sleep(0.2)
dm.motor_stop()
`],
];

// ---------------------------------------------------------------- autocomplete
const KEYWORDS = ("False None True and as assert async await break class continue def del elif else except " +
  "finally for from global if import in is lambda nonlocal not or pass raise return try while with yield").split(" ");

function hintItem(name, type) {
  return {
    text: name,
    render(el) {
      const k = document.createElement("span");
      k.className = "hk hk-" + type;
      k.textContent = (type || "?")[0].toUpperCase();
      el.append(k, name);
    },
  };
}

function pyHint(cm, callback) {
  const cur = cm.getCursor();
  let prefix = 0, items = [];
  if (ready && jediReady) {
    try {
      const r = JSON.parse(rt.complete(cm.getValue(), cur.line + 1, cur.ch));
      prefix = r.prefix;
      items = r.items.map(([n, t]) => hintItem(n, t));
    } catch (e) { console.warn("completion failed", e); }
  } else {
    // Python's analyzer is still loading: complete keywords and words already in the file
    const word = /[\w]*$/.exec(cm.getLine(cur.line).slice(0, cur.ch))[0];
    prefix = word.length;
    const seen = new Set(KEYWORDS);
    for (const w of cm.getValue().match(/[A-Za-z_]\w*/g) || []) seen.add(w);
    items = [...seen].filter((w) => w.startsWith(word) && w !== word).sort().map((w) => hintItem(w, KEYWORDS.includes(w) ? "keyword" : "statement"));
  }
  callback({ list: items, from: CodeMirror.Pos(cur.line, cur.ch - prefix), to: cur });
}
pyHint.async = true;

function showComplete(cm) { cm.showHint({ hint: pyHint, completeSingle: false }); }

function autoComplete(cm, change) {
  const c = change.text && change.text[0];
  if (!c || cm.state.completionActive) return;
  const tok = cm.getTokenAt(cm.getCursor());
  if (/string|comment/.test(tok.type || "")) return;
  if (c === "." || (/^\w$/.test(c) && /^\w{3,}$/.test(tok.string))) showComplete(cm);
}

const MODE = { name: "python", version: 3, singleLineStringErrors: false };

// ---------------------------------------------------------------- editor + tabs
const editor = CodeMirror($("#editor"), {
  inputStyle: "contenteditable", mode: MODE, lineNumbers: true, gutters: ["breakpoints", "CodeMirror-linenumbers"], indentUnit: 4, smartIndent: true, matchBrackets: true,
  autoCloseBrackets: true, styleActiveLine: true, lineWrapping: false,
  extraKeys: {
    Tab(cm) { cm.somethingSelected() ? cm.indentSelection("add") : cm.replaceSelection("    ", "end"); },
    "Shift-Tab": (cm) => cm.indentSelection("subtract"),
    "Ctrl-Space": showComplete,
    "Cmd-/": "toggleComment", "Ctrl-/": "toggleComment",
    F5: () => runCurrent(),
    F6: () => runCurrent(true),
  },
});
editor.on("inputRead", autoComplete);

// breakpoints live in the gutter, so they follow their lines as you edit
editor.on("gutterClick", (cm, line, gutter) => {
  if (gutter !== "breakpoints" && gutter !== "CodeMirror-linenumbers") return;
  const has = cm.lineInfo(line).gutterMarkers?.breakpoints;
  let mark = null;
  if (!has) { mark = document.createElement("div"); mark.className = "bp"; mark.textContent = "●"; }
  cm.setGutterMarker(line, "breakpoints", mark);
  if (debugging) rt.set_breakpoints(JSON.stringify(breakLines()));
});

function breakLines() {
  const out = [];
  editor.eachLine((h) => { if (editor.lineInfo(h)?.gutterMarkers?.breakpoints) out.push(editor.getLineNumber(h) + 1); });
  return out;
}

const files = [];
let current = null;

function addFile(name, text, untitled = false) {
  const f = { name, untitled, dirty: false, handle: null, doc: CodeMirror.Doc(text, MODE) };
  f.doc.on("change", () => { f.dirty = true; renderTabs(); persist(); });
  files.push(f);
  return f;
}

function activate(f) {
  current = f;
  editor.swapDoc(f.doc);
  renderTabs();
  editor.focus();
  persist();
}

function renderTabs() {
  const bar = $("#tabs");
  bar.replaceChildren();
  for (const f of files) {
    const t = document.createElement("div");
    t.className = "tab" + (f === current ? " active" : "");
    const label = document.createElement("span");
    label.textContent = (f.dirty ? "* " : "") + (f.untitled ? "<untitled>" : f.name);
    const x = document.createElement("span");
    x.className = "x"; x.textContent = "×";
    x.onclick = (e) => { e.stopPropagation(); closeFile(f); };
    t.append(label, x);
    t.onclick = () => activate(f);
    bar.append(t);
  }
}

function closeFile(f) {
  if (f.dirty && !confirm(`Close ${f.untitled ? "<untitled>" : f.name} without saving?`)) return;
  const i = files.indexOf(f);
  files.splice(i, 1);
  if (!files.length) addFile("", "", true);
  if (f === current) activate(files[Math.min(i, files.length - 1)]); else renderTabs();
}

let persistTimer = null;
function persist() {
  clearTimeout(persistTimer);
  persistTimer = setTimeout(() => store.set("webthonny.session2", {
    files: files.map((f) => ({ name: f.name, untitled: f.untitled, text: f.doc.getValue() })),
    active: files.indexOf(current),
  }), 400);
}

async function saveFile(f, forceAs = false) {
  const text = f.doc.getValue();
  if (window.showSaveFilePicker) {
    try {
      if (!f.handle || forceAs) {
        f.handle = await showSaveFilePicker({
          suggestedName: f.untitled ? "main.py" : f.name,
          types: [{ description: "Python", accept: { "text/x-python": [".py"] } }],
        });
        f.name = f.handle.name; f.untitled = false;
      }
      const w = await f.handle.createWritable();
      await w.write(text); await w.close();
      f.dirty = false; renderTabs(); persist();
    } catch (e) { if (e.name !== "AbortError") alert("Could not save: " + e.message); }
    return;
  }
  let name = f.untitled || forceAs ? prompt("File name:", f.untitled ? "main.py" : f.name) : f.name;
  if (!name) return;
  if (!name.includes(".")) name += ".py";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/x-python" }));
  a.download = name; a.click();
  URL.revokeObjectURL(a.href);
  f.name = name; f.untitled = false; f.dirty = false; renderTabs(); persist();
}

$("#fileinput").addEventListener("change", async (e) => {
  for (const file of e.target.files) activate(addFile(file.name, await file.text()));
  e.target.value = "";
});

// ---------------------------------------------------------------- shell
const shellEl = $("#shell"), outEl = $("#shellout"), inRow = $("#shellin"), promptEl = $("#prompt");
let shell = null, inBlock = false, history = [], histPos = 0, draft = "";

function write(text, cls = "out") {
  const last = outEl.lastChild;
  if (last && last.dataset.cls === cls && cls !== "echo") last.append(text);
  else {
    const s = document.createElement("span");
    s.dataset.cls = cls; s.className = cls; s.textContent = text;
    outEl.append(s);
  }
  while (outEl.childNodes.length > 4000) outEl.firstChild.remove();
  shellEl.scrollTop = shellEl.scrollHeight;
}
const out = (t) => write(t, "out");
const err = (t) => write(t, "err");
const info = (t) => write(t + "\n", "info");

function echo(promptText, code) {
  const row = document.createElement("span");
  row.className = "echo"; row.dataset.cls = "echo";
  const p = document.createElement("span");
  p.className = "prompt"; p.textContent = promptText;
  const c = document.createElement("span");
  CodeMirror.runMode(code, MODE, c);
  row.append(p, c, "\n");
  outEl.append(row);
  shellEl.scrollTop = shellEl.scrollHeight;
}

function setPrompt() { promptEl.textContent = inBlock ? "... " : ">>> "; }

function setRunning(b) {
  running = b;
  inRow.classList.toggle("busy", b || !ready);
  $("#btn-run").disabled = b || !ready;
  $("#btn-debug").disabled = b || !ready;
  if (!b) {
    shell.refresh();          // it was hidden while we cleared it: repaint, or old text lingers
    refreshVars(); renderDevices(); focusShell(); shellEl.scrollTop = shellEl.scrollHeight;
  }
}

function focusShell() { if (shell) shell.focus(); }

async function submit(text) {
  if (!ready || running) return;
  text = text.replace(/\s+$/, "");
  if (text.trim()) { history.push(text); store.set("webthonny.history", history.slice(-200)); }
  histPos = history.length; draft = "";
  const lines = text.split("\n");
  setRunning(true);
  try {
    for (const line of lines) {
      echo(inBlock ? "... " : ">>> ", line);
      const toPush = inBlock && !line.trim() ? "" : line;
      inBlock = (await rt.repl_push(toPush)) === "incomplete";
    }
    if (inBlock && lines.length > 1) {          // a pasted block: finish it
      echo("... ", "");
      await rt.repl_push("");
      inBlock = false;
    }
  } catch (e) { err(String(e) + "\n"); inBlock = false; }
  setPrompt();
  shell.setValue("");
  setRunning(false);
  if (inBlock) {                                // keep the indentation going
    const prev = lines[lines.length - 1];
    let ind = /^\s*/.exec(prev)[0];
    if (prev.trimEnd().endsWith(":")) ind += "    ";
    shell.setValue(ind);
    shell.setCursor({ line: 0, ch: ind.length });
  }
}

function setupShell() {
  shell = CodeMirror($("#shellbox"), {
    inputStyle: "contenteditable", mode: MODE, viewportMargin: Infinity, matchBrackets: true, autoCloseBrackets: true, indentUnit: 4,
    extraKeys: {
      Enter: (cm) => submit(cm.getValue()),
      "Shift-Enter": (cm) => cm.replaceSelection("\n", "end"),
      Up(cm) {
        const c = cm.getCursor();
        if (c.line > 0 || !history.length) return CodeMirror.Pass;
        if (histPos === history.length) draft = cm.getValue();
        if (histPos > 0) { cm.setValue(history[--histPos]); cm.setCursor(cm.lineCount(), 0); }
      },
      Down(cm) {
        const c = cm.getCursor();
        if (c.line < cm.lineCount() - 1 || histPos >= history.length) return CodeMirror.Pass;
        histPos++;
        cm.setValue(histPos === history.length ? draft : history[histPos]);
        cm.setCursor(cm.lineCount(), 0);
      },
      Tab(cm) {
        const c = cm.getCursor();
        if (/^\s*$/.test(cm.getLine(c.line).slice(0, c.ch))) cm.replaceSelection("    ", "end");
        else showComplete(cm);
      },
      "Ctrl-Space": showComplete,
      "Ctrl-C"(cm) { if (cm.somethingSelected()) return CodeMirror.Pass; shell.setValue(""); inBlock = false; setPrompt(); },
      "Ctrl-L": clearShell,
    },
  });
  shell.on("inputRead", autoComplete);
  shellEl.addEventListener("mousedown", (e) => {
    if (!e.target.closest("#shellin") && !getSelection().toString()) setTimeout(focusShell, 0);
  });
  history = store.get("webthonny.history", []);
  histPos = history.length;
}

function clearShell() { outEl.replaceChildren(); }

// ---------------------------------------------------------------- debugger panel
let debugging = false, debugFile = null, stackInfo = [];

function renderVars(rows) {
  const body = $("#vars tbody");
  body.replaceChildren();
  for (const [name, type, value] of rows) {
    const tr = document.createElement("tr");
    const a = document.createElement("td"), b = document.createElement("td");
    a.textContent = name; b.textContent = value; b.title = `${type}: ${value}`;
    tr.append(a, b); body.append(tr);
  }
}

function refreshVars() {
  if (!rt || debugging) return;
  try { renderVars(JSON.parse(rt.variables())); } catch (e) { console.warn(e); }
}

function setDebugButtons(on) {
  document.querySelectorAll("#dbgbar button").forEach((b) => { b.disabled = !on; });
}

function clearDebugLine() {
  if (debugFile) debugFile.doc.eachLine((h) => { debugFile.doc.removeLineClass(h, "background", "debug-line"); });  // braces: a truthy return would stop eachLine
}

function renderStack(selected) {
  const box = $("#stack");
  box.replaceChildren();
  if (!stackInfo.length) {
    const d = document.createElement("div");
    d.className = "none";
    d.textContent = debugging ? "Running…" : "Not debugging. Click a line number to set a breakpoint, then press Debug.";
    box.append(d);
    return;
  }
  stackInfo.forEach(([fn, line], i) => {
    const d = document.createElement("div");
    d.textContent = `${fn === "<module>" ? "(main program)" : fn + "()"}  line ${line}`;
    if (i === selected) d.className = "sel";
    d.onclick = () => { renderStack(i); renderVars(JSON.parse(rt.frame_vars(i))); editor.scrollIntoView({ line: line - 1, ch: 0 }, 80); };
    box.append(d);
  });
}

// called from Python each time the debugged script pauses
function onPause(json) {
  const info = JSON.parse(json);
  if (current !== debugFile) activate(debugFile);
  clearDebugLine();
  debugFile.doc.addLineClass(info.line - 1, "background", "debug-line");
  editor.scrollIntoView({ line: info.line - 1, ch: 0 }, 80);
  stackInfo = info.stack;
  $("#right").classList.remove("hidden");
  renderStack(0);
  renderVars(info.vars);
  setDebugButtons(true);
}

function debugCmd(cmd) {
  if (!debugging || $("#dbgbar button").disabled) return;
  setDebugButtons(false);
  clearDebugLine();
  stackInfo = []; renderStack();
  rt.debug_command(cmd);
}

// ---------------------------------------------------------------- run / stop
async function runCurrent(debug = false) {
  if (!ready || running) return;
  const f = current;
  const src = f.doc.getValue();
  const name = f.untitled ? "<untitled>" : f.name;
  // saved tabs can be imported by the script
  const mods = {};
  for (const g of files) if (!g.untitled && g.name.endsWith(".py") && !g.name.includes("/")) mods[g.name] = g.doc.getValue();
  rt.sync_files(JSON.stringify(mods));
  write(`%${debug ? "Debug" : "Run"} ${name}\n`, "run");
  setRunning(true);
  if (debug) { debugging = true; debugFile = f; stackInfo = []; renderStack(); }
  try {
    if (debug) await rt.run_script(src, name, true, JSON.stringify(breakLines()), onPause);
    else await rt.run_script(src, name);
  } catch (e) { err(String(e) + "\n"); }
  clearDebugLine();
  debugging = false; debugFile = null; stackInfo = [];
  setDebugButtons(false); renderStack();
  inBlock = false; setPrompt();
  setRunning(false);
}

// ---------------------------------------------------------------- connected hubs
function renderDevices() {
  if (!rt) return;
  let rows = [];
  try { rows = JSON.parse(rt.devices()); } catch { return; }
  const box = $("#devices");
  box.replaceChildren();
  if (!rows.length) {
    const n = document.createElement("span");
    n.className = "none"; n.textContent = "No hubs connected";
    box.append(n);
    return;
  }
  for (const [kind, name, battery] of rows) {
    const chip = document.createElement("span");
    chip.className = "chip";
    const dot = document.createElement("span"); dot.className = "dot";
    const label = document.createElement("b"); label.textContent = kind;
    chip.title = name || kind;
    const bat = document.createElement("span");
    bat.className = "bat" + (battery != null && battery < 20 ? " low" : battery != null && battery < 50 ? " mid" : "");
    bat.textContent = battery != null ? `🔋 ${battery}%` : "🔋 …";
    chip.append(dot, label, bat);
    box.append(chip);
  }
}
setInterval(renderDevices, 2000);

async function connectKind(kind) {
  if (!ready || running) return;
  setRunning(true);
  try { await rt.connect_device(kind); } catch (e) { err(String(e) + "\n"); }
  setRunning(false);
  renderDevices();
}

function stopOrRestart() {
  if (!ready) return;
  if (running && rt.stop()) return;
  rt.restart();
  inBlock = false; setPrompt();
  info("=== Restarted: variables cleared ===");
  refreshVars();
}

// ---------------------------------------------------------------- Bluetooth
// Chrome only opens its hub picker right after a click. A script that connects two hubs
// would hit that on the second one, so when there is no fresh click, ask for one.
if (navigator.bluetooth) {
  const realRequest = navigator.bluetooth.requestDevice.bind(navigator.bluetooth);
  navigator.bluetooth.requestDevice = async (options) => {
    if (!navigator.userActivation || navigator.userActivation.isActive) return realRequest(options);
    await new Promise((resolve) => {
      const box = $("#btprompt");
      box.hidden = false;
      $("#btgo").onclick = () => { box.hidden = true; resolve(); };
    });
    return realRequest(options);
  };
}

// ---------------------------------------------------------------- menus and toolbar
function openExample(i) {
  const [name, , text] = EXAMPLES[i];
  const open = files.find((f) => f.name === name && !f.dirty);
  activate(open || addFile(name, text));
}

(function buildExamplesMenu() {
  const dd = $("#examples-menu");
  EXAMPLES.forEach(([, title], i) => {
    const a = document.createElement("a");
    a.dataset.ex = i; a.textContent = title;
    dd.append(a);
  });
})();

const actions = {
  new: () => activate(addFile("", "", true)),
  open: () => $("#fileinput").click(),
  save: () => saveFile(current),
  saveas: () => saveFile(current, true),
  close: () => closeFile(current),
  undo: () => { editor.undo(); editor.focus(); },
  redo: () => { editor.redo(); editor.focus(); },
  comment: () => { editor.toggleComment(); editor.focus(); },
  complete: () => { editor.focus(); showComplete(editor); },
  selectall: () => { editor.execCommand("selectAll"); editor.focus(); },
  vars: () => { $("#right").classList.toggle("hidden"); editor.refresh(); },
  clearshell: clearShell,
  run: () => runCurrent(),
  debug: () => runCurrent(true),
  over: () => debugCmd("over"),
  into: () => debugCmd("into"),
  out: () => debugCmd("out"),
  continue: () => debugCmd("continue"),
  stop: stopOrRestart,
  restart: () => { if (ready) { if (running) rt.stop(); stopOrRestart(); } },
  about: () => alert("WebThonny\n\nA Thonny-style editor and shell running Python (Pyodide) in your browser, " +
    "with the LEGO Education library (lelib) preloaded.\n\nWeb Bluetooth needs Chrome or Edge."),
};

document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-act]");
  const ex = e.target.closest("[data-ex]");
  const conn = e.target.closest("[data-conn]");
  document.querySelectorAll(".menu.open").forEach((m) => m.classList.remove("open"));
  if (ex) { openExample(+ex.dataset.ex); return; }
  if (conn) { connectKind(conn.dataset.conn); return; }
  if (a) { actions[a.dataset.act]?.(); return; }
  const m = e.target.closest(".menu");
  if (m) m.classList.add("open");
}, true);
document.querySelectorAll(".menu").forEach((m) => m.addEventListener("mouseenter", () => {
  if (document.querySelector(".menu.open")) {
    document.querySelectorAll(".menu.open").forEach((x) => x.classList.remove("open"));
    m.classList.add("open");
  }
}));

document.addEventListener("keydown", (e) => {
  const mod = e.metaKey || e.ctrlKey;
  if (e.key === "F5") { e.preventDefault(); runCurrent(); }
  else if (e.key === "F6") { e.preventDefault(); runCurrent(true); }
  else if (e.key === "F8") { e.preventDefault(); debugCmd("continue"); }
  else if (e.key === "F10") { e.preventDefault(); debugCmd("over"); }
  else if (e.key === "F11") { e.preventDefault(); debugCmd(e.shiftKey ? "out" : "into"); }
  else if (e.key === "F2" && e.ctrlKey) { e.preventDefault(); stopOrRestart(); }
  else if (mod && e.key.toLowerCase() === "s") { e.preventDefault(); saveFile(current, e.shiftKey); }
  else if (mod && e.key.toLowerCase() === "o") { e.preventDefault(); actions.open(); }
});

// editor / shell splitter
$("#splitter").addEventListener("mousedown", (e) => {
  e.preventDefault();
  const top = $("#editor").getBoundingClientRect().top;
  const move = (ev) => {
    const h = Math.max(80, Math.min(ev.clientY - top, $("#left").clientHeight - 160));
    $("#editor").style.flex = `0 0 ${h}px`;
    $("#shellwrap").style.flex = "1 1 0";
    editor.refresh();
  };
  const up = () => { removeEventListener("mousemove", move); removeEventListener("mouseup", up); };
  addEventListener("mousemove", move); addEventListener("mouseup", up);
});

// ---------------------------------------------------------------- start
async function boot() {
  try {
    write("Loading Python (Pyodide)…\n", "info");
    py = await loadPyodide();
    py.setStdin({ stdin: () => window.prompt("Python input():") });
    py.runPython("import sys\nif '/home/pyodide' not in sys.path: sys.path.insert(0, '/home/pyodide')");
    write("Installing the LEGO Education library…\n", "info");
    await py.loadPackage("micropip");
    await py.pyimport("micropip").install("legoeducation==1.2.0");
    for (const f of ["lelib.py", "webthonny_rt.py"]) {
      const r = await fetch(f, { cache: "no-store" });
      if (!r.ok) throw new Error(`could not load ${f}`);
      py.FS.writeFile("/home/pyodide/" + f, await r.text());
    }
    rt = py.pyimport("webthonny_rt");
    rt.start(out, err);
    ready = true;
    clearShell();
    const ver = py.runPython("import sys; sys.version.split()[0]");
    write(`Python ${ver} (Pyodide ${py.version})\n`, "info");
    info("LEGO Education is preloaded:  dm = doubleMotor(); dm.connect()  (see the Examples menu).");
    info("Ready to use: singleMotor, doubleMotor, controller, colorSensor, le, time, math, asyncio.");
    $("#pystatus").textContent = `Python ${ver} · Pyodide ${py.version}`;
    setRunning(false);
    // the autocomplete engine loads in the background
    py.loadPackage("jedi").then(() => { jediReady = true; setTimeout(() => { try { rt.complete("import o", 1, 8); } catch { /* warm-up only */ } }, 50); });
  } catch (e) {
    console.error(e);
    write(`Could not start Python: ${e}\n(An internet connection is needed to load Pyodide.)\n`, "err");
    $("#pystatus").textContent = "Python failed to load";
  }
}

(function init() {
  const saved = store.get("webthonny.session2", null);
  if (saved && saved.files && saved.files.length) {
    for (const f of saved.files) addFile(f.name, f.text, f.untitled).dirty = false;
    renderTabs();
    activate(files[Math.min(saved.active ?? 0, files.length - 1)]);
  } else {
    activate(addFile("", SAMPLE, true));
  }
  files.forEach((f) => { f.dirty = false; });
  renderTabs();
  setupShell();
  inRow.classList.add("busy");
  $("#btn-run").disabled = true;
  boot();
})();
