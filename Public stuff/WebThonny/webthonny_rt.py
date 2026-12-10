"""WebThonny's Python side: the shell's console, running scripts, completions, variables."""

import ast
import asyncio
import importlib
import json
import linecache
import sys
import time
import traceback
import types

from pyodide.console import PyodideConsole
from pyodide.ffi import run_sync

console = None
_task = None
_busy = 0              # running commands/scripts (so Stop knows what to do)
_stop_requested = False
_preloaded = set()

PRELOAD = """
import asyncio, math, time
import legoeducation as le
from lelib import singleMotor, doubleMotor, controller, colorSensor
"""


class _Stopped(BaseException):
    """Raised inside a running script by the Stop button."""


class _Session:
    """One debugging run: where to pause, and the Future the Python side waits on."""

    def __init__(self, filename, breaks, on_pause):
        self.filename, self.breaks, self.on_pause = filename, set(breaks), on_pause
        self.mode, self.depth = "into", 0       # pause on the first line
        self.future, self.frames = None, []


_session = None


def _user_depth(frame, filename):
    n = 0
    while frame is not None:
        n += frame.f_code.co_filename == filename
        frame = frame.f_back
    return n


def _rows(mapping, hide_preloaded=True):
    rows = []
    for name, value in list(mapping.items()):
        if name.startswith("_") or isinstance(value, types.ModuleType):
            continue
        if hide_preloaded and name in _preloaded:
            continue
        try:
            text = repr(value)
        except Exception:
            text = "<unprintable>"
        rows.append([name, type(value).__name__, text if len(text) < 80 else text[:77] + "..."])
    return rows


def _make_tracer(s):
    async def wait():
        return await s.future

    def local(frame, event, arg):
        if event != "line":
            return local
        if _stop_requested:
            raise _Stopped()
        line = frame.f_lineno
        depth = _user_depth(frame, s.filename)
        if not (line in s.breaks or s.mode == "into"
                or (s.mode == "over" and depth <= s.depth)
                or (s.mode == "out" and depth < s.depth)):
            return local
        s.frames, f = [], frame
        while f is not None:
            if f.f_code.co_filename == s.filename:
                s.frames.append(f)
            f = f.f_back
        s.on_pause(json.dumps({
            "line": line,
            "stack": [[f.f_code.co_name, f.f_lineno] for f in s.frames],
            "vars": _rows(frame.f_locals, hide_preloaded=frame is s.frames[-1]),
        }))
        s.future = asyncio.get_event_loop().create_future()
        cmd = run_sync(wait())
        s.future, s.frames = None, []
        if cmd == "stop" or _stop_requested:
            raise _Stopped()
        s.mode, s.depth = cmd, depth
        return local

    def trace(frame, event, arg):
        return local if frame.f_code.co_filename == s.filename else None

    return trace


def debug_command(cmd):
    """'into', 'over', 'out', 'continue' or 'stop', while paused."""
    if _session is not None and _session.future is not None and not _session.future.done():
        _session.future.set_result(cmd)
        return True
    return False


def set_breakpoints(lines_json):
    if _session is not None:
        _session.breaks = set(json.loads(lines_json))


def frame_vars(i):
    s = _session
    if s is None or not 0 <= i < len(s.frames):
        return "[]"
    return json.dumps(_rows(s.frames[i].f_locals, hide_preloaded=i == len(s.frames) - 1))


def _sleep(seconds):
    """time.sleep that lets the page breathe (JSPI) and notices the Stop button."""
    end = time.monotonic() + seconds
    while True:
        if _stop_requested:
            raise _Stopped()
        left = end - time.monotonic()
        if left <= 0:
            return
        run_sync(asyncio.sleep(min(left, 0.05)))


def _install_sleep():
    import legoeducation  # noqa: F401  (it patches time.sleep on import; ours replaces that)
    time.sleep = _sleep


def start(out, err):
    """Create the console; `out` and `err` receive everything printed."""
    global console
    console = PyodideConsole({"__name__": "__main__", "__doc__": None},
                             stdout_callback=out, stderr_callback=err,
                             persistent_stream_redirection=True)
    _install_sleep()
    _preload()
    _track_devices()


def _preload():
    exec(PRELOAD, console.globals)
    _preloaded.clear()
    _preloaded.update(console.globals)


# -- connected hubs ------------------------------------------------------------------------
_devices = []
_claimed = set()     # ids of connected hubs already handed to a connect() call in this run
_KINDS = {"singleMotor": ("Single Motor", "sm"), "doubleMotor": ("Double Motor", "dm"),
          "controller": ("Controller", "ctrl"), "colorSensor": ("Color Sensor", "cs")}


def _kind(obj):
    """'Double Motor' etc. for any legoeducation device (the library's or lelib's classes)."""
    import legoeducation as le
    for label, cls in (("Double Motor", le.DoubleMotor), ("Single Motor", le.SingleMotor),
                       ("Controller", le.Controller), ("Color Sensor", le.ColorSensor)):
        if isinstance(obj, cls):
            return label
    return None


def _track_devices():
    """Remember every device that connects (script, shell or Connect button), and let a new
    object share a hub that is already connected. Patching the library's base class covers
    both `le.SingleMotor()` and lelib's `singleMotor()`."""
    import functools
    from legoeducation.basic_device import _BasicDevice
    orig = _BasicDevice.connect

    @functools.wraps(orig)
    def connect(self, *a, **k):
        if not getattr(self, "connected", False):
            # A hub of this kind is already connected (Connect button, or an earlier run)
            # and no one in this run has taken it yet: share it instead of asking again.
            for d in _devices:
                if _kind(d) == _kind(self) and d.connected and id(d) not in _claimed:
                    _claimed.add(id(d))
                    self.__dict__ = d.__dict__
                    return
        result = orig(self, *a, **k)
        if getattr(self, "connected", False) and self not in _devices:
            _devices.append(self)
            _claimed.add(id(self))
        return result

    _BasicDevice.connect = connect


def devices():
    """Connected hubs as JSON [[kind, bluetooth name, battery % or null]]."""
    rows = []
    for d in list(_devices):
        if not getattr(d, "connected", False):
            _devices.remove(d)
            continue
        battery = getattr(getattr(d, "info_device", None), "batteryLevel", None)
        label = getattr(getattr(d, "device", None), "name", "") or ""
        rows.append([_kind(d), str(label), battery or None])
    return json.dumps(rows)


async def connect_device(kind):
    """The Connect button: make one lelib device of this kind, connect it, name it dm/sm/cs/ctrl."""
    global _busy
    import lelib
    cls_name = next(k for k, (label, _) in _KINDS.items() if label == kind)
    base = _KINDS[cls_name][1]
    g, var, n = console.globals, base, 1
    while var in g and getattr(g[var], "connected", False):
        n += 1
        var = f"{base}{n}"
    device = getattr(lelib, cls_name)()
    _busy += 1
    try:
        device.connect()
    except BaseException as exc:
        sys.stderr.write(f"Could not connect: {exc}\n")
        return
    finally:
        _busy -= 1
    if not device.connected:
        sys.stderr.write("No device was connected.\n")
        return
    _claimed.discard(id(device))      # leave it free for the next script
    g[var] = device
    sys.stdout.write(f"Connected {kind} as `{var}`.\n")


def restart():
    stop()
    g = console.globals
    for k in [k for k in g if k not in ("__builtins__",)]:
        del g[k]
    g.update({"__name__": "__main__", "__doc__": None})
    _preload()


# -- the shell -----------------------------------------------------------------------------
async def repl_push(line):
    """Feed one line to the shell. Returns 'incomplete' if more lines are needed."""
    global _busy, _stop_requested
    fut = console.push(line)
    if fut.syntax_check == "incomplete":
        return "incomplete"
    _stop_requested = False
    _busy += 1
    try:
        result = await fut
    except _Stopped:
        sys.stderr.write("KeyboardInterrupt (stopped)\n")
        return "complete"
    except BaseException as exc:
        sys.stderr.write(fut.formatted_error or "".join(traceback.format_exception(exc)))
        return "complete"
    finally:
        _busy -= 1
    if result is not None:
        text = repr(result)
        sys.stdout.write((text if len(text) < 4000 else text[:4000] + " ...") + "\n")
    return "complete"


# -- scripts -------------------------------------------------------------------------------
def sync_files(files_json):
    """Write the editor's saved tabs into the working directory so scripts can import each other."""
    files = json.loads(files_json)
    for name, text in files.items():
        with open(name, "w") as f:
            f.write(text)
        mod = name[:-3]
        sys.modules.pop(mod, None)
    importlib.invalidate_caches()


async def run_script(src, filename, debug=False, breaks="[]", on_pause=None):
    global _task, _busy, _stop_requested, _session
    g = console.globals
    g["__name__"], g["__file__"] = "__main__", filename
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)

    async def body():
        global _session
        code = compile(src, filename, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        if debug:
            _session = _Session(filename, json.loads(breaks), on_pause)
            sys.settrace(_make_tracer(_session))
        try:
            result = eval(code, g)
            if asyncio.iscoroutine(result):
                await result
        finally:
            sys.settrace(None)
            _session = None

    _stop_requested = False
    _claimed.clear()          # a new run may use the connected hubs again
    _busy += 1
    _task = asyncio.ensure_future(body())
    try:
        await _task
    except (asyncio.CancelledError, _Stopped):
        sys.stderr.write("\nKeyboardInterrupt (stopped)\n")
    except BaseException as exc:
        tb = exc.__traceback__
        while tb is not None and tb.tb_frame.f_code.co_filename == __file__:
            tb = tb.tb_next
        sys.stderr.write("".join(traceback.format_exception(type(exc), exc, tb)))
    finally:
        _task = None
        _busy -= 1


def stop():
    """Stop what is running: at its next time.sleep() or await. False if nothing is running."""
    global _stop_requested
    if not _busy:
        return False
    _stop_requested = True
    debug_command("stop")
    if _task is not None and not _task.done():
        _task.cancel()
    return True


# -- completions and variables -----------------------------------------------------------
def complete(code, line, col):
    """Jedi completions at (line, col) (1-based line) as JSON: {"prefix": n, "items": [[name, type]]}."""
    try:
        import jedi
        comps = jedi.Interpreter(code, [console.globals]).complete(line, col)
    except Exception:
        return json.dumps({"prefix": 0, "items": []})
    if not comps:
        return json.dumps({"prefix": 0, "items": []})
    prefix = len(comps[0].name) - len(comps[0].complete or "")
    typed_private = comps[0].name[:prefix].startswith("_")
    comps.sort(key=lambda c: (c.name.startswith("_") and not typed_private, c.name.lower()))
    return json.dumps({"prefix": prefix, "items": [[c.name, c.type] for c in comps[:150]]})


def variables():
    """User variables as JSON [[name, type, short repr]]."""
    return json.dumps(_rows(console.globals))
