# WebThonny

A beginner-friendly Python editor, shell and debugger in one web page (inspired by Thonny): Python runs in the browser (Pyodide), the
editor has Python syntax colors and autocomplete (Jedi), and the LEGO Education library is
preloaded.

    python3 serve.py        # then open http://localhost:8000/ in Chrome or Edge

Needs internet the first time (Pyodide, CodeMirror, and `legoeducation` come from CDNs/PyPI).
Web Bluetooth only works in Chrome/Edge, on `localhost` or https.

## What's there

- Editor with tabs, line numbers, colors, bracket matching, auto-indent, `Ctrl+/` comment.
- Autocomplete: after `.` or 3 letters, or `Ctrl+Space` (also in the shell, plus `Tab`).
  It knows the live variables in the shell. Keywords/words work until Jedi finishes loading.
- Shell with `>>>`/`...` prompts, colored input, history (up/down), errors in red.
- **F5** runs the current tab in the shell's namespace (like Thonny); **Stop** cancels at the
  next `await`, or restarts if nothing is running. 
- Files: open/save (Chrome's file picker where available, else download). Tabs also persist
  in the browser. A saved `foo.py` tab can be imported by another tab.

## Debugger

Click a line number to set a breakpoint (red dot), then press the bug button (**F6**).
The script pauses on its first line and at breakpoints. **Over** (F10), **Into** (F11),
**Out** (Shift+F11) and **Go** (F8) step it; the highlighted line shows where it is.
The panel on the right shows the call stack (click a frame to see its variables) and the
variables. Outside debugging it shows the shell's variables. Only your own file is stepped
through, not library code.

## LEGO Education

`lelib.py` (copied from `Public stuff/useful libraries`) is in this folder and preloaded,
together with `singleMotor, doubleMotor, controller, colorSensor, le, time, math, asyncio`:

    from lelib import doubleMotor
    dm = doubleMotor()
    dm.connect()            # Chrome's Bluetooth picker opens
    dm.move_steps(2)

The `legoeducation` library itself talks Web Bluetooth when it runs in a browser. Card
serials aren't used there: the picker replaces them (the only change to `lelib.py` is that
`card_serial` is optional for `singleMotor` and `controller`). If a script needs a second
picker and Chrome wants a fresh click, a small "Choose hub…" box appears.

The blue **Connect** button (top right) picks a hub type, opens the Bluetooth picker and
names the result `dm`, `sm`, `cs` or `ctrl` in the shell. Every connected hub (from the
button or from a script) shows on the toolbar's right with its battery level.

The **Examples** menu has five small programs covering the Single Motor, Double Motor,
Color Sensor and Controller.

## Sleeping and Stop

`time.sleep()` works as in normal Python and the page keeps running (the browser's
stack switching, JSPI, suspends Python instead of blocking it). **Stop** interrupts at the
next `time.sleep()`. A tight loop with no sleep, or a long single library call, can't be
interrupted. Needs a recent Chrome/Edge (JSPI); Python runs on the main thread, not in a
worker, because Web Bluetooth isn't available in workers.

`input()` uses a browser prompt box.

## Files

`index.html`, `styles.css`, `app.js` (UI), `webthonny_rt.py` (console, runner, completions),
`lelib.py` (LEGO helper classes),
`serve.py` (no-cache local server).
