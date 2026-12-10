# For Claude: add LEGO Education hub control to this app

You are helping a student add LEGO hub control to **their own** robot app, which runs on an Arduino UNO Q as an
App Lab app. This folder (`LEGO addon/`) sits inside their app folder (the one with `app.yaml`). Do the steps below
in order. Keep changes small and in the style of their existing code. Tell them what you changed and what you could
not test.

## Why it is built this way (so you don't "simplify" it into something broken)

- An App Lab app's Python runs in a container (`<app>-main-1`) that has **no Bluetooth and no D-Bus**, and it
  cannot be changed. So `bleak` / `legoeducation` cannot work there.
- The **`lego` brick** (`LEGO addon/bricks/lego/`) fixes that: App Lab starts a second container (`lego-ble`) that has
  Bluetooth and runs the real `legoeducation` library. The app's code does `import lego` and calls it; every call
  goes over Arduino's msgpack-RPC router (`Bridge`). `import lego` works inside the app once the brick is installed.
- Never `import bleak` or `legoeducation` in the app, and never edit `bricks/lego/`.
- The sidecar's Docker image (`lego-ble:1`) is **not built by App Lab**; it must be built once on the Q (step 3).

## Steps

### 1. Understand the app
Read `app.yaml`, `python/main.py` (or wherever the app starts) and whatever decides what the robot does. Tell the
student in two sentences how commands reach the robot (MQTT? an LLM choosing "skills"? buttons?).

### 2. Install the brick
- Copy `LEGO addon/bricks/lego/` to `bricks/lego/` in the app folder (so `bricks/lego/brick_config.yaml` exists).
- In `app.yaml` make the `bricks:` list contain `- lego: {}`. Examples:
  `bricks: []` becomes `bricks:` newline `- lego: {}`; if other bricks exist, add `- lego: {}` to the list. Keep the rest of the file.

### 3. Build the sidecar image on the Q (once)
The brick refuses to start without the image `lego-ble:1`. Check, and build if missing. The student's Q is normally
reached over USB with `adb` (otherwise `ssh arduino@<ip>`); use whatever their project already uses to talk to the
board (look for a deploy script, tasks.json, or CLAUDE.md). With adb:

```bash
adb shell 'docker image inspect lego-ble:1 >/dev/null 2>&1 && echo present || echo missing'
# if missing:
adb shell 'rm -rf /tmp/lego-ble-service && mkdir -p /tmp/lego-ble-service'
adb push "LEGO addon/bricks/lego/service/." /tmp/lego-ble-service
adb shell 'cd /tmp/lego-ble-service && docker build -t lego-ble:1 .'      # 1-3 min, needs the Q's internet
```
The Dockerfile installs `legoeducation>=1.2.0` (the latest). To pick up a newer library later, rebuild with
`docker build --no-cache -t lego-ble:1 .` and restart the app. If the build fails, stop and tell the student (usually: Q not on Wi-Fi).

### 4. Use the hubs from the app's code
Pick the approach that fits their code:

**A. Plain Python (works anywhere):** copy `LEGO addon/lego_hub.py` next to the app's main Python file and read its
docstring (it is the whole API). Create ONE `LegoHub()` at start-up:

```python
from lego_hub import LegoHub, LegoHubError
hub = LegoHub()                    # LegoHub(serial="2279") to pick the hub by Connection Card number
hub.move("forward", 3)             # Double Motor, steps (1 step = half a wheel turn)
hub.turn("left", 90)               # Double Motor, degrees
hub.spin("clockwise", 2)           # Single Motor, full turns
hub.beep(); hub.color(); hub.sticks(); hub.stop()
```
Calls connect on first use (5-20 s), block until the move is done (about 1 s per wheel turn), and raise
`LegoHubError` with a plain sentence. Pass `should_stop=lambda: <True when the user said stop>` so a stop interrupts a move.

**B. If their app already has the ME193 skill system** (a `skill_api.py`, or similar, with a `@skill(examples=[...])`
decorator, an `hw` object with `check()/sleep()/note()/say()/clamp()` and a `Cancelled` exception): copy
`LEGO addon/lego.py` into their `skills/` folder; it defines `lego_move`, `lego_turn`, `lego_spin`, `lego_beep`,
`lego_color`, `lego_controller`. If their `hw` has no `stop_hooks`, `lego.py` wraps `hw.stop_all` itself. Check the
loader prints the new skills at start-up.

Whichever you use, add these actions to their app, with short names:
`lego_move direction=forward|backward steps=N`, `lego_turn direction=left|right degrees=N`,
`lego_spin direction=clockwise|counterclockwise rotations=N`, `lego_beep`, `lego_color`, `lego_controller`.

If their app uses a **small language model** to pick actions (this course uses a 0.5B model): give every LEGO action
two or three example sentences that contain the word **LEGO** (so it isn't confused with any simulated drive/turn), keep
the total number of actions near 15, and put commas and "then" to use for multi-step commands only if their splitter
handles them. A 0.5B model will sometimes pick the wrong action; test the sentences.

### 5. Stop must stop the motors
Whatever their app does on **stop** (a stop command, a stop topic, Ctrl-C, app exit) must also call `hub.stop()`
(or rely on `lego.py`'s stop wrapper). LEGO motors keep running otherwise. This is a safety requirement: do it even if
the student didn't ask.

### 6. Errors
Catch `LegoHubError` (or whatever the skill layer raises) and show its message wherever the app shows messages.
Never let it crash the app.

### 7. Deploy and test
Redeploy the way the student normally does (their start script / deploy task; the app must restart for `app.yaml` and
the brick to take effect). Then, with the student's hub switched on:
1. **Harmless first:** the color sensor read, then a beep.
2. Only then a move: `forward 1 step`, `turn left 45 degrees`, `spin half a turn`. Ask the student to watch the robot.
3. Test stop during a long move.
The brick's startup shows in `docker logs <app>-lego-ble-1` ("all 10 methods registered"). Facts: color values map
0 No color, 1 Red, 2 Yellow, 3 Blue, 4 Teal, 5 Green, 6 Purple, 7 White, 8 Magenta, 9 Orange, 10 Azure; controller
sticks are -100..100.

## Rules the hubs impose
- A hub accepts **one** Bluetooth connection. If connecting fails, ask whether the LEGO app, Coding Canvas or Thonny is
  open, or another process of their app still holds it. Stopping the app releases the hub.
- Hubs need **current firmware**; an "RPC version" / "package needs updating" error means rebuild the image (step 3,
  `--no-cache`); a mismatch where the hub is older means the student must update the hub in the LEGO Education app.
- With no `serial`, the first hub advertising is used; in a classroom ask for the Connection Card number.
- Do not commit or publish anything on the student's behalf.
