# LEGO addon for your LLM on Q

Lets your robot app control the LEGO Education hubs (Double Motor, Single Motor, Color Sensor, Controller) over the Q's Bluetooth, for example: `Drive the LEGO robot forward 3 steps`, `Turn the LEGO robot left 90 degrees`, `Spin the LEGO motor 2 times`, `Beep the LEGO hub`, `What color does the LEGO sensor see`.

Your app is your own code, so **your Claude does the integration**. This folder has everything it needs.

## Example commands

Say **LEGO** in the command so your app picks these and not a simulated drive/turn.

| Say | What happens |
|---|---|
| `Drive the LEGO robot forward 3 steps` | Double Motor drives (1 step = half a wheel turn) |
| `Turn the LEGO robot left 90 degrees` | Double Motor turns on the spot |
| `Spin the LEGO motor 2 times` | Single Motor turns 2 full turns |
| `Beep the LEGO hub` | the hub beeps |
| `What color does the LEGO sensor see` | the color sensor's reading |
| `What are the LEGO controller sticks doing` | both joysticks, in percent |
| `Turn the LEGO robot left 90 degrees and then drive forward 2 steps` | two steps, one after the other |

## Do this

1. **Update the firmware** of every LEGO hub you will use (LEGO Education app or Coding Canvas). The Q runs the latest `legoeducation` software; hubs with old firmware may not connect.
2. Put this whole folder (`LEGO addon`) **inside your app folder** (the one with `app.yaml`), and plug your Q into your computer with USB.
3. Open Claude Code in your app folder and paste this prompt:

> Read `LEGO addon/FOR_CLAUDE.md` and follow it: integrate LEGO hub control into my app. Ask me before changing anything that is not described there. Tell me what you changed and what you could not test.

4. When Claude is done, turn on a hub (nothing else connected to it) and try `LEGO color`, then `LEGO beep`, before anything that moves.

## What's in this folder

| File | What it is |
|---|---|
| `FOR_CLAUDE.md` | the instructions for your Claude: what to add, how, and how to test |
| `bricks/lego/` | the Bluetooth bridge (an App Lab "brick"); copied into your app unchanged |
| `lego_hub.py` | plain-Python helper (`LegoHub().move("forward", 3)` ...), works in any app |
| `lego.py` | the same thing as ready-made skills, for apps using the ME193 `skill_api.py` skill system |

## Good to know

- A hub accepts **one** Bluetooth connection. Your app holds it until you stop the app; close the LEGO app, Coding Canvas and Thonny before running.
- The first LEGO command connects (5-20 s).
- In a room full of hubs, give your app the number on your Connection Card (`LegoHub(serial="2279")`, or `CARD_SERIAL` in `lego.py`), or you may connect to a neighbor's hub.
- The brick needs a Docker image built once on your Q (`lego-ble:1`, 1-3 minutes, the Q needs internet). `FOR_CLAUDE.md` has the commands.
- Trouble: *"could not find a LEGO ..."* = hub off, too far, or already connected elsewhere. *"Python package needs updating"* = rebuild the image with `--no-cache` (in `FOR_CLAUDE.md`). Version mismatch with an older hub = update the hub's firmware.
- `legoeducation` is BUSL-1.1 licensed; it is installed on your Q from PyPI, not included here.
