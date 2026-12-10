"""LEGO Education (Computer Science & AI sets) over the Q's Bluetooth LE.

Say "LEGO" in the command so the model picks these instead of the simulated drive/turn skills:
    drive the LEGO robot forward 3 steps       turn the LEGO robot left 90 degrees
    spin the LEGO motor 2 times                beep the LEGO hub        what color does the LEGO sensor see
    what are the LEGO controller sticks doing

How it works: the app's container has no Bluetooth, so the `lego` brick (bricks/lego) runs the real
`legoeducation` library in a second container and these skills talk to it. The first LEGO command
connects to the hub (turn it on first; allow 5-20 s). A hub only accepts ONE Bluetooth connection:
close the LEGO app / Coding Canvas / Thonny first. Update the hubs' firmware (LEGO Education
app or Coding Canvas) if they are old: the software here is the latest `legoeducation`, and a hub
with older firmware can fail to connect or behave oddly. Off the board there is no brick, so these skills
only print what they would do.
"""
import threading
import time
from typing import Literal

from skill_api import skill, hw, Cancelled

# ----------------------------------------------------------------------------- SETTINGS (edit these)
CARD_SERIAL = ""    # the number on your Connection Card, e.g. "2279". "" = connect to the first hub found.
                    # In a room full of LEGO hubs, set this or you may drive your neighbor's robot.
CARD_COLOR = ""     # the color on the card ("azure", ...). Usually leave "".
SPEED = 50          # motor speed, percent (1-100)
# -----------------------------------------------------------------------------------------------------

COLOR_NAMES = {0: "No color", 1: "Red", 2: "Yellow", 3: "Blue", 4: "Teal", 5: "Green",
               6: "Purple", 7: "White", 8: "Magenta", 9: "Orange", 10: "Azure"}   # legoeducation's color table

_devices = {}       # class name -> device proxy, made the first time it is used


class LegoUnavailable(Exception):
    pass


def _device(kind):
    """kind: SingleMotor, DoubleMotor or ColorSensor. Connects on first use."""
    if kind in _devices:
        return _devices[kind]
    try:
        import lego                      # the brick; only exists inside the app on the board
    except ImportError:
        raise LegoUnavailable("simulated: the LEGO brick is not available here (not on the board)")
    kwargs = {}
    if CARD_SERIAL:
        kwargs["card_serial"] = str(CARD_SERIAL)
    if CARD_COLOR:
        kwargs["card_color"] = CARD_COLOR
    dev = getattr(lego, kind)(**kwargs)
    hw.note(f"LEGO: connecting to the {kind} (is it switched on?)")
    hw.check()
    try:
        ok = dev.connect()
    except Exception as e:
        text = str(e)
        if "Version" in text or "needs updating" in text:
            text += " (Hub and software versions do not match. If the hub is older, update its firmware; see the README.)"
        raise LegoUnavailable(f"could not reach the LEGO {kind}: {text}")
    if ok is False:
        raise LegoUnavailable(f"could not find a LEGO {kind}: is it on, close by, and not connected to anything else?")
    _devices[kind] = dev
    hw.note(f"LEGO: {kind} connected")
    return dev


def _run(kind, what, method, *args, timeout=60, **kwargs):
    """Start a movement on the hub and wait for it, but let `stop` cut in at any moment."""
    try:
        dev = _device(kind)
    except LegoUnavailable as e:
        hw.note(f"LEGO ({what}): {e}")
        if str(e).startswith("simulated"):
            hw.sleep(1)
        else:
            hw.say(str(e), matrix="")
        return
    hw.note(f"LEGO: {what}")
    done, result = threading.Event(), {}

    def on_done(r):
        result.update(r or {})
        done.set()

    try:
        getattr(dev, method)(*args, wait=False, on_done=on_done, **kwargs)
        end = time.time() + timeout
        while not done.wait(0.05):
            hw.check()
            if time.time() > end:
                raise TimeoutError("the hub did not finish in time")
    except Cancelled:
        _stop_one(dev)
        raise
    except Exception as e:
        _stop_one(dev)
        hw.say(f"LEGO {what} failed: {e}", matrix="")
        return
    if result.get("ok") is False:
        hw.say(f"LEGO {what} failed: {result.get('error')}", matrix="")


def _stop_one(dev):
    try:
        dev.emergency_stop()
    except Exception as e:
        print(f"[lego] stop failed: {e!r}", flush=True)


def _stop_all():
    for dev in list(_devices.values()):
        _stop_one(dev)


# Every `stop` (and every interrupted command) must stop the motors too. Newer skill_api.py has hw.stop_hooks;
# an older one does not, so wrap hw.stop_all ourselves.
if hasattr(hw, "stop_hooks"):
    hw.stop_hooks.append(_stop_all)
elif not getattr(hw.stop_all, "_lego_wrapped", False):
    _orig_stop_all = hw.stop_all

    def _stop_all_and_lego():
        _orig_stop_all()
        _stop_all()
    _stop_all_and_lego._lego_wrapped = True
    hw.stop_all = _stop_all_and_lego


# ----------------------------------------------------------------------------- the skills
@skill(examples=[
    'drive the LEGO robot forward 3 steps -> lego_move direction=forward steps=3',
    'LEGO go back 2 steps -> lego_move direction=backward steps=2',
    'go forward 1 step -> lego_move direction=forward steps=1',
    'move the LEGO robot ahead 5 steps -> lego_move direction=forward steps=5',
])
def lego_move(direction: Literal["forward", "backward"], steps: float):
    """Drive the LEGO robot (two motors) forward or backward; one step is half a wheel turn."""
    steps = hw.clamp(steps, 0.25, 20)
    _run("DoubleMotor", f"drive {direction} {steps:g} steps", "move_for_degrees",
         int(180 * steps), forward=(direction == "forward"), speed=SPEED, timeout=10 + 4 * steps)


@skill(examples=[
    'turn the LEGO robot left 90 degrees -> lego_turn direction=left degrees=90',
    'LEGO spin around to the right 180 degrees -> lego_turn direction=right degrees=180',
])
def lego_turn(direction: Literal["left", "right"], degrees: float):
    """Turn the LEGO robot on the spot."""
    degrees = hw.clamp(degrees, 1, 720)
    _run("DoubleMotor", f"turn {direction} {degrees:g} degrees", "turn_for_degrees",
         int(degrees), left=(direction == "left"), timeout=10 + degrees / 30)


@skill(examples=[
    'spin the LEGO motor 2 times -> lego_spin direction=clockwise rotations=2',
    'turn the LEGO motor counterclockwise half a turn -> lego_spin direction=counterclockwise rotations=0.5',
])
def lego_spin(direction: Literal["clockwise", "counterclockwise"], rotations: float):
    """Spin the single LEGO motor a number of full turns."""
    rotations = hw.clamp(rotations, 0.1, 20)
    _run("SingleMotor", f"spin {direction} {rotations:g} turns", "run_for_degrees",
         int(360 * rotations), clockwise=(direction == "clockwise"), speed=SPEED, timeout=10 + 3 * rotations)


@skill(examples=['beep the LEGO hub -> lego_beep'])
def lego_beep():
    """Make a LEGO hub beep."""
    try:
        dev = _device("DoubleMotor")
    except LegoUnavailable as e:
        hw.note(f"LEGO (beep): {e}")
        return
    hw.note("LEGO: beep")
    dev.beep()
    hw.sleep(0.5)


@skill(examples=[
    'what color does the LEGO sensor see -> lego_color',
    'read the LEGO color sensor -> lego_color',
])
def lego_color():
    """Read the LEGO color sensor and say the color."""
    try:
        dev = _device("ColorSensor")
    except LegoUnavailable as e:
        hw.note(f"LEGO (color): {e}")
        return
    value = dev.color                    # a number, using the library's color table
    name = COLOR_NAMES.get(value, str(value))
    hw.say(f"The LEGO sensor sees: {name}", matrix=name)


@skill(examples=[
    'what are the LEGO controller sticks doing -> lego_controller',
    'read the LEGO controller -> lego_controller',
])
def lego_controller():
    """Read the two LEGO controller joysticks and say their positions."""
    try:
        dev = _device("Controller")
    except LegoUnavailable as e:
        hw.note(f"LEGO (controller): {e}")
        return
    data = dev.sensor_data()             # leftPercent, rightPercent, leftAngle, rightAngle
    left, right = data.get("leftPercent", 0), data.get("rightPercent", 0)
    hw.say(f"LEGO controller: left stick {left}%, right stick {right}%", matrix=f"L{left} R{right}")
