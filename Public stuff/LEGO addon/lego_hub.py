"""LEGO Education hubs from plain Python, for any robot app (no skill system needed).

    from lego_hub import LegoHub, LegoHubError

    hub = LegoHub()                      # LegoHub(serial="2279") to pick the hub with that Connection Card number
    hub.move("forward", 3)               # Double Motor: 3 steps (1 step = half a wheel turn)
    hub.turn("left", 90)                 # Double Motor: turn on the spot, degrees
    hub.spin("clockwise", 2)             # Single Motor: full turns
    hub.beep()
    print(hub.color())                   # Color Sensor: "Yellow", "Red", ... or "No color"
    left, right = hub.sticks()           # Controller joysticks, -100..100
    hub.stop()                           # stop every motor NOW (also call this when your app stops)

Every call connects to its hub the first time (turn it on first; 5-20 s) and raises LegoHubError with a plain
sentence if it can't. Movement calls wait until the move is finished. To let a "stop" button interrupt
them, pass should_stop=lambda: <True when the user said stop>; they then stop the motors and raise
LegoHubError("stopped").

This only works INSIDE an App Lab app on the Q whose app.yaml lists the `lego` brick (add_lego.py does that):
the app's container has no Bluetooth, and the brick runs the real library in a second container.
Hubs need up-to-date firmware (LEGO Education app or Coding Canvas), and take ONE connection at a time.
"""
import threading
import time

COLOR_NAMES = {0: "No color", 1: "Red", 2: "Yellow", 3: "Blue", 4: "Teal", 5: "Green",
               6: "Purple", 7: "White", 8: "Magenta", 9: "Orange", 10: "Azure"}


class LegoHubError(RuntimeError):
    pass


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class LegoHub:
    def __init__(self, serial="", color="", speed=50, should_stop=None, log=print):
        self.serial, self.card_color, self.speed = str(serial or ""), color or "", int(_clamp(speed, 1, 100))
        self.should_stop = should_stop or (lambda: False)
        self.log = log
        self._devices = {}

    # ------------------------------------------------------------ connection
    def _dev(self, kind):
        if kind in self._devices:
            return self._devices[kind]
        try:
            import lego                       # the brick: only exists inside the app on the Q
        except ImportError:
            raise LegoHubError("the LEGO brick is not available here: run this inside your App Lab app on the Q "
                               "(app.yaml must list `- lego: {}`; run add_lego.py)")
        kwargs = {}
        if self.serial:
            kwargs["card_serial"] = self.serial
        if self.card_color:
            kwargs["card_color"] = self.card_color
        dev = getattr(lego, kind)(**kwargs)
        self.log(f"LEGO: connecting to the {kind} (is it switched on?)")
        try:
            ok = dev.connect()
        except Exception as e:
            text = str(e)
            if "Version" in text or "needs updating" in text:
                text += " (hub and software versions differ: if the hub is older, update its firmware)"
            raise LegoHubError(f"could not reach the LEGO {kind}: {text}")
        if ok is False:
            raise LegoHubError(f"could not find a LEGO {kind}: is it on, close by, and not connected to anything else?")
        self._devices[kind] = dev
        return dev

    # ------------------------------------------------------------ helpers
    def _run(self, kind, method, *args, timeout=60, **kwargs):
        dev = self._dev(kind)
        done, result = threading.Event(), {}

        def on_done(r):
            result.update(r or {})
            done.set()

        try:
            getattr(dev, method)(*args, wait=False, on_done=on_done, **kwargs)
            end = time.time() + timeout
            while not done.wait(0.05):
                if self.should_stop():
                    raise LegoHubError("stopped")
                if time.time() > end:
                    raise LegoHubError("the hub did not finish in time")
        except Exception:
            self._stop_one(dev)
            raise
        if result.get("ok") is False:
            raise LegoHubError(f"LEGO {method} failed: {result.get('error')}")

    @staticmethod
    def _stop_one(dev):
        try:
            dev.emergency_stop()
        except Exception as e:
            print(f"[lego] stop failed: {e!r}", flush=True)

    # ------------------------------------------------------------ what it can do
    def move(self, direction, steps):
        """Double Motor, direction "forward" or "backward", steps (1 step = half a wheel turn)."""
        steps = _clamp(float(steps), 0.25, 20)
        self._run("DoubleMotor", "move_for_degrees", int(180 * steps), forward=(direction == "forward"),
                  speed=self.speed, timeout=10 + 4 * steps)

    def turn(self, direction, degrees):
        """Double Motor, direction "left" or "right", degrees."""
        degrees = _clamp(float(degrees), 1, 720)
        self._run("DoubleMotor", "turn_for_degrees", int(degrees), left=(direction == "left"),
                  timeout=10 + degrees / 30)

    def spin(self, direction, rotations):
        """Single Motor, direction "clockwise" or "counterclockwise", full turns."""
        rotations = _clamp(float(rotations), 0.1, 20)
        self._run("SingleMotor", "run_for_degrees", int(360 * rotations), clockwise=(direction == "clockwise"),
                  speed=self.speed, timeout=10 + 3 * rotations)

    def beep(self):
        self._dev("DoubleMotor").beep()

    def color(self):
        """Color Sensor: the color name."""
        value = self._dev("ColorSensor").color
        return COLOR_NAMES.get(value, str(value))

    def sticks(self):
        """Controller: (left, right) joystick positions, -100..100."""
        data = self._dev("Controller").sensor_data()
        return data.get("leftPercent", 0), data.get("rightPercent", 0)

    def stop(self):
        """Stop every LEGO motor that has been used. Safe to call any time, even if nothing is connected."""
        for dev in list(self._devices.values()):
            self._stop_one(dev)
