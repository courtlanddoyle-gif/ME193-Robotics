"""Robot Dog: Linux side (the "brain").

    MQTT command -> fast path (stop / status / !debug)  -> act now
                 -> planner (rules now, LLM later) -> validator -> executor
                                                          -> replies over MQTT

Everything that touches the sketch runs in loop(), the only thread allowed
to use the Bridge. MQTT messages and Bridge callbacks arrive on their own
threads and are only queued.

On the UNO Q this runs inside App Lab. On a laptop:
    python main.py --sim            fake robot, real MQTT
    python main.py --sim --stdin    fake robot, type commands in the terminal
"""

import argparse
import json
import re
import sys
import threading
import time
from collections import deque

import config
import guard
import planner_rules
from display import Display
from executor import Executor
from robot import make_robot
from skills import Context, describe_skills, resolve_topic
from validator import PlanError, validate

try:
    from arduino.app_utils import App, Logger
    ON_BOARD = True
    _logger = Logger("robot-dog")
    log = _logger.info
except ImportError:
    ON_BOARD = False
    try:
        sys.stdout.reconfigure(encoding="utf-8")   # so ° prints in a Windows console
    except Exception:
        pass

    def log(msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)


STOP_RE = re.compile(r"^\s*(stop|halt|freeze|bad dog|no+|emergency stop|e-?stop)\b[\s.!]*$", re.I)
STATUS_RE = re.compile(r"^\s*/?(status|are you (ok|alive|there|running)|ping)\??\s*$", re.I)


class StdinLink:
    """Stand-in for MQTT: commands from the keyboard, publishes printed."""

    def __init__(self):
        self.inbox = deque()
        threading.Thread(target=self._read, daemon=True).start()
        self.transport = "stdin"
        self.connected = threading.Event()
        self.connected.set()

    def _read(self):
        for line in sys.stdin:
            if line.strip():
                self.inbox.append((config.CMD_TOPIC, line.strip(), time.time()))

    def get(self):
        return self.inbox.popleft() if self.inbox else None

    def publish(self, topic, text, retain=False):
        if topic != config.STATUS_TOPIC:
            print(f"  >>> MQTT {topic}: {text}", flush=True)

    def tick(self):
        pass


class Dog:
    def __init__(self, robot, link):
        self.robot = robot
        self.link = link
        self.started = time.time()
        self.display = Display(robot)
        self.ctx = Context(robot, self.display, self.publish, self.started)
        self.ctx.log = log
        if ON_BOARD:
            from vision import Vision
            self.ctx.vision = Vision(log=log)
        self.executor = Executor(self.ctx, log=log)
        self.queue = deque()
        self.brain = "rules"
        self.llm = None
        self.llm_ready = False
        self.thinking = None        # (command, thread, result holder) while the LLM plans
        if config.BRAIN == "llm":
            from planner_llm import LlmPlanner
            self.llm = LlmPlanner(config.LLM_URL, config.LLM_MODEL, timeout=config.LLM_TIMEOUT_S)
            threading.Thread(target=self._warm_up, daemon=True).start()
        self.last_status = 0.0
        self.last_status_doc = None
        self.idle_face_at = 0.0
        self.petting = config.PETTING       # pat -> tail wag; "!pet on/off"
        self.last_handled = 0.0
        self.last_pet = 0.0
        self.last_recal = 0.0
        self.last_touched = 0.0
        self.gyro_bad_since = 0.0
        self.display.show_face("happy")

    # ------------------------------------------------------------ output ----
    def publish(self, topic, text, retain=False):
        log(f"publish {topic}: {text}")
        self.link.publish(topic, text, retain=retain)

    def reply(self, text, topic=None):
        for t in resolve_topic(topic):
            self.publish(t, text)

    # ----------------------------------------------------------- commands ---
    def handle(self, text):
        text = text.strip()[:config.MAX_COMMAND_CHARS]
        if not text:
            return
        log(f"command: {text!r}")

        if STOP_RE.match(text):              # safety first: no planner, no queue
            self.queue.clear()
            self.thinking = None             # a plan still being generated is thrown away
            self.executor.cancel("stop command")
            self.robot.stop()
            self.robot.tail_off()
            self.display.show_face("sad")
            self.reply("Stopped.")
            return
        if STATUS_RE.match(text):
            self.reply(self.status_sentence())
            return
        if text.startswith("!"):
            self.debug(text[1:].strip())
            return
        if len(self.queue) >= config.MAX_QUEUED_COMMANDS:
            self.reply("I'm busy; my queue is full. Send \"stop\" to clear it.")
            return
        self.queue.append(text)

    # ---- the LLM runs on its own thread: a plan takes seconds, and the main
    # loop must keep the heartbeat going and answer "stop" meanwhile ----------
    def _warm_up(self):
        """Load the model and cache the long shared prompt prefix now, so the
        first real command takes seconds instead of a minute or two."""
        from planner_llm import LlmPlanner
        # the first call reads the whole ~900-token prompt at ~10 tok/s: give it
        # 5 minutes (a 60 s timeout cancelled it and started over, forever)
        warm = LlmPlanner(config.LLM_URL, config.LLM_MODEL, timeout=300)
        for attempt in range(30):
            try:
                t0 = time.time()
                warm.plan("sit")
                self.llm_ready = True
                self.brain = f"llm:{config.LLM_MODEL}"
                log(f"LLM warm ({config.LLM_MODEL}) in {time.time() - t0:.0f} s")
                return
            except Exception as e:
                log(f"LLM not ready ({e}); retrying in 10 s, using rules meanwhile")
                time.sleep(10)

    def _plan_worker(self, text, holder):
        try:
            holder["raw"] = self.llm.plan(text)
            holder["info"] = dict(self.llm.last)
        except Exception as e:
            holder["error"] = str(e)

    def start_next(self):
        if self.thinking:
            text, thread, holder = self.thinking
            if thread.is_alive():
                return
            self.thinking = None
            self.display.show_face("happy")
            if "error" in holder:
                log(f"LLM failed ({holder['error']}); using the rules for {text!r}")
                self._run(text, self._rules_checked(text))
            else:
                info = holder.get("info", {})
                plan, source = guard.cascade(text, holder["raw"])
                self.last_source = source
                log(f"LLM ({info.get('wall_s', 0):.1f} s, {info.get('gen_tokens')} tokens): "
                    f"{info.get('raw')} -> using {source}")
                self._run(text, plan)
            return
        if self.executor.busy or not self.queue:
            return
        text = self.queue.popleft()
        if self.llm and self.llm_ready:
            holder = {}
            t = threading.Thread(target=self._plan_worker, args=(text, holder), daemon=True)
            t.start()
            self.thinking = (text, t, holder)
            self.display.show_face("thinking")
        else:
            self._run(text, self._rules_checked(text))

    def _rules_checked(self, text):
        """The rule planner, through the same guard as the LLM."""
        raw = planner_rules.plan(text)
        try:
            return guard.check(text, raw)
        except guard.GuardRejected as e:
            return {"refuse": str(e)}

    def _run(self, text, raw):
        try:
            plan = validate(raw)
        except PlanError as e:
            self.refuse(text, str(e))
            return
        self.executor.start(text, plan)

    def refuse(self, text, why):
        log(f"refused {text!r}: {why}")
        why = why.rstrip(".")
        if "I can:" not in why and "I can report" not in why:
            why += f". I can: {describe_skills()}"
        self.reply(f"{config.DOG_NAME} tilts its head. {why}.")
        # the confused head tilt, as a mini plan (only if nothing else is running)
        self.executor.start("(confused head tilt)", {"steps": [{"skill": "head_tilt"},
                                                                {"skill": "face", "name": "neutral"}]})

    # -------------------------------------------------------------- debug ---
    def debug(self, cmd):
        """Bring-up commands, e.g. "!raw 60 60 1000", "!param min_pwm 95", "!turn 90"."""
        p = cmd.split()
        try:
            if not p:
                raise ValueError
            c = p[0].lower()
            if c == "raw":
                self.robot.raw(int(p[1]), int(p[2]), int(p[3]))
            elif c == "drive":
                self.robot.drive(int(p[1]), int(p[2]))
            elif c == "turn":
                self.robot.turn_by(float(p[1]), int(p[2]) if len(p) > 2 else config.TURN_SPEED)
            elif c == "param":
                self.robot.set_param(p[1].lower(), int(p[2]))
            elif c in ("cal", "calibrate"):
                self.robot.calibrate()
            elif c == "zero":
                self.robot.zero_yaw()
            elif c == "tail":
                if p[1] == "wag":
                    self.robot.tail_wag(int(p[2]) if len(p) > 2 else 4,
                                        int(p[3]) if len(p) > 3 else 25)
                elif p[1] == "off":
                    self.robot.tail_off()
                else:
                    self.robot.tail_angle(int(p[1]))
            elif c == "look":
                v = self.ctx.vision
                if v is None:
                    self.reply("no vision on this robot")
                    return
                v.want(4.0)
                self._look_reply_at = time.time() + 3.0   # answered from loop()
                return
            elif c == "pet":
                self.petting = p[1].lower() == "on"
            elif c == "face":
                self.display.show_face(p[1])
            elif c == "text":
                self.display.show_text(cmd[4:].strip())
            elif c == "state":
                s = self.robot.snapshot()
                s.update(calibration=self.robot.calibration,
                         events=[e[1] for e in list(self.robot.events)[-5:]])
                self.reply(json.dumps({k: round(v, 2) if isinstance(v, float) else v
                                       for k, v in s.items()}, default=str))
                return
            else:
                raise ValueError
            self.reply(f"ok: !{cmd}")
        except (ValueError, IndexError):
            self.reply("debug: !raw L R ms | !drive speed ms | !turn deg [speed] | "
                       "!param name value | !cal | !zero | !tail wag [n] [amp] / angle / off | "
                       "!pet on/off | !face name | !text words | !state")

    # ---------------------------------------------------------- reflexes ----
    def react(self, events):
        for t, name, value in events:
            handled = name in ("tipped", "freefall", "picked_up", "twisted")
            # being held makes a stream of these: log the first of a burst only
            if not (handled and t - self.last_handled < 1.0):
                log(f"reflex: {name} ({value:.2f})" if isinstance(value, float) else f"reflex: {name}")
            if handled:
                self.last_handled = t
            self.last_touched = t
            if self.executor.busy:
                continue   # the running skill sees its move fail and handles it
            if handled:
                self.display.show_face("startled")
            elif name == "bump":
                self.display.show_text("OUCH", repeat=False)
            elif name == "tap":
                # a pat only counts if nobody has been carrying it around
                # lately, and at most one wag every 5 s
                if (not self.petting or t - self.last_handled < 3.0
                        or t - self.last_pet < 5.0):
                    continue
                self.last_pet = t
                self.display.show_face("heart")
                self.robot.tail_wag(3, 20, 350)
            self.idle_face_at = time.time() + 3

    # ------------------------------------------------- gyro self-check -------
    def check_gyro(self):
        """If the IMU was calibrated while Rover was being carried, the gyro
        thinks it's turning while it sits still, and every turn then times
        out. So: idle + motors off + nobody touching it + gyro still reads
        rotation for 4 s -> recalibrate. Also retry a calibration that
        reported being disturbed."""
        now = time.time()
        cal = self.robot.calibration
        if cal and cal.get("moved") and cal["time"] > self.last_recal and now - cal["time"] > 3:
            self._recalibrate("last calibration was disturbed")
            return
        s = self.robot.snapshot()
        idle = (not self.executor.busy and not self.thinking and s["left"] == 0 and s["right"] == 0
                and now - self.last_touched > 5)
        if idle and abs(s["gz"]) > 3.0:
            self.gyro_bad_since = self.gyro_bad_since or now
            if now - self.gyro_bad_since > 4 and now - self.last_recal > 20:
                self._recalibrate(f"gyro reads {s['gz']:.1f} deg/s while sitting still")
        else:
            self.gyro_bad_since = 0.0

    def _recalibrate(self, why):
        log(f"recalibrating the IMU: {why}")
        self.last_recal = time.time()
        self.gyro_bad_since = 0.0
        self.robot.calibrate()

    # ------------------------------------------------------------ status ----
    def status_doc(self):
        s = self.robot.snapshot()
        last = self.executor.last_outcome
        thinking = self.thinking[0] if self.thinking else None
        return {
            "online": True, "dog": config.DOG_NAME,
            "state": "thinking" if thinking else "busy" if self.executor.busy else "idle",
            "doing": (f"planning with the LLM" if thinking else
                      self.executor.doing() or "waiting for a command"),
            "command": thinking or self.executor.command,
            "queued": len(self.queue),
            "last": {"outcome": last[0], "command": last[1], "detail": last[2]} if last else None,
            "heading_deg": round(s["yaw"]) % 360,
            "imu_ok": s["imu_ok"],
            "brain": self.brain,
            "mqtt": getattr(self.link, "transport", "?"),
            "uptime_s": int(time.time() - self.started),
        }

    def status_sentence(self):
        d = self.status_doc()
        up = d["uptime_s"] // 60
        parts = [f"{config.DOG_NAME} is online (up {up} min)."]
        if d["state"] == "thinking":
            parts.append(f"Thinking about \"{d['command']}\" (planning with the LLM).")
        elif d["state"] == "busy":
            parts.append(f"Doing: {d['doing']} for \"{d['command']}\".")
        else:
            parts.append("Idle, waiting for a command.")
        if d["queued"]:
            parts.append(f"{d['queued']} command(s) queued.")
        parts.append(f"Heading {d['heading_deg']}°. Brain: {d['brain']}.")
        if not d["imu_ok"]:
            parts.append("Warning: IMU not found, so turns are disabled.")
        return " ".join(parts)

    def publish_status(self, force=False):
        doc = self.status_doc()
        key = (doc["state"], doc["doing"], doc["queued"], doc["mqtt"])
        now = time.time()
        if force or key != self.last_status_doc or now - self.last_status > config.STATUS_EVERY_S:
            self.last_status, self.last_status_doc = now, key
            self.link.publish(config.STATUS_TOPIC, json.dumps(doc), retain=True)

    # -------------------------------------------------------------- loop ----
    def loop(self):
        t0 = time.time()
        while (msg := self.link.get()) is not None:
            topic, text, _ = msg
            if topic == config.CMD_TOPIC:
                self.handle(text)
            elif topic == config.STATUS_TOPIC and not text.lstrip().startswith("{"):
                # someone poked the status topic (our own posts are JSON):
                # refresh it and answer in words too
                log(f"status request on {topic}: {text!r}")
                self.publish_status(force=True)
                self.reply(self.status_sentence())
        self.react(self.robot.pop_events())
        self.check_gyro()
        if getattr(self, "_look_reply_at", 0) and time.time() > self._look_reply_at:
            self._look_reply_at = 0
            v = self.ctx.vision
            d = v.latest(max_age=3.0)
            self.reply(f"look: fps {v.fps:.1f}, error {v.error}, person {d}, all {v.last_raw}")
        self.start_next()
        self.executor.tick()
        if not self.executor.busy and self.idle_face_at and time.time() > self.idle_face_at:
            self.idle_face_at = 0
            self.display.show_face("happy")
        self.display.tick()
        self.robot.tick()
        self.link.tick()
        self.publish_status()
        time.sleep(max(0.0, 1 / config.LOOP_HZ - (time.time() - t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="fake robot (laptop)")
    ap.add_argument("--stdin", action="store_true", help="commands from the keyboard, not MQTT")
    ap.add_argument("--quiet", action="store_true", help="don't print the simulated matrix")
    args = ap.parse_args([] if ON_BOARD else None)

    robot = make_robot(sim=args.sim or not ON_BOARD, quiet=args.quiet)
    if args.stdin:
        link = StdinLink()
    else:
        from mqtt_link import MultiLink
        link = MultiLink(log=log)
    dog = Dog(robot, link)
    log(f"{config.DOG_NAME} ready: commands on {config.CMD_TOPIC}, status on {config.STATUS_TOPIC}")

    if ON_BOARD:
        App.run(user_loop=dog.loop)
    else:
        try:
            while True:
                dog.loop()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__" or ON_BOARD:
    main()
