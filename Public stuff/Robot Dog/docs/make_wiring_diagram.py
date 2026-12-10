"""Draws Rover's wiring diagram -> docs/rover_wiring.png (for the Notion page).
Run: python make_wiring_diagram.py   (needs matplotlib)"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

INK = "#1d1d1d"
GREY = "#555555"
COL = {"pwr": "#d62728", "gnd": "#222222", "pwm": "#ff8c00", "sda": "#1f77b4",
       "scl": "#2ca02c", "servo": "#e6b800", "usb": "#7f7f7f", "motor": "#8c564b"}

fig, ax = plt.subplots(figsize=(16, 10.5), dpi=150)
ax.set_xlim(0, 16)
ax.set_ylim(0, 10.5)
ax.axis("off")
fig.patch.set_facecolor("white")


def block(x, y, w, h, title, sub="", fc="#f4f1ea", ty=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=INK, lw=2))
    ty = y + h - 0.32 if ty is None else ty
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=14, weight="bold")
    if sub:
        ax.text(x + w / 2, ty - 0.42, sub, ha="center", va="center", fontsize=9.5, color=GREY)


def dot(x, y):
    ax.add_patch(Circle((x, y), 0.07, fc=INK, zorder=5))


def pin(x, y, label, side):
    """Pin dot on a block's left or right edge, label just inside the block."""
    dot(x, y)
    if side == "left":
        ax.text(x + 0.15, y, label, ha="left", va="center", fontsize=10.5, family="monospace", zorder=6)
    else:
        ax.text(x - 0.15, y, label, ha="right", va="center", fontsize=10.5, family="monospace", zorder=6)


def wire(pts, kind):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=COL[kind], lw=3, solid_capstyle="round", zorder=3)


def tag(x, y, text, kind, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=9, color=COL[kind], weight="bold",
            bbox=dict(fc="white", ec="none", pad=0.6), zorder=4)


# ---------------- title ----------------
ax.text(0.3, 10.2, "Rover: wiring diagram", fontsize=20, weight="bold", va="center")
ax.text(0.3, 9.78, "Arduino UNO Q · Cytron Maker Drive · MPU6050 · MG995 tail servo · 2× TT motors",
        fontsize=11, color=GREY, va="center")

# ---------------- blocks ----------------
block(5.2, 2.2, 3.8, 5.6, "Arduino UNO Q", "Linux: LLM, camera, MQTT\nMCU: motors, IMU, reflexes", ty=4.3)
ax.text(7.1, 2.95, "built-in 13×8 LED matrix\n(Rover's face)", ha="center", va="center",
        fontsize=9.5, color=GREY, style="italic")
block(11.0, 2.4, 2.6, 5.0, "Maker Drive", "MX1508\nmotor driver", ty=4.0)
block(0.4, 3.7, 2.6, 2.9, "MPU6050 IMU", "flat, X arrow forward,\nbetween the wheels")
block(6.2, 8.45, 4.2, 1.05, "5 V USB battery pack", "split at the pack: one lead to the\nboard, one to the motor driver",
      ty=9.25)
block(0.4, 7.6, 2.6, 1.15, "USB webcam")
block(9.4, 0.25, 3.5, 1.25, "MG995 tail servo", "yellow · red · brown", ty=1.05)
block(14.2, 6.1, 1.6, 1.4, "Left\nmotor", fc="#fff3c4", ty=7.05)
block(14.2, 3.7, 1.6, 1.4, "Right\nmotor", fc="#fff3c4", ty=4.65)
for y in (6.45, 4.05):  # yellow wheel hubs
    ax.add_patch(Circle((15.0, y), 0.17, fc="#f2c230", ec=INK, lw=1.2, zorder=4))

# ---------------- UNO Q pins ----------------
UR, UL = 9.0, 5.2
for y, n in [(7.0, "D5"), (6.6, "D6"), (6.2, "D9"), (5.8, "D10"), (5.0, "GND"), (3.6, "D3")]:
    pin(UR, y, n, "right")
for y, n in [(6.4, "3.3V"), (6.0, "GND"), (5.6, "SDA"), (5.2, "SCL")]:
    pin(UL, y, n, "left")
dot(7.1, 7.8)
ax.text(7.1, 7.5, "USB-C", ha="center", va="center", fontsize=10.5, family="monospace")

# ---------------- Maker Drive pins ----------------
ML, MR = 11.0, 13.6
for y, n in [(7.0, "M1A"), (6.6, "M1B"), (6.2, "M2A"), (5.8, "M2B"), (5.0, "GND")]:
    pin(ML, y, n, "left")
pin(MR, 6.8, "M1 out", "right")
pin(MR, 4.4, "M2 out", "right")
dot(12.6, 7.4)
ax.text(12.75, 7.7, "VB+ / VB−", ha="left", va="center", fontsize=10, family="monospace")
dot(11.7, 2.4)
ax.text(11.7, 2.65, "5VO", ha="center", va="center", fontsize=10, family="monospace")
dot(12.6, 2.4)
ax.text(12.6, 2.65, "GND", ha="center", va="center", fontsize=10, family="monospace")

# ---------------- IMU pins ----------------
for y, n in [(5.55, "VCC"), (5.15, "GND"), (4.75, "SDA"), (4.35, "SCL")]:
    pin(3.0, y, n, "right")

# ---------------- wires ----------------
for y in (7.0, 6.6, 6.2, 5.8):                     # PWM, straight across
    wire([(UR, y), (ML, y)], "pwm")
tag(10.0, 7.25, "PWM", "pwm")
wire([(UR, 5.0), (ML, 5.0)], "gnd")
tag(10.0, 5.22, "shared GND", "gnd")

wire([(MR, 6.8), (14.2, 6.8)], "motor")           # motors
wire([(MR, 4.4), (14.2, 4.4)], "motor")

wire([(3.0, 5.55), (4.1, 5.55), (4.1, 6.4), (UL, 6.4)], "pwr")      # IMU
wire([(3.0, 5.15), (4.3, 5.15), (4.3, 6.0), (UL, 6.0)], "gnd")
wire([(3.0, 4.75), (4.5, 4.75), (4.5, 5.6), (UL, 5.6)], "sda")
wire([(3.0, 4.35), (4.7, 4.35), (4.7, 5.2), (UL, 5.2)], "scl")
tag(4.1, 6.62, "3.3V", "pwr")
ax.text(3.85, 3.95, "I²C, pins next\nto AREF", ha="center", va="top", fontsize=9,
        color=COL["sda"], weight="bold")

wire([(7.1, 8.45), (7.1, 7.8)], "usb")
tag(7.55, 8.12, "USB", "usb", ha="left")
wire([(9.6, 8.45), (9.6, 8.1), (12.6, 8.1), (12.6, 7.4)], "pwr")
tag(11.0, 8.1, "spliced USB cable → VB", "pwr")

wire([(3.0, 8.15), (6.5, 8.15), (6.5, 7.8)], "usb")                # webcam
dot(6.5, 7.8)
tag(4.75, 8.15, "USB, via hub (camera for “heel”)", "usb")

wire([(UR, 3.6), (10.0, 3.6), (10.0, 1.5)], "servo")               # tail servo
tag(10.0, 2.5, "signal", "servo")
wire([(11.7, 2.4), (11.7, 1.5)], "pwr")
tag(11.7, 1.95, "5V", "pwr")
wire([(12.6, 2.4), (12.6, 1.5)], "gnd")
tag(12.6, 1.95, "GND", "gnd")

# ---------------- legend ----------------
lx, ly = 0.4, 2.75
ax.text(lx, ly, "Wire key", fontsize=11, weight="bold", va="center")
for i, (k, name) in enumerate([("pwr", "power"), ("gnd", "ground"), ("pwm", "motor PWM"),
                               ("sda", "I²C SDA"), ("scl", "I²C SCL"), ("servo", "servo signal"),
                               ("motor", "motor leads"), ("usb", "USB")]):
    yy = ly - 0.32 - i * 0.28
    ax.plot([lx, lx + 0.5], [yy, yy], color=COL[k], lw=3)
    ax.text(lx + 0.65, yy, name, va="center", fontsize=9.5)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rover_wiring.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)
