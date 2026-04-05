#!/usr/bin/env python3
"""
Expansion of the Universe — Friedmann Equation

Interactive visualization with sliders for Omega_m, Omega_r, Omega_Lambda.
Left panel:  scale factor a(t) vs cosmic time.
Right panel: comoving galaxy grid expanding in physical coordinates.

Solves the Friedmann equation as a second-order ODE:
    adot^2 = H0^2 [Omega_r / a^2 + Omega_m / a + Omega_k + Omega_Lambda a^2]
=>  addot  = H0^2 [-Omega_r / a^3 - Omega_m / (2 a^2) + Omega_Lambda a]

with Omega_k = 1 - Omega_m - Omega_r - Omega_Lambda  and  H0 = 1 units.

Click on either panel to pause / resume the animation.

Author: R. T. Fisher
Course: PHY 252 — Intermediate Astrophysics
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp


# ── Physics ──────────────────────────────────────────────────

def solve_friedmann(Om, Or, OL, t_max=4.0, n_pts=2000):
    """Solve the Friedmann equation for a(t).  Time in units of 1/H0."""
    Ok = 1.0 - Om - Or - OL
    a0 = 1e-4  # start near the Big Bang

    # Initial adot from the first Friedmann equation
    E2 = Or / a0**2 + Om / a0 + Ok + OL * a0**2
    if E2 <= 0:
        # Cannot expand — degenerate parameter choice
        t = np.array([0.0, 1.0])
        return t, np.full_like(t, a0), np.zeros_like(t), Ok
    v0 = np.sqrt(E2)

    def rhs(t, y):
        a = max(y[0], 1e-12)
        return [y[1], -Or / a**3 - Om / (2.0 * a**2) + OL * a]

    # Terminate at Big Crunch (a returns to ~0)
    def crunch(t, y):
        return y[0] - a0
    crunch.terminal = True
    crunch.direction = -1

    # Terminate if runaway expansion (large Lambda)
    def runaway(t, y):
        return y[0] - 50.0
    runaway.terminal = True

    sol = solve_ivp(rhs, (0.0, t_max), [a0, v0],
                    dense_output=True, max_step=0.005,
                    events=[crunch, runaway], rtol=1e-10, atol=1e-12)

    t = np.linspace(0.0, sol.t[-1], n_pts)
    y = sol.sol(t)
    return t, y[0], y[1], Ok


def classify(Ok):
    if Ok > 0.005:
        return "Open"
    elif Ok < -0.005:
        return "Closed"
    return "Flat"


# ── Comoving galaxy grid (circular layout) ──────────────────

# Central observer + concentric rings
_gx_list, _gy_list = [0.0], [0.0]
for r, n in [(0.09, 6), (0.17, 12), (0.25, 18)]:
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    _gx_list.extend(r * np.cos(theta))
    _gy_list.extend(r * np.sin(theta))
gx = np.array(_gx_list)
gy = np.array(_gy_list)
cen = 0  # central "observer" galaxy


# ── Figure layout ────────────────────────────────────────────

fig = plt.figure(figsize=(14, 7.5))
fig.suptitle("Expansion of the Universe \u2014 Friedmann Equation",
             fontsize=14, fontweight="bold")

ax_a = fig.add_axes([0.06, 0.36, 0.41, 0.55])   # a(t) plot
ax_g = fig.add_axes([0.56, 0.36, 0.41, 0.55])   # galaxy grid

# — a(t) panel —
ax_a.set_xlabel(r"Cosmic time  $t \; [H_0^{-1}]$", fontsize=11)
ax_a.set_ylabel(r"Scale factor  $a(t)$", fontsize=11)
ax_a.axhline(1, color="grey", ls="--", lw=0.8, label=r"$a = 1$ (today)")
line_a, = ax_a.plot([], [], "dodgerblue", lw=2.5)
dot_a,  = ax_a.plot([], [], "o", color="crimson", ms=9, zorder=5)
vline   = ax_a.axvline(-1, color="grey", ls=":", lw=0.8)
ax_a.legend(loc="upper left", fontsize=9)

info_box = ax_a.text(
    0.97, 0.97, "", transform=ax_a.transAxes,
    ha="right", va="top", fontsize=9.5, family="monospace",
    bbox=dict(boxstyle="round,pad=0.4", fc="lightyellow", alpha=0.9))

# — Galaxy panel —
ax_g.set_facecolor("#080820")
ax_g.set_xlabel("Physical distance", fontsize=11, color="0.4")
ax_g.set_ylabel("Physical distance", fontsize=11, color="0.4")
ax_g.set_aspect("equal")
ax_g.set_xlim(-3.5, 3.5)
ax_g.set_ylim(-3.5, 3.5)
gal_colors = ["gold" if i == cen else "#88bbff" for i in range(len(gx))]
gal_sizes  = [90 if i == cen else 28 for i in range(len(gx))]
sc = ax_g.scatter(gx, gy, s=gal_sizes, c=gal_colors,
                  edgecolors="w", lw=0.4, zorder=3)
title_g = ax_g.set_title("", fontsize=12, color="white")


# ── Sliders ──────────────────────────────────────────────────

skw = dict(valstep=0.01, valfmt="%.2f", color="steelblue")
ax_sm = fig.add_axes([0.15, 0.22, 0.72, 0.025])
ax_sr = fig.add_axes([0.15, 0.17, 0.72, 0.025])
ax_sl = fig.add_axes([0.15, 0.12, 0.72, 0.025])
s_Om = Slider(ax_sm, r"$\Omega_m$",       0, 3.0, valinit=0.31, **skw)
s_Or = Slider(ax_sr, r"$\Omega_r$",       0, 1.0, valinit=0.00, **skw)
s_OL = Slider(ax_sl, r"$\Omega_\Lambda$", 0, 2.0, valinit=0.69, **skw)


# ── Preset buttons ───────────────────────────────────────────

bkw = dict(color="0.85", hovercolor="0.95")
ax_b1 = fig.add_axes([0.10, 0.03, 0.16, 0.045])
ax_b2 = fig.add_axes([0.30, 0.03, 0.20, 0.045])
ax_b3 = fig.add_axes([0.54, 0.03, 0.12, 0.045])
ax_b4 = fig.add_axes([0.70, 0.03, 0.14, 0.045])
btn_lcdm  = Button(ax_b1, "\u039bCDM",              **bkw)
btn_eds   = Button(ax_b2, "Einstein\u2013de Sitter", **bkw)
btn_open  = Button(ax_b3, "Open",                    **bkw)
btn_close = Button(ax_b4, "Closed",                  **bkw)


def _preset(Om, Or, OL, _event=None):
    s_Om.set_val(Om)
    s_Or.set_val(Or)
    s_OL.set_val(OL)


btn_lcdm.on_clicked(  lambda e: _preset(0.31, 0.00, 0.69))
btn_eds.on_clicked(   lambda e: _preset(1.00, 0.00, 0.00))
btn_open.on_clicked(  lambda e: _preset(0.30, 0.00, 0.00))
btn_close.on_clicked( lambda e: _preset(4.00, 0.00, 0.00))


# ── State & recompute ───────────────────────────────────────

S = {}


def recompute():
    t, a, adot, Ok = solve_friedmann(s_Om.val, s_Or.val, s_OL.val)
    S["t"], S["a"], S["adot"], S["Ok"] = t, a, adot, Ok

    # Present epoch: a(t_now) = 1
    idx1 = np.searchsorted(a, 1.0)
    if 0 < idx1 < len(a):
        f = (1.0 - a[idx1 - 1]) / (a[idx1] - a[idx1 - 1])
        S["t_now"] = t[idx1 - 1] + f * (t[idx1] - t[idx1 - 1])
    else:
        S["t_now"] = None

    # Redraw a(t) curve
    line_a.set_data(t, a)
    amax = min(float(a.max()), 15.0)
    ax_a.set_xlim(0, t[-1] * 1.03)
    ax_a.set_ylim(0, max(amax * 1.1, 2.0))

    # Vertical "now" line
    vline.set_xdata([S["t_now"]] if S["t_now"] else [-1])

    # Info box
    txt = f"{classify(Ok):>6s}   \u03a9k = {Ok:+.3f}"
    if S["t_now"] is not None:
        txt += f"\nAge = {S['t_now']:.3f} H\u2080\u207b\u00b9"
    info_box.set_text(txt)


recompute()


# ── Animation ────────────────────────────────────────────────

N_FRAMES = 400


def animate(i):
    t, a = S["t"], S["a"]
    idx = int(i / N_FRAMES * (len(t) - 1))
    ai = float(a[idx])
    ti = float(t[idx])

    # Marker on the a(t) curve
    dot_a.set_data([ti], [ai])

    # Scale galaxy positions
    sc.set_offsets(np.column_stack([gx * ai, gy * ai]))

    # Galaxy panel title
    title_g.set_text(f"$a = {ai:.3f}$     $t = {ti:.2f}\\,H_0^{{-1}}$")
    return dot_a, sc, title_g


_anim_state = {"anim": None, "paused": False}


def _start_anim():
    """(Re)start the animation from frame 0."""
    if _anim_state["anim"] is not None:
        _anim_state["anim"].event_source.stop()
    _anim_state["paused"] = False
    _anim_state["anim"] = FuncAnimation(fig, animate, frames=N_FRAMES,
                                        interval=25, blit=False, repeat=True)


_start_anim()
# Keep a module-level reference so tests can inspect it
anim = _anim_state["anim"]


def on_slider(_val):
    recompute()
    _start_anim()
    fig.canvas.draw_idle()


s_Om.on_changed(on_slider)
s_Or.on_changed(on_slider)
s_OL.on_changed(on_slider)


def _toggle_pause(event):
    if event.inaxes in (ax_a, ax_g):
        a = _anim_state["anim"]
        if _anim_state["paused"]:
            a.resume()
        else:
            a.pause()
        _anim_state["paused"] = not _anim_state["paused"]


fig.canvas.mpl_connect("button_press_event", _toggle_pause)

plt.show()
