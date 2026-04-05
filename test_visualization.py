"""Tests for expansion_universe.py — visualization and GUI elements."""

import matplotlib
matplotlib.use("Agg")

import importlib.util
import sys
import pathlib
import numpy as np
import pytest

from matplotlib.widgets import Slider, Button
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PathCollection

# Import the module (executes all top-level code under Agg backend)
_mod_path = pathlib.Path(__file__).with_name("expansion_universe.py")
_spec = importlib.util.spec_from_file_location("expansion_universe", _mod_path)
eu = importlib.util.module_from_spec(_spec)
sys.modules["expansion_universe"] = eu
_spec.loader.exec_module(eu)


# ── Figure structure ─────────────────────────────────────────

def test_figure_exists():
    assert eu.fig is not None
    assert hasattr(eu.fig, "axes")


def test_figure_title():
    suptitle = eu.fig._suptitle
    assert suptitle is not None
    assert "Expansion" in suptitle.get_text()
    assert "Friedmann" in suptitle.get_text()


def test_axes_count():
    # 2 plot axes + 3 slider axes + 4 button axes = 9
    assert len(eu.fig.axes) == 9


# ── Axes labels and properties ───────────────────────────────

def test_scale_factor_axes_labels():
    assert "time" in eu.ax_a.get_xlabel().lower() or "t" in eu.ax_a.get_xlabel()
    assert "scale" in eu.ax_a.get_ylabel().lower() or "a" in eu.ax_a.get_ylabel()


def test_galaxy_axes_labels():
    assert "distance" in eu.ax_g.get_xlabel().lower()
    assert "distance" in eu.ax_g.get_ylabel().lower()


def test_galaxy_axes_aspect():
    # get_aspect() may return "equal" or the numeric equivalent 1.0
    assert eu.ax_g.get_aspect() in ("equal", 1.0)


def test_galaxy_axes_limits():
    xl = eu.ax_g.get_xlim()
    yl = eu.ax_g.get_ylim()
    assert xl[0] == pytest.approx(-3.5)
    assert xl[1] == pytest.approx(3.5)
    assert yl[0] == pytest.approx(-3.5)
    assert yl[1] == pytest.approx(3.5)


# ── Sliders ──────────────────────────────────────────────────

def test_sliders_exist():
    assert isinstance(eu.s_Om, Slider)
    assert isinstance(eu.s_Or, Slider)
    assert isinstance(eu.s_OL, Slider)


def test_slider_ranges():
    assert eu.s_Om.valmin == 0.0
    assert eu.s_Om.valmax == 3.0
    assert eu.s_Or.valmin == 0.0
    assert eu.s_Or.valmax == 1.0
    assert eu.s_OL.valmin == 0.0
    assert eu.s_OL.valmax == 2.0


def test_slider_defaults():
    assert eu.s_Om.valinit == pytest.approx(0.31)
    assert eu.s_Or.valinit == pytest.approx(0.00)
    assert eu.s_OL.valinit == pytest.approx(0.69)


def test_slider_step():
    assert eu.s_Om.valstep == pytest.approx(0.01)
    assert eu.s_Or.valstep == pytest.approx(0.01)
    assert eu.s_OL.valstep == pytest.approx(0.01)


# ── Buttons ──────────────────────────────────────────────────

def test_buttons_exist():
    assert isinstance(eu.btn_lcdm, Button)
    assert isinstance(eu.btn_eds, Button)
    assert isinstance(eu.btn_open, Button)
    assert isinstance(eu.btn_close, Button)


def test_button_labels():
    assert "CDM" in eu.btn_lcdm.label.get_text()
    assert "Sitter" in eu.btn_eds.label.get_text()
    assert "Open" in eu.btn_open.label.get_text()
    assert "Closed" in eu.btn_close.label.get_text()


# ── Galaxy grid geometry ─────────────────────────────────────

def test_galaxy_count():
    assert len(eu.gx) == 37
    assert len(eu.gy) == 37


def test_galaxy_scatter_exists():
    assert isinstance(eu.sc, PathCollection)
    offsets = eu.sc.get_offsets()
    assert offsets.shape == (37, 2)


def test_galaxy_center_at_origin():
    assert eu.gx[0] == pytest.approx(0.0)
    assert eu.gy[0] == pytest.approx(0.0)


def test_galaxy_ring_radii():
    r = np.sqrt(eu.gx**2 + eu.gy**2)
    r_sorted = np.sort(r[1:])  # skip center
    # Ring 1: 6 galaxies at r=0.09
    np.testing.assert_allclose(r_sorted[:6], 0.09, atol=1e-10)
    # Ring 2: 12 galaxies at r=0.17
    np.testing.assert_allclose(r_sorted[6:18], 0.17, atol=1e-10)
    # Ring 3: 18 galaxies at r=0.25
    np.testing.assert_allclose(r_sorted[18:], 0.25, atol=1e-10)


def test_galaxy_ring_counts():
    r = np.sqrt(eu.gx**2 + eu.gy**2)
    assert np.sum(np.isclose(r, 0.0)) == 1      # center
    assert np.sum(np.isclose(r, 0.09)) == 6     # ring 1
    assert np.sum(np.isclose(r, 0.17)) == 12    # ring 2
    assert np.sum(np.isclose(r, 0.25)) == 18    # ring 3


def test_galaxy_center_color_gold():
    colors = eu.sc.get_facecolors()
    # Gold ~ (1.0, 0.84, 0.0, 1.0) in RGBA
    assert colors[0][0] > 0.9   # R close to 1
    assert colors[0][1] > 0.7   # G close to 0.84
    assert colors[0][2] < 0.1   # B close to 0


# ── Animation ────────────────────────────────────────────────

def test_animation_object():
    assert eu.N_FRAMES == 400
    # anim is the initial FuncAnimation; _anim_state holds the live one
    assert eu.anim is not None


def test_animate_frame_zero():
    eu.recompute()
    result = eu.animate(0)
    assert len(result) == 3  # (dot_a, sc, title_g)
    offsets = eu.sc.get_offsets()
    # All physical positions near zero (a ~ 1e-4)
    assert np.all(np.abs(offsets) < 0.01)


def test_animate_frame_scaling():
    eu.recompute()
    frame = eu.N_FRAMES // 2
    eu.animate(frame)
    t, a = eu.S["t"], eu.S["a"]
    idx = int(frame / eu.N_FRAMES * (len(t) - 1))
    ai = float(a[idx])
    offsets = eu.sc.get_offsets()
    expected_x = eu.gx * ai
    expected_y = eu.gy * ai
    np.testing.assert_allclose(offsets[:, 0], expected_x, atol=1e-10)
    np.testing.assert_allclose(offsets[:, 1], expected_y, atol=1e-10)


# ── Info box ─────────────────────────────────────────────────

def test_info_box_default():
    eu.s_Om.set_val(0.31)
    eu.s_Or.set_val(0.00)
    eu.s_OL.set_val(0.69)
    eu.recompute()
    txt = eu.info_box.get_text()
    assert "Flat" in txt
    assert "Age" in txt


def test_info_box_open():
    eu.s_Om.set_val(0.30)
    eu.s_Or.set_val(0.00)
    eu.s_OL.set_val(0.00)
    eu.recompute()
    txt = eu.info_box.get_text()
    assert "Open" in txt


# ── Line data ────────────────────────────────────────────────

def test_line_a_has_data():
    eu.recompute()
    xdata, ydata = eu.line_a.get_data()
    assert len(xdata) > 0
    assert len(ydata) > 0
