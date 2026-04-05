"""Tests for expansion_universe.py — physics and math correctness."""

import matplotlib
matplotlib.use("Agg")

import importlib.util
import sys
import pathlib
import numpy as np
import pytest

# Import the module (executes all top-level code under Agg backend)
_mod_path = pathlib.Path(__file__).with_name("expansion_universe.py")
_spec = importlib.util.spec_from_file_location("expansion_universe", _mod_path)
eu = importlib.util.module_from_spec(_spec)
sys.modules["expansion_universe"] = eu
_spec.loader.exec_module(eu)


def age_of_universe(t, a):
    """Return cosmic time at a=1 via linear interpolation, or None."""
    idx = np.searchsorted(a, 1.0)
    if idx <= 0 or idx >= len(a):
        return None
    f = (1.0 - a[idx - 1]) / (a[idx] - a[idx - 1])
    return t[idx - 1] + f * (t[idx] - t[idx - 1])


# ── Einstein-de Sitter (Om=1, Or=0, OL=0) ───────────────────

def test_eds_age():
    t, a, adot, Ok = eu.solve_friedmann(1.0, 0.0, 0.0)
    t_now = age_of_universe(t, a)
    assert t_now == pytest.approx(2 / 3, abs=2e-3)


def test_eds_power_law():
    t, a, adot, Ok = eu.solve_friedmann(1.0, 0.0, 0.0, t_max=4.0, n_pts=4000)
    mask = a > 0.01
    coeffs = np.polyfit(np.log(t[mask]), np.log(a[mask]), 1)
    assert coeffs[0] == pytest.approx(2 / 3, abs=1e-3)


def test_eds_omega_k():
    _, _, _, Ok = eu.solve_friedmann(1.0, 0.0, 0.0)
    assert Ok == pytest.approx(0.0, abs=1e-12)


# ── Radiation-dominated (Om=0, Or=1, OL=0) ──────────────────

def test_radiation_age():
    t, a, adot, Ok = eu.solve_friedmann(0.0, 1.0, 0.0)
    t_now = age_of_universe(t, a)
    assert t_now == pytest.approx(0.5, abs=2e-3)


def test_radiation_power_law():
    t, a, adot, Ok = eu.solve_friedmann(0.0, 1.0, 0.0, t_max=4.0, n_pts=4000)
    mask = a > 0.01
    coeffs = np.polyfit(np.log(t[mask]), np.log(a[mask]), 1)
    assert coeffs[0] == pytest.approx(0.5, abs=2e-3)


# ── LCDM (Om=0.31, Or=0, OL=0.69) ──────────────────────────

def test_lcdm_age():
    t, a, adot, Ok = eu.solve_friedmann(0.31, 0.0, 0.69)
    t_now = age_of_universe(t, a)
    assert t_now == pytest.approx(0.955, abs=5e-3)


def test_lcdm_flat():
    _, _, _, Ok = eu.solve_friedmann(0.31, 0.0, 0.69)
    assert Ok == pytest.approx(0.0, abs=1e-12)


# ── Closed universe (Om=4, Or=0, OL=0) ──────────────────────

def test_closed_omega_k():
    _, _, _, Ok = eu.solve_friedmann(4.0, 0.0, 0.0)
    assert Ok == pytest.approx(-3.0, abs=1e-12)


def test_closed_recollapse():
    t, a, adot, Ok = eu.solve_friedmann(4.0, 0.0, 0.0)
    assert a[-1] < 0.01  # ended near crunch
    assert a.max() == pytest.approx(4 / 3, abs=2e-3)


def test_closed_symmetry():
    t, a, adot, Ok = eu.solve_friedmann(4.0, 0.0, 0.0)
    i_max = np.argmax(a)
    # Compare a(t) before and after peak, excluding endpoints near singularity
    n_half = min(i_max, len(t) - 1 - i_max)
    # Skip the first/last ~5% near the singularities where resolution differs
    skip = max(n_half // 20, 1)
    a_before = a[i_max - n_half + skip : i_max]
    a_after = a[i_max + 1 : i_max + 1 + n_half - skip][::-1]
    n = min(len(a_before), len(a_after))
    np.testing.assert_allclose(a_before[:n], a_after[:n], atol=5e-3, rtol=0)


# ── Open universe (Om=0.3, Or=0, OL=0) ──────────────────────

def test_open_omega_k():
    _, _, _, Ok = eu.solve_friedmann(0.3, 0.0, 0.0)
    assert Ok == pytest.approx(0.7, abs=1e-12)


def test_open_expands_forever():
    t, a, adot, Ok = eu.solve_friedmann(0.3, 0.0, 0.0, t_max=4.0)
    assert np.all(np.diff(a) > 0)  # monotonically increasing
    assert t[-1] == pytest.approx(4.0, abs=0.01)


# ── Milne / empty universe (Om=0, Or=0, OL=0) ──────────────

def test_milne_linear():
    t, a, adot, Ok = eu.solve_friedmann(0.0, 0.0, 0.0)
    assert Ok == pytest.approx(1.0, abs=1e-12)
    # Late-time linearity: a = t
    late = len(t) // 2
    coeffs = np.polyfit(t[late:], a[late:], 1)
    assert coeffs[0] == pytest.approx(1.0, abs=1e-3)  # slope = 1
    assert coeffs[1] == pytest.approx(0.0, abs=1e-3)  # intercept ~ 0


# ── Friedmann constraint ─────────────────────────────────────

@pytest.mark.parametrize("Om,Or,OL", [
    (1.0, 0.0, 0.0),    # EdS
    (0.0, 1.0, 0.0),    # Radiation
    (0.31, 0.0, 0.69),  # LCDM
    (0.3, 0.0, 0.0),    # Open
])
def test_friedmann_constraint(Om, Or, OL):
    t, a, adot, Ok = eu.solve_friedmann(Om, Or, OL)
    lhs = adot**2
    rhs = Or / a**2 + Om / a + Ok + OL * a**2
    # Skip first few points (numerical stiffness near a0)
    np.testing.assert_allclose(lhs[10:], rhs[10:], rtol=5e-2, atol=0)


# ── classify() ───────────────────────────────────────────────

def test_classify_open():
    assert eu.classify(0.7) == "Open"
    assert eu.classify(0.01) == "Open"
    assert eu.classify(100.0) == "Open"


def test_classify_closed():
    assert eu.classify(-3.0) == "Closed"
    assert eu.classify(-0.01) == "Closed"


def test_classify_flat():
    assert eu.classify(0.0) == "Flat"
    assert eu.classify(0.004) == "Flat"
    assert eu.classify(-0.004) == "Flat"


def test_classify_boundary():
    assert eu.classify(0.005) == "Flat"
    assert eu.classify(0.006) == "Open"
    assert eu.classify(-0.005) == "Flat"
    assert eu.classify(-0.006) == "Closed"


# ── Edge cases and return shape ──────────────────────────────

def test_degenerate_no_expansion():
    # OL=1.01 with Om=Or=0 gives E2 < 0 at a0, triggering degenerate branch
    t, a, adot, Ok = eu.solve_friedmann(0.0, 0.0, 1.01)
    assert len(t) == 2
    assert np.all(a == pytest.approx(1e-4))


def test_return_shapes():
    t, a, adot, Ok = eu.solve_friedmann(0.31, 0.0, 0.69)
    assert t.shape == a.shape == adot.shape
    assert isinstance(Ok, float)
    assert len(t) == 2000  # default n_pts


def test_custom_n_pts():
    t, a, adot, Ok = eu.solve_friedmann(1.0, 0.0, 0.0, n_pts=500)
    assert len(t) == 500


def test_initial_conditions():
    t, a, adot, Ok = eu.solve_friedmann(1.0, 0.0, 0.0)
    assert t[0] == 0.0
    assert a[0] == pytest.approx(1e-4, rel=0.01)
    assert adot[0] > 0
