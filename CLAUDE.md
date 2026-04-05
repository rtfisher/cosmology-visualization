# Cosmology Visualizations

## Running

All scripts require the `npscipy` conda environment:

```bash
conda run -n npscipy python expansion_universe.py
```

## Testing

```bash
conda run -n npscipy pytest test_friedmann_physics.py test_visualization.py -v
```

- `test_friedmann_physics.py` — 25 tests: analytic solutions (EdS, radiation, LCDM, open, closed, Milne), Friedmann constraint, classify(), edge cases
- `test_visualization.py` — 25 tests: figure structure, sliders, buttons, galaxy grid geometry, animation frames

CI runs via `.github/workflows/ci.yml` on push/PR.

## Project structure

- `expansion_universe.py` — Interactive Friedmann equation visualization
- `test_friedmann_physics.py` — Physics correctness tests
- `test_visualization.py` — Visualization/GUI tests
- `.github/workflows/ci.yml` — GitHub Actions CI workflow

## Dependencies

- numpy, scipy, matplotlib (provided by `npscipy` conda environment)
- pytest, pytest-cov (for testing)

## Notes

- `matplotlib.widgets.Slider` and `Button` are used for interactive controls
- `scipy.integrate.solve_ivp` solves the Friedmann equation as a 2nd-order ODE
- Tests use `matplotlib.use('Agg')` for headless operation
- Avoid `ax.axvline(..., transform=ax.transAxes)` — use data coordinates instead (incompatible with installed matplotlib version)
