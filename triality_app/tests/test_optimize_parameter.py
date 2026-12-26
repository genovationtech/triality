"""Optimizer scoring and prompt ranges."""

import pytest
from starlette.staticfiles import StaticFiles


@pytest.fixture(scope="module")
def app():
    # The built frontend is not needed here, so do not insist on it
    original = StaticFiles.__init__
    StaticFiles.__init__ = lambda self, **kw: original(self, **{**kw, "check_dir": False})
    try:
        import triality_app.main as main
    finally:
        StaticFiles.__init__ = original
    return main


CAVITY = {
    "solver": {"nx": 12, "ny": 12, "nu": 0.01, "U_lid": 1.0},
    "solve": {"t_end": 0.05, "dt": 0.001, "max_steps": 50, "pressure_iters": 20},
}


def test_velocity_objective_responds_to_viscosity(app):
    result = app.tool_optimize_parameter("navier_stokes", CAVITY, "solver.nu", [0.005, 0.05], "velocity", n_evals=3)
    assert result["objective_field"] == "mean_velocity"
    assert len({e["metric"] for e in result["evaluations"]}) > 1
    assert not result["flat_objective"]


def test_flat_objective_is_not_reported_as_an_optimum(app):
    result = app.tool_optimize_parameter("navier_stokes", CAVITY, "solver.nu", [0.005, 0.05], "velocity_x", n_evals=2)
    assert result["flat_objective"]
    text = app._build_programmatic_insights([{**result, "_tool_name": "optimize_parameter"}])
    assert "NO OPTIMUM FOUND" in text


def test_between_range_is_read_from_the_prompt(app):
    prompt = "find the kinematic viscosity between 0.005 and 0.05 that maximizes velocity"
    assert app._detect_sweep_params(prompt, "navier_stokes", {})[:3] == ("solver.nu", 0.005, 0.05)
    prompt = "sweep viscosity from 0.005 to 0.05."
    assert app._detect_sweep_params(prompt, "navier_stokes", {})[:3] == ("solver.nu", 0.005, 0.05)
