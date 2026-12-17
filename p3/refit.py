"""CPU cold start from model priors. Smoke tests use two panel-training people."""
import contextlib
import io
import sys
import tempfile
from pathlib import Path
import numpy as np
from .cohort import ROOT, episodes, load, check_files
from .splits import panel

sys.path.insert(0, str(ROOT / "reference"))
import torch
from engine import DT, REFERENCE, fit
from r5_model import P4C
from r11_model import P40, P4D


def neutral_state(problem):
    """No historical fit is required. Construct only the initializer's tensor keys."""
    return {
        'means.global': torch.tensor(REFERENCE, dtype=DT),
        'means.log_relative': torch.tensor(np.log(.1), dtype=DT),
        'means.log_intercept_scale': torch.full((2, 6), np.log(.3), dtype=DT),
        'means.user': torch.zeros((problem.U, 6), dtype=DT),
        'means.task': torch.zeros((problem.T, 6), dtype=DT),
    }


def smoke():
    import nuts_bridge, nuts_chain_adapt, correlated, two_state_simulator
    check_files()
    data = load()
    rows = episodes(data, panel(data)[0][:2])
    for model in (P40, P4D, P4C):
        problem = model(rows)
        state = neutral_state(problem)
        value, grad = problem.objective(problem.initial(state))
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise ValueError(model.__name__ + " failed initial gradient check")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for steps in (1, 2):
                result = fit(problem, state, Path(tmp), start=40, steps=steps,
                             prefit_steps=2, curvature=False, prefit_mode='fixed_scales')
                assert result['steps'] == steps and np.isfinite(result['negative_elbo'])
                with np.load(Path(tmp) / 'posterior.npz', allow_pickle=False) as saved:
                    assert saved['draws'].shape == (1024, problem.dim)
                    assert np.isfinite(saved['draws']).all()
        print("PASS", model.__name__, "cold start, gradient, VI step, checkpoint resume and posterior readback")
    print("CPU smoke only. No scientific estimates or held-out scores.")


if __name__ == '__main__':
    smoke()
