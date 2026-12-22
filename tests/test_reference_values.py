import json
from pathlib import Path

import fronpy
import pytest


REFERENCE = json.loads(Path(__file__).with_name("reference_values.json").read_text(encoding="utf-8"))


def test_selected_paper_model_loglikelihoods():
    data = fronpy.dataset(REFERENCE["dataset"])
    for model, expected in REFERENCE["loglikelihoods"].items():
        fitted = fronpy.estimate(
            data,
            model=model,
            cost=REFERENCE["cost"],
            gradient=REFERENCE["gradient"],
            fit_sequence=REFERENCE["fit_sequence"],
        )
        assert fitted.success
        assert fitted.lnlikelihood == pytest.approx(expected, abs=5e-5)
