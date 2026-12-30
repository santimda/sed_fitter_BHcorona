import json
from pathlib import Path
import sys

import numpy as np
import pytest

from fit_mock_galaxy import MOCK_FREQUENCIES_GHZ
import smbh_corona.galaxy as galaxy_module

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corona_significance as significance
from galaxy_sed import _make_galaxy, fit_sed
from smbh_corona.plot_utils import nice_fonts


@pytest.mark.parametrize("inject_corona", [True, False], ids=["strong_corona", "no_corona"])
def test_corona_comparison(tmp_path, monkeypatch, capsys, inject_corona):
    source = "test_galaxy"
    monkeypatch.setattr(galaxy_module, "FLUX_PATH", tmp_path)
    monkeypatch.setitem(nice_fonts, "text.usetex", False)
    config_path = ROOT / "data/configs/default_config.json"
    config = json.loads(config_path.read_text())
    config["data"].update(min_ang_scale_arcsec=0.01, max_ang_scale_arcsec=1.1)
    config["fit"].update(nsteps=400, nwalkers=24)
    config["plot"].update(posterior_samples=10)
    config["output"]["root"] = str(tmp_path / "outdir")

    frequencies = MOCK_FREQUENCIES_GHZ
    ones = np.ones_like(frequencies)
    flux_file = tmp_path / f"{source}_flux.dat"
    fmt = ["%.16g"] * 5 + ["%d"]
    np.savetxt(flux_file, np.column_stack((frequencies, ones, ones, ones, ones, 0 * ones)), fmt=fmt)
    truth = _make_galaxy(source, config)
    truth.include_corona = inject_corona
    flux = truth.calculate_model(frequencies * 1e9)
    np.savetxt(flux_file, np.column_stack((frequencies, flux, 0.03 * flux, ones, ones, 0 * ones)), fmt=fmt)

    source_dir = Path(config["output"]["root"]) / source
    full_path = source_dir / "fit_result.json"
    if inject_corona:
        fit_sed(source, config, config_path)
        original_artifacts = {p: p.stat().st_mtime_ns for p in source_dir.rglob("*") if p.is_file()}

        def verify_only_null_is_fitted(*args, **kwargs):
            assert args[1]["model"]["include_corona"] is False
            return fit_sed(*args, **kwargs)

        monkeypatch.setattr(significance, "fit_sed", verify_only_null_is_fitted)

    report = significance.compare_corona(source, config, config_path)
    assert full_path.is_file()
    comparison_dir = source_dir / "corona_significance"
    assert json.loads((comparison_dir / "comparison.json").read_text()) == report
    null_dir = comparison_dir / "no_corona"
    assert (null_dir / "fit_result.json").is_file()
    assert (null_dir / f"SED_{source}.pdf").is_file()
    derived = json.loads((null_dir / "derived_summary.json").read_text())
    assert derived["emission"]["total"]["L100"] is not None
    assert derived["emission"]["corona_only"] is None and derived["corona"] is None
    assert report["full_corona"]["reused"] is inject_corona
    assert report["full_corona"]["n_observations"] == report["no_corona"]["n_observations"] == len(frequencies)
    assert set(report["no_corona"]["fit_parameters"]) == {"sy_scale", "ff_scale", "RJ_scale", "alpha_sy"}
    for model in (report["full_corona"], report["no_corona"]):
        assert model["log_likelihood_max"] >= model["sampled_log_likelihood_max"]

    if inject_corona:
        assert report["delta_aic"] >= 10 and report["delta_bic"] >= 10
        assert "Strong preference for the full-corona model" == report["aic_conclusion"] == report["bic_conclusion"]
        assert all(p.stat().st_mtime_ns == mtime for p, mtime in original_artifacts.items())
    else:
        assert "No previous run was found" in capsys.readouterr().out
        assert report["delta_aic"] < 2 and report["delta_bic"] < 2
