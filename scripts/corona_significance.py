#!/usr/bin/env python
"""Compare a galaxy's full and no-corona SED fits using AIC and BIC."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from galaxy_sed import (
    _make_galaxy,
    _make_likelihood,
    _output_dir,
    _save_sed_plot,
    fit_sed,
    load_config,
)
from bilby.core.prior import DeltaFunction, PriorDict, Uniform
from bilby.core.result import read_in_result
from smbh_corona.galaxy import Galaxy


def _fit_inputs(result, likelihood):
    free = list(result.search_parameter_keys)
    fixed = {}
    for name in likelihood.function_keys:
        prior = result.priors.get(name)
        if name in free:
            if not isinstance(prior, Uniform):
                raise ValueError(f"Expected a uniform prior for fitted parameter {name}.")
        elif isinstance(prior, DeltaFunction):
            fixed[name] = float(prior.peak)
        else:
            raise ValueError(f"No usable saved fixed value for {name}.")
    if set(free) - set(likelihood.function_keys):
        raise ValueError("The result contains free parameters not used by this likelihood.")
    if "log_likelihood" not in result.posterior:
        raise ValueError("The saved posterior is missing log_likelihood.")
    scores = result.posterior["log_likelihood"].to_numpy(dtype=float)
    finite_rows = np.flatnonzero(np.isfinite(scores))
    if not finite_rows.size:
        raise ValueError("The saved posterior has no finite likelihood evaluations.")
    # Saved scores identify candidates, but both models are scored with the
    # same current likelihood. Also check some rows across the chain.
    leaders = result.posterior["log_likelihood"].iloc[finite_rows].nlargest(32)
    leaders = result.posterior.loc[leaders.index]
    candidates = leaders.drop_duplicates(subset=free) if free else leaders.iloc[:1]
    best_log_likelihood = -np.inf
    best_parameters = None
    checked = set()
    mismatches = 0
    for index in [*candidates.index, *result.posterior.index[finite_rows[np.linspace(
        0, len(finite_rows) - 1, 4, dtype=int
    )]]]:
        if index in checked:
            continue
        checked.add(index)
        row = result.posterior.loc[index]
        parameters = {**fixed, **{name: float(row[name]) for name in free}}
        current_score = likelihood.log_likelihood(parameters)
        if not np.isclose(current_score, row["log_likelihood"], rtol=0, atol=1e-5):
            mismatches += 1
        if np.isfinite(current_score) and current_score > best_log_likelihood:
            best_log_likelihood = float(current_score)
            best_parameters = parameters
    if best_parameters is None:
        raise ValueError("No candidate from the saved posterior has a finite current likelihood.")
    return free, fixed, best_parameters, best_log_likelihood, {
        "rows_checked": len(checked), "score_mismatches": mismatches,
    }


def _score_fit(result, likelihood):
    free, fixed, best_parameters, sampled_log_likelihood, score_check = _fit_inputs(result, likelihood)
    best_log_likelihood = sampled_log_likelihood
    optimizer = {"success": True, "message": "No free parameters."}
    method = "fixed_parameters"
    if free:
        # Scale the coordinates to [0, 1] so the optimizer treats e.g. coronal
        # radius and log flux parameters on comparable numerical scales.
        bounds = np.array([(result.priors[p].minimum, result.priors[p].maximum) for p in free])
        lower = bounds[:, 0]
        width = bounds[:, 1] - lower
        if not np.all(np.isfinite(bounds)) or np.any(width <= 0):
            raise ValueError("Bounded optimization requires finite, nonempty parameter ranges.")
        start = (np.array([best_parameters[p] for p in free]) - lower) / width

        def unpack(point):
            return {**fixed, **dict(zip(free, (lower + width * point).tolist()))}

        def objective(point):
            value = likelihood.log_likelihood(unpack(point))
            return -value if np.isfinite(value) else np.inf

        optimum = minimize(objective, np.clip(start, 0, 1), method="Powell",
                           bounds=[(0, 1)] * len(free), options={"ftol": 1e-9, "xtol": 1e-6})
        optimizer = {"success": bool(optimum.success), "message": str(optimum.message)}
        method = "best_posterior_draw"
        if np.isfinite(optimum.fun) and -optimum.fun >= best_log_likelihood:
            best_parameters = unpack(optimum.x)
            best_log_likelihood = float(-optimum.fun)
            method = "bounded_optimization"

    counts = {
        "detections": len(likelihood.x),
        "upper_limits": len(likelihood.x_ul) if likelihood.x_ul is not None else 0,
        "lower_limits": len(likelihood.x_ll) if likelihood.x_ll is not None else 0,
    }
    n = sum(counts.values())
    if not n:
        raise ValueError("No observations are available for model comparison.")
    k = len(free)
    return {
        "fit_parameters": free,
        "n_parameters": k,
        "n_observations": n,
        "observation_counts": counts,
        "best_parameters": best_parameters,
        "sampled_log_likelihood_max": sampled_log_likelihood,
        "saved_score_check": score_check,
        "log_likelihood_max": best_log_likelihood,
        "maximum_method": method,
        "optimizer": optimizer,
        "aic": 2 * k - 2 * best_log_likelihood,
        "bic": float(k * np.log(n) - 2 * best_log_likelihood),
    }


def _conclusion(delta, middle_cutoff):
    magnitude = abs(delta)
    if magnitude < 2:
        return "Inconclusive"
    strength = "weak" if magnitude < middle_cutoff else "moderate" if magnitude < 10 else "strong"
    model = "full-corona model" if delta > 0 else "no-corona model"
    return f"{strength.capitalize()} preference for the {model}"


def compare_corona(galaxy_name, config, config_path):
    """Reuse or create the full fit, run the null fit, and save the comparison."""
    source_dir = _output_dir(galaxy_name, config).resolve()
    comparison_dir = source_dir / "corona_significance"
    null_dir = comparison_dir / "no_corona"
    if comparison_dir.is_symlink() or null_dir.is_symlink():
        raise ValueError("Comparison output directories must not be symbolic links.")
    report_path = comparison_dir / "comparison.json"
    full_path = source_dir / "fit_result.json"
    metadata_path = source_dir / "run_metadata.json"
    reused = full_path.is_file()
    if not reused:
        if full_path.exists() or (source_dir / "emcee_fit").exists() or metadata_path.exists():
            raise ValueError(f"Incomplete previous fit in {source_dir}; expected {full_path.name}.")
        if not config["model"].get("include_corona", True):
            raise ValueError("The full-fit configuration must have the corona enabled.")
        print("No previous run was found, fitting a coronal model first.", flush=True)
        fit_sed(galaxy_name, config, config_path, output_dir=source_dir)

    full_config = config
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if metadata["galaxy"] != galaxy_name:
            raise ValueError("The saved full fit belongs to a different source.")
        full_config = metadata["config"]
    if not full_config["model"].get("include_corona", True):
        raise ValueError("The saved fit has the corona disabled; a full-corona fit is required.")

    full_result = read_in_result(filename=str(full_path))
    full_galaxy = _make_galaxy(galaxy_name, full_config)
    full_likelihood = _make_likelihood(full_galaxy, full_config)
    full = _score_fit(full_result, full_likelihood)
    full["result_path"] = str(full_path)
    full["reused"] = reused

    null_config = deepcopy(full_config)
    null_config["model"]["include_corona"] = False
    null_free = [name for name in full["fit_parameters"] if name not in Galaxy.CORONA_ONLY_PARAMETERS]
    null_config["fit"]["parameters"] = null_free
    null_priors = PriorDict(dict(full_result.priors))
    for name in set(full["fit_parameters"]) - set(null_free):
        null_priors[name] = DeltaFunction(full_galaxy.seed_parameters[name], name=name)
    del full_result

    report_path.unlink(missing_ok=True)
    fit_sed(galaxy_name, null_config, config_path, output_dir=null_dir, priors=null_priors)
    null_path = null_dir / "fit_result.json"
    null_result = read_in_result(filename=str(null_path))
    null_galaxy = _make_galaxy(galaxy_name, null_config)
    null_likelihood = _make_likelihood(null_galaxy, null_config)
    null = _score_fit(null_result, null_likelihood)
    null["result_path"] = str(null_path)
    delta_aic = null["aic"] - full["aic"]
    delta_bic = null["bic"] - full["bic"]
    report = {
        "galaxy": galaxy_name,
        "delta_convention": "no_corona minus full_corona; positive favors the full-corona model",
        "full_corona": full,
        "no_corona": null,
        "delta_aic": delta_aic,
        "delta_bic": delta_bic,
        "aic_conclusion": _conclusion(delta_aic, 4),
        "bic_conclusion": _conclusion(delta_bic, 6),
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Delta AIC = {delta_aic:.3f}: {report['aic_conclusion']}")
    print(f"Delta BIC = {delta_bic:.3f}: {report['bic_conclusion']}")
    for label, score in (("Full-corona", full), ("No-corona", null)):
        if score["saved_score_check"]["score_mismatches"]:
            print(f"{label} saved scores differ from current evaluations; used current likelihoods.")
        if score["maximum_method"] == "best_posterior_draw" or not score["optimizer"]["success"]:
            print(f"{label} likelihood maximum is approximate; see optimizer details in the report.")
    print(f"Comparison saved to {report_path}")
    _save_sed_plot(null_galaxy, null_result, list(null_likelihood.function_keys), null_config,
                   null_dir / f"SED_{galaxy_name}.pdf")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("galaxy_name", help="Source name, e.g. ESO495")
    parser.add_argument("--output-root", type=Path, help="Override the configured outdir root")
    args = parser.parse_args()
    if Path(args.galaxy_name).name != args.galaxy_name or args.galaxy_name in {"", ".", ".."}:
        parser.error("Expected a source name, not a path.")
    try:
        config, config_path = load_config(args.galaxy_name)
        if args.output_root is not None:
            config["output"]["root"] = str(args.output_root)
        compare_corona(args.galaxy_name, config, config_path)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
