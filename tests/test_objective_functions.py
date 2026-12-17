# Test suite for the objective functions in obj_funcs.py.
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xhydro.modelling.obj_funcs import _get_objfun_minimize_or_maximize, get_objective_function


# @pytest.fixture
def _q_series(values, start="1/1/2000", units="m3 s-1"):
    coords = pd.date_range(start, periods=len(values), freq="D")
    return xr.DataArray(
        values,
        coords=[coords],
        dims="time",
        name="q",
        attrs={
            "standard_name": "water_volume_transport_in_river_channel",
            "units": units,
        },
    )


@pytest.mark.parametrize(
    "obj_func",
    [
        "abs_bias",
        "abs_pbias",
        "abs_volume_error",
        "agreement_index",
        "bias",
        "correlation_coeff",
        "kge",
        "kge_mod",
        "mae",
        "mare",
        "mse",
        "nse",
        "pbias",
        "r2",
        "rmse",
        "rrmse",
        "rsr",
        "volume_error",
        "high_flow_rel_error",
        "kge_2021",
        "lce",
        "low_flow_rel_error",
        # "persistence_index",  # FIXME: Currently unsupported with non-timestamped data
        # "volumetric_efficiency"
    ],
)
def test_obj_funcs(obj_func):
    """Series of tests to test all objective functions with fast test data"""
    qobs = np.array([120, 130, 140, 150, 160, 170])
    qsim = np.array([120, 125, 145, 140, 140, 180])

    expected = {
        "bias": -3.3333333333333335,
        "abs_bias": 3.3333333333333335,
        "pbias": -2.2988505747126435,
        "abs_pbias": 2.2988505747126435,
        "volume_error": -0.022988505747126436,
        "abs_volume_error": 0.022988505747126436,
        "mae": 8.333333333333334,
        "mare": 0.05747126436781609,
        "mse": 108.33333333333333,
        "agreement_index": 0.9171974522292994,
        "correlation_coeff": 0.8599102447336393,
        "r2": 0.7394456289978675,
        "rmse": 10.408329997330663,
        "rrmse": 0.07178158618848733,
        "rsr": 0.6094494002200439,
        "kge": 0.8077187696552522,
        "kge_mod": 0.7888769531580001,
        "kge_2021": 0.72698198,
        "nse": 0.6285714285714286,
        "high_flow_rel_error": -0.01515152,
        "low_flow_rel_error": -0.02,
        "lce": 0.75839477,
        "persistence_index": -0.3,
        "volumetric_efficiency": 0.94252874,
    }

    objfun = get_objective_function(qobs, qsim, obj_func=obj_func)
    np.testing.assert_array_almost_equal(objfun, expected[obj_func], 8)


@pytest.mark.parametrize(
    "obj_func",
    [
        "abs_bias",
        "abs_pbias",
        "abs_volume_error",
        "agreement_index",
        "bias",
        "correlation_coeff",
        "kge",
        "kge_mod",
        "mae",
        "mare",
        "mse",
        "nse",
        "pbias",
        "r2",
        "rmse",
        "rrmse",
        "rsr",
        "volume_error",
        "high_flow_rel_error",
        "kge_2021",
        "lce",
        "low_flow_rel_error",
        # "persistence_index",  # FIXME: Currently unsupported with non-timestamped data
        # "volumetric_efficiency"
    ],
)
def test_obj_funcs_nan(obj_func):
    """Series of tests to test all objective functions with fast test data"""
    qobs = np.array([120, np.nan, 140, 150, 160, 17000])
    qsim = np.array([120, 12500, 145, 140, 140, np.nan])

    expected = {
        "bias": -6.25,
        "abs_bias": 6.25,
        "pbias": -4.38596491,
        "abs_pbias": 4.38596491,
        "volume_error": -0.04385965,
        "abs_volume_error": 0.04385965,
        "mae": 8.75,
        "mare": 0.06140351,
        "mse": 131.25,
        "agreement_index": 0.79411765,
        "correlation_coeff": 0.77020798,
        "r2": 0.59322034,
        "rmse": 11.45643924,
        "rrmse": 0.08039606,
        "rsr": 0.77459667,
        "kge": 0.5783295,
        "kge_mod": 0.6027613,
        "kge_2021": 0.4046398,
        "nse": 0.4,
        "high_flow_rel_error": -0.08598726,
        "low_flow_rel_error": 0,
        "lce": 0.46457139,
        "persistence_index": -0.3,
        "volumetric_efficiency": 0.94252874,
    }

    objfun = get_objective_function(qobs, qsim, obj_func=obj_func)
    np.testing.assert_array_almost_equal(objfun, expected[obj_func], 8)


def test_rel_error_zero():
    qobs = np.array([0, 0, 0, 0, 0, 0])
    qsim = np.array([120, 125, 145, 140, 140, 180])

    # Test that the objective function is calculated correctly
    objfun = get_objective_function(qobs, qsim, obj_func="low_flow_rel_error")
    np.testing.assert_array_equal(objfun, np.nan)


def test_objective_function_failure_data_length():
    """
    Test for the objective function calculation failure mode:
    qobs and qsim length are different
    """
    with pytest.raises(ValueError):
        get_objective_function(
            np.array([100, 110]),
            np.array([100, 110, 120]),
            obj_func="mae",
        )


def test_objective_function_failure_mask_length():
    """
    Test for the objective function calculation failure mode:
    qobs and mask length are different
    """
    with pytest.raises(ValueError):
        get_objective_function(
            np.array([100, 100, 100]),
            np.array([100, 110, 120]),
            obj_func="mae",
            mask=np.array([0, 1, 0, 0]),
        )


def test_objective_function_failure_unknown_objfun():
    """
    Test for the objective function calculation failure mode:
    Objective function is unknown
    """
    with pytest.raises(NotImplementedError):
        get_objective_function(
            np.array([100, 100, 100]),
            np.array([100, 110, 120]),
            obj_func="fake",
        )


def test_objective_function_failure_mask_contents():
    """
    Test for the objective function calculation failure mode:
    Mask contains other than 0 and 1
    """
    with pytest.raises(ValueError):
        get_objective_function(
            np.array([100, 100, 100]),
            np.array([100, 110, 120]),
            obj_func="mae",
            mask=np.array([0, 0.5, 1]),
        )


def test_maximizer_objfun_failure_modes_bias():
    """
    Test for maximize-minimize failure mode:
    Use of bias objfun which is unbounded
    """
    with pytest.raises(ValueError):
        _get_objfun_minimize_or_maximize(obj_func="bias")


def test_maximizer_objfun_failure_modes_pbias():
    """
    Test for maximize-minimize failure mode:
    Use of pbias objfun which is unbounded
    """
    with pytest.raises(ValueError):
        _get_objfun_minimize_or_maximize(obj_func="pbias")


def test_maximizer_objfun_failure_modes_volume_error():
    """
    Test for maximize-minimize failure mode:
    Use of volume_error objfun which is unbounded
    """
    with pytest.raises(ValueError):
        _get_objfun_minimize_or_maximize(obj_func="volume_error")


def test_maximizer_objfun_failure_modes_unknown_metric():
    """
    Test for maximize-minimize failure mode:
    Use of unknown objfun
    """
    with pytest.raises(NotImplementedError):
        _get_objfun_minimize_or_maximize(obj_func="unknown_of")
