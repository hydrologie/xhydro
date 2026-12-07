import numpy as np
import pytest
import xarray as xr
from xclim.testing.helpers import test_timeseries as timeseries

import xhydro.frequency_analysis as xhfa
from xhydro.frequency_analysis.local import _get_plotting_positions, _prepare_plots


class TestFit:
    def test_fit(self):
        ds = timeseries(
            np.array([50, 65, 80, 95, 110, 125, 140, 155, 170, 185, 200]),
            variable="q",
            start="2001-01-01",
            freq="YS",
            as_dataset=True,
        )
        params = xhfa.local.fit(ds, distributions=["gumbel_r", "pearson3"])

        np.testing.assert_array_equal(params.dparams, ["skew", "loc", "scale"])
        np.testing.assert_array_equal(params.scipy_dist, ["gumbel_r", "pearson3"])
        assert params.q.attrs["scipy_dist"] == ["gumbel_r", "pearson3"]
        assert params.q.attrs["estimator"] == "Maximum likelihood"
        assert params.q.attrs["long_name"] == "Distribution parameters"
        assert params.q.attrs["description"] == "Parameters of the distributions"

        np.testing.assert_array_almost_equal(
            params.q,
            np.array(
                [
                    [np.nan, 1.01397803e02, 4.28189713e01],
                    [-2.25674044e-05, 1.25012261e02, 4.74238877e01],
                ]
            ),
        )

    def test_default(self):
        ds = timeseries(
            np.array([50, 65, 80, 95, 110, 125, 140, 155, 170, 185, 200]),
            variable="q",
            start="2001-01-01",
            freq="YS",
            as_dataset=True,
        )
        params = xhfa.local.fit(ds)
        np.testing.assert_array_equal(params.dparams, ["c", "skew", "loc", "scale"])
        np.testing.assert_array_equal(
            params.scipy_dist,
            ["genextreme", "pearson3", "gumbel_r", "expon"],
        )

    @pytest.mark.parametrize("miny", [10, 15])
    def test_min_years(self, miny):
        ds = timeseries(
            np.array([50, 65, 80, 95, 110, 125, 140, 155, 170, 185, 200]),
            variable="q",
            start="2001-01-01",
            freq="YS",
            as_dataset=True,
        )
        params = xhfa.local.fit(ds, distributions=["gumbel_r"], min_years=miny)
        if miny == 10:
            np.testing.assert_array_almost_equal(
                params.q,
                [[101.39780283, 42.81897125]],
            )
        elif miny == 15:
            np.testing.assert_array_almost_equal(
                params.q,
                [[np.nan, np.nan]],
            )

    @pytest.mark.parametrize(
        "periods",
        [
            None,
            ["1962", "2010"],
            ["2001", "2020"],
            [["2001", "2020"], ["2041", "2060"]],
        ],
    )
    def test_periods(self, periods):
        ds = timeseries(
            np.arange(1, 100) * 5 + 350,
            variable="q",
            start="2001-01-01",
            freq="YS",
            as_dataset=True,
        )

        min_years = 30 if periods == ["2001", "2020"] else None
        params = xhfa.local.fit(ds, distributions=["gumbel_r"], periods=periods, min_years=min_years)

        if periods is None:
            np.testing.assert_array_almost_equal(params.q.squeeze(), [528.9, 129.23], decimal=2)

        elif isinstance(periods[0], str):
            np.testing.assert_array_equal(params.horizon, [f"{periods[0]}-{periods[1]}"])
            results = {
                "1962": np.array([370.35, 12.96]),
                "2001": np.array([np.nan, np.nan]),
            }
            np.testing.assert_array_almost_equal(params.q.squeeze(), results[periods[0]], decimal=2)

        elif periods[0] == ["2001", "2020"]:
            np.testing.assert_array_equal(params.horizon, ["2001-2020", "2041-2060"])
            np.testing.assert_array_almost_equal(
                params.q.squeeze(),
                np.array([[388.15, 26.06], [588.15, 26.06]]),
                decimal=2,
            )


@pytest.mark.parametrize("mode", ["max", "min", "foo"])
def test_quantiles(mode):
    ds = timeseries(
        np.array([50, 65, 80, 95, 110, 125, 140, 155, 170, 185, 200]),
        variable="q",
        start="2001-01-01",
        freq="YS",
        as_dataset=True,
    )
    params = xhfa.local.fit(ds, distributions=["gumbel_r", "pearson3"])

    if mode == "foo":
        with pytest.raises(ValueError):
            xhfa.local.parametric_quantiles(params, [10, 20], mode=mode)
    else:
        rp = xhfa.local.parametric_quantiles(params, [10, 20], mode=mode)

        np.testing.assert_array_equal(rp.return_period, [10, 20])
        np.testing.assert_array_equal(rp.p_quantile, [0.1, 0.05] if mode == "min" else [0.9, 0.95])
        np.testing.assert_array_equal(rp.scipy_dist, ["gumbel_r", "pearson3"])
        assert rp.q.attrs["long_name"] == "Return period"
        assert rp.q.attrs["description"] == f"Return period ({mode}) estimated with statistic distributions"
        assert rp.q.attrs["cell_methods"] == "dparams: ppf"
        assert rp.q.attrs["mode"] == mode

        ans = np.array(
            [[197.75621673, 228.57850782], [185.78830382, 203.01731036]]
            if mode == "max"
            else [[65.68539153, 54.41731141], [64.23598869, 47.00660287]]
        )
        np.testing.assert_array_almost_equal(rp.q, ans)


def test_criteria():
    ds = timeseries(
        np.array([50, 65, 80, 95, 110, 125, 140, 155, 170, 185, 200]),
        variable="q",
        start="2001-01-01",
        freq="YS",
        as_dataset=True,
    )
    params = xhfa.local.fit(ds, distributions=["gumbel_r", "pearson3"])
    crit = xhfa.local.criteria(ds, params)
    crit_with_otherdim = xhfa.local.criteria(ds.expand_dims("otherdim"), params.expand_dims("otherdim"))
    np.testing.assert_array_almost_equal(crit.q, crit_with_otherdim.q.squeeze("otherdim"))

    np.testing.assert_array_equal(crit.scipy_dist, ["gumbel_r", "pearson3"])
    np.testing.assert_array_equal(crit.criterion, ["aic", "bic", "aicc"])
    assert crit.q.attrs["long_name"] == "Information criteria"
    assert crit.q.attrs["description"] == "Information criteria for the distribution parameters."
    assert crit.q.attrs["scipy_dist"] == ["gumbel_r", "pearson3"]
    assert all(attr not in crit.q.attrs for attr in ["estimator", "method", "min_years"])

    np.testing.assert_array_almost_equal(
        crit.q,
        np.array(
            [
                [120.780183, 121.575974, 122.280183],
                [122.121409, 123.315095, 125.549981],
            ]
        ),
    )


class TestGetPlottingPositions:
    def test_default(self):
        data = timeseries(
            np.array([50, 65, 80, 95]),
            variable="q",
            start="2001-01-01",
            freq="YS",
            as_dataset=True,
        )
        expected = np.array([1.16666667, 1.61538462, 2.625, 7.0])
        result = _get_plotting_positions(data)
        np.testing.assert_array_almost_equal(result.q_pp, expected)
        np.testing.assert_array_almost_equal(result.q, data.q)

        data_2d = xr.concat([data, data], dim="id")
        result = _get_plotting_positions(data_2d)
        np.testing.assert_array_almost_equal(result.q_pp, [expected, expected])
        np.testing.assert_array_equal(result.q, data_2d.q)

    def test_nan(self):
        data = timeseries(
            np.array([50, np.nan, 80, 95]),
            variable="q",
            start="2001-01-01",
            freq="YS",
            as_dataset=True,
        )
        expected = np.array([1.23076923, np.nan, 2.0, 5.33333333])
        result = _get_plotting_positions(data)
        np.testing.assert_array_almost_equal(result.q_pp, expected)
        np.testing.assert_array_almost_equal(result.q, data.q)

        data_2d = xr.concat([data, data], dim="id")
        result = _get_plotting_positions(data_2d)
        np.testing.assert_array_almost_equal(result.q_pp, [expected, expected])
        np.testing.assert_array_equal(result.q, data_2d.q)

    def test_return_period(self):
        data = timeseries(
            np.array([50, 65, 80, 95]),
            variable="q",
            start="2001-01-01",
            freq="YS",
            as_dataset=True,
        )
        expected = np.array([0.14285714, 0.38095238, 0.61904762, 0.85714286])
        result = _get_plotting_positions(data, return_period=False)
        np.testing.assert_array_almost_equal(result.q_pp, expected)
        np.testing.assert_array_almost_equal(result.q, data.q)

        data_2d = xr.concat([data, data], dim="id")
        result = _get_plotting_positions(data_2d, return_period=False)
        np.testing.assert_array_almost_equal(result.q_pp, [expected, expected])
        np.testing.assert_array_equal(result.q, data_2d.q)

    def test_alpha_beta(self):
        data = timeseries(
            np.array([50, 65, 80, 95]),
            variable="q",
            start="2001-01-01",
            freq="YS",
            as_dataset=True,
        )
        expected = np.array([1.25, 1.66666667, 2.5, 5.0])
        result = _get_plotting_positions(data, alpha=0, beta=0)
        np.testing.assert_array_almost_equal(result.q_pp, expected)
        np.testing.assert_array_almost_equal(result.q, data.q)

        data_2d = xr.concat([data, data], dim="id")
        result = _get_plotting_positions(data_2d, alpha=0, beta=0)
        np.testing.assert_array_almost_equal(result.q_pp, [expected, expected])
        np.testing.assert_array_equal(result.q, data_2d.q)

    @pytest.mark.parametrize("dims", [("time", "x", "y"), ("x", "time", "y", "z")], ids=["3d", "4d"])
    def test_multidimensional(self, dims):
        # Each series along 'time' must be ranked independently, whatever the number of other dimensions (GH issue #402).
        sizes = {"time": 10, "x": 2, "y": 3, "z": 2}
        q = xr.DataArray(
            np.random.default_rng(42).random([sizes[d] for d in dims]),
            dims=dims,
            coords={"time": xr.date_range("2001-01-01", periods=sizes["time"], freq="YS")},
        )
        # Series with different NaN patterns, including an all-NaN series
        q[{"time": 0, "x": 0, "y": 0}] = np.nan
        q[{"time": slice(3, 6), "x": 1, "y": 1}] = np.nan
        q[{"x": 1, "y": 2}] = np.nan
        data = q.to_dataset(name="q")

        result = _get_plotting_positions(data)
        other_dims = [d for d in dims if d != "time"]
        for point in np.ndindex(*[sizes[d] for d in other_dims]):
            loc = dict(zip(other_dims, point, strict=True))
            expected = _get_plotting_positions(data.isel(loc))
            np.testing.assert_array_almost_equal(result.q_pp.isel(loc), expected.q_pp)
        np.testing.assert_array_equal(result.q, data.q)


class TestPreparePlots:
    ds = timeseries(
        np.array([50, 65, 80, 95, 110, 125, 140, 155, 170, 185, 200]),
        variable="q",
        start="2001-01-01",
        freq="YS",
        as_dataset=True,
    )
    params = xhfa.local.fit(ds, distributions=["gumbel_r", "pearson3"])

    def test_prepare_plots_default(self):
        result = _prepare_plots(self.params)
        assert result.q.shape == (2, 100)
        assert result.return_period.min() == 1
        assert result.return_period.max() == 10000
        expected = np.array(
            [
                [-np.inf, 63.53899244, 76.87079819, 86.6101638, 94.7189071],
                [-np.inf, 61.08708903, 79.72126025, 92.05411647, 101.59650405],
            ]
        )
        np.testing.assert_array_almost_equal(result.q.head(), expected)

    def test_prepare_plots_linear(self):
        result = _prepare_plots(self.params, log=False)

        expected = np.array(
            [
                [-np.inf, 299.22362135, 328.79813435, 346.12452498, 358.42515317],
                [-np.inf, 235.6878466, 247.41104463, 253.8825982, 258.32114457],
            ]
        )
        np.testing.assert_array_almost_equal(result.q.head(), expected)

    def test_prepare_plots_range(self):
        result = _prepare_plots(self.params, xmin=5, xmax=500)
        assert result.return_period.min() == pytest.approx(5)
        assert result.return_period.max() == pytest.approx(500)

    def test_prepare_plots_npoints(self):
        result = _prepare_plots(self.params, npoints=50).load()
        assert result.q.shape == (2, 50)
