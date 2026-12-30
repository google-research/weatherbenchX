# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for Wrappers."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from weatherbenchX import aggregation
from weatherbenchX import test_utils
from weatherbenchX.metrics import deterministic
from weatherbenchX.metrics import wrappers
import xarray as xr


class ContinuousToBinaryTest(parameterized.TestCase):

  def test_constant_threshold(self):
    target = test_utils.mock_target_data(random=True)
    ctb = wrappers.ContinuousToBinary(
        which='both',
        threshold_value=0.5,
        threshold_dim='threshold',
        unique_name_suffix='test',
    )

    x = target.geopotential
    y = ctb.transform_fn(x)
    xr.testing.assert_equal(
        y.threshold,
        xr.DataArray(
            0.5,
            dims=['threshold'],
            coords={'threshold': [0.5]},
        ),
    )
    xr.testing.assert_equal(y.sel(threshold=0.5, drop=True), x > 0.5)

  def test_iterable_threshold(self):
    target = test_utils.mock_target_data(random=True)
    threshold_value = [0.2, 0.7]
    ctb = wrappers.ContinuousToBinary(
        which='both', threshold_value=threshold_value, threshold_dim='threshold'
    )

    x = target.geopotential
    y = ctb.transform_fn(x)
    xr.testing.assert_equal(
        y.threshold,
        xr.DataArray(
            threshold_value,
            dims=['threshold'],
            coords={'threshold': threshold_value},
        ),
    )

    for thresh in threshold_value:
      expected = x > thresh
      xr.testing.assert_equal(y.sel(threshold=thresh, drop=True), expected)

  def test_data_array_threshold(self):
    target = test_utils.mock_target_data(random=True)
    threshold_percentiles = [0.25, 0.75]
    threshold_dataarray = target.geopotential.quantile(
        threshold_percentiles, dim='time'
    )
    threshold_dataarray = threshold_dataarray.rename({'quantile': 'threshold'})
    ctb = wrappers.ContinuousToBinary(
        which='both',
        threshold_value=threshold_dataarray,
        threshold_dim='threshold',
        unique_name_suffix='test',
    )

    x = target.geopotential
    y = ctb.transform_fn(x)
    xr.testing.assert_equal(
        y.threshold,
        threshold_dataarray.threshold,
    )
    for thresh in threshold_percentiles:
      expected = x > threshold_dataarray.sel(threshold=thresh)
      xr.testing.assert_equal(
          y.sel(threshold=thresh),
          expected,
      )

  def test_dataset_threshold(self):
    target = test_utils.mock_target_data(random=True)
    threshold_percentiles = [0.25, 0.75]
    threshold_dataset = target.quantile(threshold_percentiles, dim='time')
    threshold_dataset = threshold_dataset.rename({'quantile': 'threshold'})

    ctb = wrappers.ContinuousToBinary(
        which='both',
        threshold_value=threshold_dataset,
        threshold_dim='threshold',
        unique_name_suffix='test',
    )

    for var in ['geopotential', '2m_temperature']:
      x = target[var]
      y = ctb.transform_fn(x)
      xr.testing.assert_equal(
          y.threshold,
          threshold_dataset.threshold,
      )
      for thresh in threshold_percentiles:
        expected = x > threshold_dataset[var].sel(threshold=thresh)
        xr.testing.assert_equal(
            y.sel(threshold=thresh),
            expected,
        )

  def test_sel_coords_and_nan_threshold(self):
    x = xr.DataArray(
        np.array([1.5, 25.0, np.nan], dtype=np.float32),
        dims=['index'],
        coords={
            'index': [0, 1, 2],
            'station': ('index', ['s0', 's1', 's0']),
            'longitude': ('index', [355.0, 5.0, 355.0]),
        },
    )
    thresholds = xr.DataArray(
        np.array([[1.0, 2.0], [10.0, np.nan]], dtype=np.float32),
        dims=['station', 'quantile'],
        coords={
            'station': ['s0', 's1'],
            'quantile': [0.5, 0.9],
            # Non-dimension coord with conflicting value (-5.0 vs 355.0) should
            # be dropped when indexing via sel_coords.
            'longitude': ('station', [-5.0, 5.0]),
        },
    )
    ctb = wrappers.ContinuousToBinary(
        which='both',
        threshold_value=thresholds,
        threshold_dim='quantile',
        unique_name_suffix='station_quantiles',
        sel_coords=['station'],
    )
    y = ctb.transform_fn(x)
    self.assertEqual(y.dims, ('index', 'quantile'))
    expected = np.array(
        [
            [1.0, 0.0],
            [1.0, np.nan],
            [np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(y.values, expected, equal_nan=True)

  def test_include_equal(self):
    x = xr.DataArray(
        np.array([0.1, 0.5, 1.0, np.nan], dtype=np.float32),
        dims=['index'],
    )
    thresholds = [0.5, 1.0]
    ctb_strict = wrappers.ContinuousToBinary(
        which='both',
        threshold_value=thresholds,
        threshold_dim='threshold',
        include_equal=False,
    )
    ctb_inclusive = wrappers.ContinuousToBinary(
        which='both',
        threshold_value=thresholds,
        threshold_dim='threshold',
        include_equal=True,
    )
    self.assertEqual(ctb_strict.unique_name_suffix, 'threshold=0.5,1.0')
    self.assertEqual(ctb_inclusive.unique_name_suffix, 'threshold>=0.5,1.0')

    y_strict = ctb_strict.transform_fn(x)
    y_inclusive = ctb_inclusive.transform_fn(x)
    np.testing.assert_allclose(
        y_strict.values,
        np.array(
            [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [np.nan, np.nan]],
            dtype=np.float32,
        ),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        y_inclusive.values,
        np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [np.nan, np.nan]],
            dtype=np.float32,
        ),
        equal_nan=True,
    )


class EnsembleMeanTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(skipna=True),
      dict(skipna=False),
  )
  def test_mean_over_realization_dim(self, skipna):
    forecast = test_utils.mock_target_data(random=True, ensemble_size=3)

    # Set one single realization to nan
    forecast = xr.where(
        forecast.level == forecast.realization[0],
        np.nan,
        forecast,
    )
    em = wrappers.EnsembleMean(
        which='both', ensemble_dim='realization', skipna=skipna
    )

    x = forecast.geopotential
    y = em.transform_fn(x)

    xr.testing.assert_equal(x.mean('realization', skipna=skipna), y)


class EnsembleMeanMaskTest(parameterized.TestCase):
  """Averaging must not discard masks used for weighted aggregation."""

  @parameterized.parameters(
      dict(
          skipna=True,
          expected_mask=[True, True, False],
          expected_mean=[2.0, 5.0, np.nan],
      ),
      dict(
          skipna=False,
          expected_mask=[True, False, False],
          expected_mean=[2.0, np.nan, np.nan],
      ),
  )
  def test_mean_preserves_reduced_nan_mask(
      self, skipna, expected_mask, expected_mean
  ):
    values = xr.DataArray(
        [[1.0, np.nan, np.nan], [3.0, 5.0, np.nan]],
        dims=('number', 'station'),
        coords={'number': [0, 1], 'station': ['a', 'b', 'c']},
    )
    values.coords['mask'] = ~values.isnull()

    result = wrappers.EnsembleMean(
        which='predictions', skipna=skipna
    ).transform_fn(values)

    self.assertEqual(result.dims, ('station',))
    self.assertIn('mask', result.coords)
    np.testing.assert_array_equal(result['mask'].values, expected_mask)
    np.testing.assert_allclose(result.values, expected_mean, equal_nan=True)

  @parameterized.parameters(
      dict(skipna=True, expected=[True, True]),
      dict(skipna=False, expected=[False, False]),
  )
  def test_explicit_mask_uses_any_or_all(self, skipna, expected):
    values = xr.DataArray(
        [[1.0, 3.0], [2.0, 4.0]],
        dims=('number', 'station'),
    )
    # Masks may also encode reasons for invalidity other than NaN values.
    values.coords['mask'] = (
        ('number', 'station'),
        [[True, False], [False, True]],
    )
    result = wrappers.EnsembleMean(
        which='predictions', skipna=skipna
    ).transform_fn(values)
    np.testing.assert_array_equal(result['mask'].values, expected)
    np.testing.assert_allclose(result.values, [1.5, 3.5])

  def test_mask_survives_into_masked_aggregation(self):
    values = xr.DataArray(
        [[1.0, np.nan, np.nan], [3.0, 5.0, np.nan]],
        dims=('number', 'station'),
    )
    values.coords['mask'] = ~values.isnull()

    result = wrappers.EnsembleMean(
        which='predictions', skipna=True
    ).transform_fn(values)
    reduced = aggregation.Aggregator(
        reduce_dims=('station',), masked=True
    ).aggregate_stat_var(result)

    self.assertIsNotNone(reduced)
    np.testing.assert_allclose(reduced.sum_weighted_statistics, 7.0)
    np.testing.assert_allclose(reduced.sum_weights, 2.0)
    np.testing.assert_allclose(reduced.mean_statistics(), 3.5)

  def test_xarray_default_skipna_uses_any_for_float_masks(self):
    values = xr.DataArray(
        [[np.nan, 1.0], [3.0, 5.0]],
        dims=('number', 'station'),
    )
    values.coords['mask'] = ~values.isnull()
    result = wrappers.EnsembleMean(
        which='predictions', skipna=None
    ).transform_fn(values)
    np.testing.assert_array_equal(result['mask'].values, [True, True])
    np.testing.assert_allclose(result.values, [3.0, 3.0])

  def test_mask_without_ensemble_axis_is_retained(self):
    values = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=('number', 'station'),
        coords={'mask': ('station', [False, True])},
    )
    result = wrappers.EnsembleMean(which='predictions').transform_fn(values)
    np.testing.assert_array_equal(result['mask'].values, [False, True])
    np.testing.assert_allclose(result.values, [2.0, 3.0])

  def test_default_without_mask_preserves_xarray_behavior(self):
    values = xr.DataArray(
        [[1.0, np.nan], [3.0, 5.0]],
        dims=('number', 'station'),
    )
    result = wrappers.EnsembleMean(
        which='predictions', skipna=True
    ).transform_fn(values)
    xr.testing.assert_equal(result, values.mean('number', skipna=True))

  def test_named_ensemble_axis_is_supported(self):
    values = xr.DataArray(
        [[1.0, np.nan], [3.0, 4.0]],
        dims=('realization', 'station'),
    )
    values.coords['mask'] = ~values.isnull()
    result = wrappers.EnsembleMean(
        which='predictions', ensemble_dim='realization', skipna=False
    ).transform_fn(values)
    np.testing.assert_array_equal(result['mask'].values, [True, False])

  def test_missing_ensemble_axis_returns_same_input(self):
    values = xr.DataArray(
        [1.0, np.nan],
        dims=('station',),
        coords={'mask': ('station', [True, False])},
    )
    result = wrappers.EnsembleMean(
        which='predictions',
        skip_if_ensemble_dim_missing=True,
    ).transform_fn(values)
    self.assertIs(result, values)


class EnsembleMedianTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(skipna=True),
      dict(skipna=False),
  )
  def test_median_over_realization_dim(self, skipna):
    forecast = test_utils.mock_target_data(random=True, ensemble_size=3)

    # Set one single realization to nan
    forecast = xr.where(
        forecast.level == forecast.realization[0],
        np.nan,
        forecast,
    )
    em = wrappers.EnsembleMedian(
        which='both', ensemble_dim='realization', skipna=skipna
    )

    x = forecast.geopotential
    y = em.transform_fn(x)

    xr.testing.assert_equal(x.median('realization', skipna=skipna), y)


class EnsembleQuantilesTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(skipna=True, quantiles=0.5),
      dict(skipna=False, quantiles=0.5),
      dict(skipna=True, quantiles=[0.1, 0.5, 0.9]),
      dict(skipna=False, quantiles=[0.1, 0.5, 0.9]),
  )
  def test_quantiles_over_realization_dim(self, skipna, quantiles):
    forecast = test_utils.mock_target_data(random=True, ensemble_size=3)
    # Slice to a very small size, as numpy.nanquantile can be extremely slow
    # when applied over many dimensions.
    forecast = forecast.isel(
        latitude=slice(0, 2), longitude=slice(0, 2), level=0
    )

    # Set one single realization to nan
    forecast = xr.where(
        forecast.latitude == forecast.latitude[0],
        np.nan,
        forecast,
    )
    eq = wrappers.EnsembleQuantiles(
        which='both',
        quantiles=quantiles,
        quantile_dim='my_quantile',
        ensemble_dim='realization',
        skipna=skipna,
    )

    x = forecast.geopotential
    y = eq.transform_fn(x)

    expected_quantiles = (
        quantiles if isinstance(quantiles, (list, tuple)) else [quantiles]
    )
    expected = x.quantile(
        expected_quantiles, dim='realization', skipna=skipna
    ).rename({'quantile': 'my_quantile'})
    xr.testing.assert_equal(expected, y)


class WeibullEnsembleToProbabilisticTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(skipna=True),
      dict(skipna=False),
  )
  def test_mean_over_realization_dim(self, skipna):
    forecast = test_utils.mock_target_data(random=True, ensemble_size=3)

    # Set one single realization to nan
    forecast = xr.where(
        forecast.level == forecast.realization[0],
        np.nan,
        forecast,
    )
    ctb = wrappers.ContinuousToBinary(
        which='both', threshold_value=0.5, threshold_dim='threshold'
    )

    em = wrappers.WeibullEnsembleToProbabilistic(
        which='predictions', ensemble_dim='realization'
    )

    x = forecast.geopotential
    binary_y = ctb.transform_fn(x)
    y = em.transform_fn(binary_y)
    ensemble_members = x.sizes['realization']
    xr.testing.assert_equal(
        (x > 0.5).sum('realization', skipna=skipna) / (ensemble_members + 1),
        y.sel(threshold=0.5, drop=True),
    )


class InlineTest(parameterized.TestCase):

  def test_negation(self):
    x = test_utils.mock_target_data(random=True).geopotential
    y = wrappers.Inline('both', lambda da: -da, 'negate_both').transform_fn(x)
    xr.testing.assert_equal(y, -x)


class ReLUTest(parameterized.TestCase):

  def test_on_data(self):
    target = test_utils.mock_target_data(random=True)
    relu = wrappers.ReLU(which='both')

    x = target.geopotential
    y = relu.transform_fn(x)
    expected = xr.where(x > 0, x, 0)
    xr.testing.assert_equal(y, expected)


class ShiftAlongNewDimTest(parameterized.TestCase):

  def test_constant_shift(self):
    target = test_utils.mock_target_data(random=True)
    shift = wrappers.ShiftAlongNewDim(
        which='both',
        shift_value=0.5,
        shift_dim='threshold',
        unique_name_suffix='shift_along_threshold_0.5',
    )

    x = target.geopotential
    y = shift.transform_fn(x)
    expected = (x + 0.5).expand_dims(threshold=[0.5]).transpose(*y.dims)
    xr.testing.assert_equal(y, expected)

  def test_iterable_shift(self):
    target = test_utils.mock_target_data(random=True)
    shift_value = [0.2, 0.7]
    shift = wrappers.ShiftAlongNewDim(
        which='both',
        shift_value=shift_value,
        shift_dim='threshold',
        unique_name_suffix='shift_along_threshold_[0.2,0.7]',
    )

    x = target.geopotential
    y = shift.transform_fn(x)
    xr.testing.assert_equal(
        y.threshold,
        xr.DataArray(
            shift_value,
            dims=['threshold'],
            coords={'threshold': shift_value},
        ),
    )

    for thresh in shift_value:
      expected = (x + thresh).expand_dims(threshold=[thresh]).transpose(*y.dims)
      xr.testing.assert_equal(y.sel(threshold=[thresh]), expected)

  def test_dataset_shift(self):
    target = test_utils.mock_target_data(random=True)

    quantiles = [0.25, 0.75]
    shift_value = target.quantile(q=quantiles, dim='time')

    shift = wrappers.ShiftAlongNewDim(
        which='both',
        shift_value=shift_value,
        shift_dim='quantile',
        unique_name_suffix='shift_along_quantile_[0.25, 0.75]',
    )

    x = target.geopotential
    y = shift.transform_fn(x)

    for q in quantiles:
      thresh = shift_value.geopotential.sel(quantile=[q])
      expected = x + thresh
      xr.testing.assert_equal(y.sel(quantile=[q]), expected)


class ContinuousToBinsTest(parameterized.TestCase):

  def test_iterable_threshold(self):
    target = test_utils.mock_target_data(random=True).rename(time='valid_time')
    bin_values_list = [-np.inf, 0.2, 0.7, np.inf]
    bin_values_xr = xr.DataArray(
        bin_values_list,
        dims=['bin_values'],
        coords={'bin_values': bin_values_list},
    )
    bin_values_da = bin_values_xr * xr.ones_like(target['2m_temperature'])
    bin_values_ds = bin_values_xr * xr.ones_like(target)
    for bin_values in [bin_values_list, bin_values_da, bin_values_ds]:
      ctb = wrappers.ContinuousToBins(
          which='both',
          bin_values=bin_values,
          bin_dim='bin_values',
          unique_name_suffix='test',
      )
      x = target.geopotential
      y = ctb.transform_fn(x)

      np.testing.assert_array_equal(
          y.bin_values_left.data, np.array([-np.inf, 0.2, 0.7])
      )
      np.testing.assert_array_equal(
          y.bin_values_right.data, np.array([0.2, 0.7, np.inf])
      )

      # Bin 0: x <= 0.2 (maps to bin_values coord 0.2)
      expected_bin_0 = x <= 0.2
      xr.testing.assert_equal(y.isel(bin_values=0, drop=True), expected_bin_0)

      # Bin 1: 0.2 < x <= 0.7 (maps to bin_values coord 0.7)
      expected_bin_1 = (x > 0.2) & (x <= 0.7)
      xr.testing.assert_equal(y.isel(bin_values=1, drop=True), expected_bin_1)

      # Bin 2: x > 0.7 (maps to bin_values coord np.inf)
      expected_bin_2 = x > 0.7
      xr.testing.assert_equal(y.isel(bin_values=2, drop=True), expected_bin_2)

  def test_non_monotonic_thresholds(self):
    target = test_utils.mock_target_data(random=True).rename(time='valid_time')
    bin_values = [0.7, 0.2]
    ctb = wrappers.ContinuousToBins(
        which='both',
        bin_values=bin_values,
        bin_dim='bin_values',
    )
    x = target.geopotential

    with self.assertRaises(ValueError):
      ctb.transform_fn(x)

  def test_nan_thresholds(self):
    # NaNs should be propagated.
    target = test_utils.mock_target_data(random=True) * np.nan
    bin_values = [0.2, 0.7]
    ctb = wrappers.ContinuousToBins(
        which='both',
        bin_values=bin_values,
        bin_dim='bin_values',
    )
    x = target.geopotential
    y = ctb.transform_fn(x)
    self.assertTrue(np.all(np.isnan(y)))


class IntersectPredictionAndTargetVariablesTest(parameterized.TestCase):

  def test_intersection(self):
    predictions = xr.Dataset({
        'a': (('time',), np.arange(10)),
        'b': (('time',), np.arange(10)),
        'c': (('time',), np.arange(10)),
        'd': (('time',), np.arange(10)),
    })
    targets = xr.Dataset({
        'c': (('time',), np.arange(10)),
        'd': (('time',), np.arange(10)),
        'e': (('time',), np.arange(10)),
    })

    metric = wrappers.IntersectPredictionAndTargetVariables(deterministic.MAE())
    stats = metric.statistics
    mae_stat = stats['self']
    result = mae_stat.compute(predictions, targets)

    self.assertSequenceEqual(list(result.keys()), ['c', 'd'])


class SelectBinThresholdsByTimeFromChunkTest(parameterized.TestCase):

  def test_select_dayofyear_from_init_lead_time_chunk(self):
    init_times = np.array(['2023-01-01', '2023-01-02'], dtype='datetime64[ns]')
    lead_times = np.array([24, 48], dtype='timedelta64[h]')
    chunk = xr.DataArray(
        np.random.rand(2, 2),
        dims=['init_time', 'lead_time'],
        coords={'init_time': init_times, 'lead_time': lead_times},
    )

    doys = np.arange(1, 366)
    thresholds = xr.DataArray(
        np.arange(1, 366),
        dims=['dayofyear'],
        coords={'dayofyear': doys},
    )

    selected = wrappers.select_bin_thresholds_by_time_from_chunk(
        thresholds, chunk
    )

    expected_doy = np.array([[2, 3], [3, 4]])
    expected = xr.DataArray(
        expected_doy,
        dims=['init_time', 'lead_time'],
        coords={
            'init_time': init_times,
            'lead_time': lead_times,
            'dayofyear': (['init_time', 'lead_time'], expected_doy),
        },
    )

    xr.testing.assert_equal(selected, expected)

  def test_select_dayofyear_from_valid_time_chunk(self):
    valid_times = np.array(
        ['2023-01-02', '2023-01-03'], dtype='datetime64[ns]'
    )
    chunk = xr.DataArray(
        np.random.rand(2),
        dims=['valid_time'],
        coords={'valid_time': valid_times},
    )

    doys = np.arange(1, 366)
    thresholds = xr.DataArray(
        np.arange(1, 366),
        dims=['dayofyear'],
        coords={'dayofyear': doys},
    )

    selected = wrappers.select_bin_thresholds_by_time_from_chunk(
        thresholds, chunk
    )

    expected_doy = np.array([2, 3])
    expected = xr.DataArray(
        expected_doy,
        dims=['valid_time'],
        coords={
            'valid_time': valid_times,
            'dayofyear': ('valid_time', expected_doy),
        },
    )

    xr.testing.assert_equal(selected, expected)

  def test_select_dayofyear_from_station_chunk(self):
    times = np.array(['2023-01-02', '2023-01-03'], dtype='datetime64[ns]')
    chunk = xr.DataArray(
        np.random.rand(2),
        dims=['index'],
        coords={'time': ('index', times)},
    )

    doys = np.arange(1, 366)
    thresholds = xr.DataArray(
        np.arange(1, 366),
        dims=['dayofyear'],
        coords={'dayofyear': doys},
    )

    selected = wrappers.select_bin_thresholds_by_time_from_chunk(
        thresholds, chunk
    )

    expected_doy = np.array([2, 3])
    expected = xr.DataArray(
        expected_doy,
        dims=['index'],
        coords={
            'time': ('index', times),
            'dayofyear': ('index', expected_doy),
        },
    )

    xr.testing.assert_equal(selected, expected)


class InterpolateCoordinateTest(parameterized.TestCase):

  def test_linear_interpolation(self):
    da = xr.DataArray(
        [10.0, 20.0, 30.0],
        dims=['quantile'],
        coords={'quantile': [0.0, 0.5, 1.0]},
        name='temp',
    )
    target_quantiles = [0.25, 0.75]
    transform = wrappers.InterpolateCoordinate(
        which='predictions',
        coord_name='quantile',
        coord_values=target_quantiles,
        method='linear',
    )
    output = transform.transform_fn(da)
    expected = xr.DataArray(
        [15.0, 25.0],
        dims=['quantile'],
        coords={'quantile': target_quantiles},
        name='temp',
    )
    xr.testing.assert_allclose(output, expected)

  def test_nearest_interpolation(self):
    da = xr.DataArray(
        [10.0, 20.0, 30.0],
        dims=['quantile'],
        coords={'quantile': [0.0, 0.5, 1.0]},
        name='temp',
    )
    target_quantiles = [0.2, 0.8]
    transform = wrappers.InterpolateCoordinate(
        which='predictions',
        coord_name='quantile',
        coord_values=target_quantiles,
        method='nearest',
    )
    output = transform.transform_fn(da)
    expected = xr.DataArray(
        [10.0, 30.0],
        dims=['quantile'],
        coords={'quantile': target_quantiles},
        name='temp',
    )
    xr.testing.assert_allclose(output, expected)

  def test_missing_coordinate_dim_returns_unchanged(self):
    da = xr.DataArray(
        [1.0, 2.0],
        dims=['time'],
        coords={'time': [0, 1]},
    )
    transform = wrappers.InterpolateCoordinate(
        which='predictions',
        coord_name='quantile',
        coord_values=[0.2, 0.8],
    )
    output = transform.transform_fn(da)
    xr.testing.assert_equal(output, da)

  def test_unique_name_suffix(self):
    transform = wrappers.InterpolateCoordinate(
        which='predictions',
        coord_name='quantile',
        coord_values=[0.2, 0.8],
        method='linear',
    )
    self.assertEqual(
        transform.unique_name_suffix,
        'InterpolateCoordinate_quantile_linear_0.2000_0.8000',
    )


class BinProbabilitiesTransformsTest(parameterized.TestCase):

  _BIN_BOUNDARIES = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)

  def _bin_probabilities(self, probabilities) -> xr.DataArray:
    probabilities = np.asarray(probabilities, dtype=np.float32)
    return xr.DataArray(
        probabilities,
        dims=['x', 'rate_bins'],
        coords={'x': np.arange(probabilities.shape[0])},
        name='rate',
    )

  def test_cdf_at_interior_edges(self):
    da = self._bin_probabilities([[0.2, 0.3, 0.1, 0.2, 0.2]])
    transform = wrappers.BinProbabilitiesToCDF(
        which='predictions',
        bin_dim='rate_bins',
        threshold_dim='threshold',
        bin_boundaries=self._BIN_BOUNDARIES,
    )
    out = transform.transform_fn(da)
    self.assertEqual(out.dims, ('x', 'threshold'))
    np.testing.assert_array_equal(out.threshold, [0.5, 1.0, 2.0, 4.0])
    np.testing.assert_allclose(out.values[0], [0.2, 0.5, 0.6, 0.8], rtol=1e-6)
    self.assertNotIn('rate_bins', out.coords)
    self.assertIn('BinProbabilitiesToCDF', transform.unique_name_suffix)

  def test_cdf_matches_continuous_to_cdf_of_a_point_mass(self):
    # A point mass in one bin gives the same CDF at the edges as the
    # continuous value binned by `ContinuousToBins` and evaluated by
    # `ContinuousToCDF(right_inclusive=False)`.
    value = xr.DataArray([1.5], dims=['x'], name='rate')
    binned = wrappers.ContinuousToBins(
        which='predictions',
        bin_values=self._BIN_BOUNDARIES,
        bin_dim='rate_bins',
    ).transform_fn(value)
    cdf_from_bins = wrappers.BinProbabilitiesToCDF(
        which='predictions', bin_dim='rate_bins', threshold_dim='threshold'
    ).transform_fn(
        binned
    )  # Edges read from the `rate_bins_left/right` coords.
    cdf_from_value = wrappers.ContinuousToCDF(
        which='targets',
        threshold_values=self._BIN_BOUNDARIES[1:-1],
        threshold_dim='threshold',
        right_inclusive=False,
    ).transform_fn(value)
    np.testing.assert_array_equal(
        cdf_from_bins.values, cdf_from_value.transpose('x', 'threshold').values
    )

  def test_cdf_propagates_nans_and_checks_number_of_bins(self):
    da = self._bin_probabilities([[np.nan, 0.0, 0.0, 0.0, 1.0]])
    out = wrappers.BinProbabilitiesToCDF(
        which='predictions',
        bin_dim='rate_bins',
        threshold_dim='threshold',
        bin_boundaries=self._BIN_BOUNDARIES,
    ).transform_fn(da)
    self.assertTrue(np.isnan(out.values).all())
    with self.assertRaisesRegex(ValueError, 'define 4 bins'):
      wrappers.BinProbabilitiesToCDF(
          which='predictions',
          bin_dim='rate_bins',
          threshold_dim='threshold',
          bin_boundaries=self._BIN_BOUNDARIES[:-1],
      ).transform_fn(da)
    with self.assertRaisesRegex(ValueError, 'no .rate_bins_left'):
      wrappers.BinProbabilitiesToCDF(
          which='predictions', bin_dim='rate_bins', threshold_dim='threshold'
      ).transform_fn(da)

  def test_median_interpolates_cdf(self):
    # Examples from the docstring of the median computation.
    da = self._bin_probabilities([
        [0.2, 0.3, 0.1, 0.2, 0.2],  # CDF hits 0.5 exactly at the edge 1.0.
        [0.2, 0.2, 0.2, 0.2, 0.2],  # Middle of the third bin.
        [1.0, 0.0, 0.0, 0.0, 0.0],  # Middle of the first bin.
        [0.0, 0.0, 0.0, 0.0, 1.0],  # Middle of the last bin.
    ])
    transform = wrappers.BinProbabilitiesToMedian(
        which='predictions',
        bin_dim='rate_bins',
        bin_boundaries=self._BIN_BOUNDARIES,
    )
    out = transform.transform_fn(da)
    self.assertEqual(out.dims, ('x',))
    self.assertEqual(out.dtype, np.float32)
    np.testing.assert_allclose(out.values, [1.0, 1.5, 0.25, 6.0], rtol=1e-6)
    self.assertEqual(
        transform.unique_name_suffix, 'BinProbabilitiesToMedian_rate_bins'
    )

  def test_median_matches_numpy_interpolation(self):
    rng = np.random.default_rng(0)
    probabilities = rng.dirichlet(np.ones(5), size=50).astype(np.float32)
    da = self._bin_probabilities(probabilities)
    out = wrappers.BinProbabilitiesToMedian(
        which='predictions',
        bin_dim='rate_bins',
        bin_boundaries=self._BIN_BOUNDARIES,
    ).transform_fn(da)
    expected = [
        np.interp(
            0.5, np.concatenate([[0.0], np.cumsum(p)]), self._BIN_BOUNDARIES
        )
        for p in probabilities
    ]
    np.testing.assert_allclose(out.values, expected, rtol=1e-5, atol=1e-6)

  def test_median_with_zero_centred_first_bin_is_zero_when_dry(self):
    da = self._bin_probabilities([[0.9, 0.1, 0.0, 0.0, 0.0]])
    out = wrappers.BinProbabilitiesToMedian(
        which='predictions',
        bin_dim='rate_bins',
        bin_boundaries=(-0.01, 0.01, 1.0, 2.0, 4.0, 8.0),
    ).transform_fn(da)
    np.testing.assert_allclose(
        out.values, [-0.01 + 0.02 * 0.5 / 0.9], atol=1e-6
    )

  def test_median_handles_infinite_outer_boundaries_and_nans(self):
    da = self._bin_probabilities([
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
        [np.nan, 0.0, 0.0, 0.0, 1.0],
    ])
    out = wrappers.BinProbabilitiesToMedian(
        which='predictions',
        bin_dim='rate_bins',
        bin_boundaries=(-np.inf, 0.5, 1.0, 2.0, 4.0, np.inf),
    ).transform_fn(da)
    # -inf -> 0 and +inf -> last left edge (4.0), so the outer medians are
    # the centres of [0, 0.5] and [4, 4].
    np.testing.assert_allclose(out.values[:2], [0.25, 4.0], rtol=1e-6)
    self.assertTrue(np.isnan(out.values[2]))

  def test_median_rejects_negative_distribution_with_inf_lower_boundary(self):
    transform = wrappers.BinProbabilitiesToMedian(
        which='predictions',
        bin_dim='rate_bins',
        bin_boundaries=(-np.inf, -1.0, 0.0, 1.0, 2.0, np.inf),
    )
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      transform.transform_fn(
          self._bin_probabilities([[0.2, 0.2, 0.2, 0.2, 0.2]])
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='nan',
          out_of_range='nan',
          expected_out_of_range=[np.nan, np.nan, np.nan],
      ),
      dict(
          testcase_name='zero',
          out_of_range='zero',
          expected_out_of_range=[0.0, 0.0, 0.0],
      ),
  )
  def test_categorical_to_one_hot(self, out_of_range, expected_out_of_range):
    # Values 3.0, -1.0 and 0.5 do not match any of the 3 class indices.
    da = xr.DataArray(
        np.array([0.0, 1.0, 2.0, np.nan, 3.0, -1.0, 0.5], dtype=np.float32),
        dims=['x'],
    )
    transform = wrappers.CategoricalToOneHot(
        which='targets',
        class_dim='class',
        class_names=('a', 'b', 'c'),
        out_of_range=out_of_range,
    )
    out = transform.transform_fn(da)
    self.assertEqual(out.dims, ('x', 'class'))
    self.assertEqual(out.dtype, np.float32)
    np.testing.assert_array_equal(
        out.coords['class'].values, ['a', 'b', 'c']
    )
    expected = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [np.nan, np.nan, np.nan],
            expected_out_of_range,
            expected_out_of_range,
            expected_out_of_range,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out.values, expected, equal_nan=True)
    self.assertEqual(
        transform.unique_name_suffix,
        f'CategoricalToOneHot_class_a,b,c_out_of_range_{out_of_range}',
    )

  def test_categorical_to_one_hot_invalid_out_of_range(self):
    with self.assertRaisesRegex(ValueError, 'out_of_range'):
      wrappers.CategoricalToOneHot(
          which='targets',
          class_dim='class',
          class_names=('a', 'b', 'c'),
          out_of_range='raise',
      )

  def test_argmax_one_hot(self):
    da = xr.DataArray(
        np.array(
            [
                [0.1, 0.7, 0.2],
                [-2.0, -1.0, -1.0],
                [np.nan, 0.5, 0.5],
                [np.nan, np.nan, np.nan],
            ],
            dtype=np.float32,
        ),
        dims=('x', 'class'),
        coords={'class': ['a', 'b', 'c']},
    )
    transform = wrappers.ArgmaxOneHot(which='predictions', dim='class')
    out = transform.transform_fn(da)
    self.assertEqual(transform.unique_name_suffix, 'ArgmaxOneHot_class')
    self.assertEqual(out.dtype, np.float32)
    np.testing.assert_allclose(out.isel(x=0).values, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(out.isel(x=1).values, [0.0, 1.0, 0.0])
    self.assertTrue(np.isnan(out.isel(x=2).values).all())
    self.assertTrue(np.isnan(out.isel(x=3).values).all())


class ProbabilityMatchedMeanTest(parameterized.TestCase):

  def test_identical_members_returns_member_field(self):
    field = np.array([25.0, 0.0, 45.0, 10.0], dtype=np.float32)
    da = xr.DataArray(
        np.stack([field, field, field], axis=0),
        dims=('sample', 'station'),
    )
    pmm = wrappers.ProbabilityMatchedMean(
        which='predictions', ensemble_dim='sample', spatial_dims=('station',)
    )
    out = pmm.transform_fn(da)
    self.assertEqual(out.dims, ('station',))
    np.testing.assert_allclose(out.values, field)

  def test_shifted_storm_preserves_peak_intensity(self):
    # Two members with identical intensity distributions [0, 0, 10, 40] placed
    # at different locations; ensemble mean smears peak to 20, PMM restores 40.
    da = xr.DataArray(
        np.array(
            [
                [0.0, 0.0, 10.0, 40.0],
                [40.0, 10.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        dims=('sample', 'station'),
    )
    pmm = wrappers.ProbabilityMatchedMean(
        which='predictions', ensemble_dim='sample', spatial_dims=('station',)
    )
    out = pmm.transform_fn(da)
    np.testing.assert_allclose(np.sort(out.values), [0.0, 0.0, 10.0, 40.0])

  @parameterized.named_parameters(
      dict(
          testcase_name='odd_ensemble_3',
          data=[
              [10.0, 1.0, 5.0],
              [20.0, 2.0, 6.0],
              [30.0, 3.0, 9.0],
          ],
          # Sorted pool: [1, 2, 3 | 5, 6, 9 | 10, 20, 30] -> centers [2, 6, 20]
          # Mean ranks: [20, 2, 6.67] -> [20.0, 2.0, 6.0]
          expected=[20.0, 2.0, 6.0],
      ),
      dict(
          testcase_name='even_ensemble_4',
          data=[
              [12.0, 1.0, 7.0],
              [16.0, 2.0, 8.0],
              [24.0, 3.0, 10.0],
              [30.0, 4.0, 11.0],
          ],
          # Sorted pool: [1,2,3,4 | 7,8,10,11 | 12,16,24,30] -> [2.5, 9.0, 20.0]
          # Mean ranks: [20.5, 2.5, 9.0] -> [20.0, 2.5, 9.0]
          expected=[20.0, 2.5, 9.0],
      ),
  )
  def test_exact_values_odd_and_even_ensembles(
      self, data: list[list[float]], expected: list[float]
  ):
    da = xr.DataArray(np.array(data, dtype=np.float32), dims=('sample', 'x'))
    out = wrappers.ProbabilityMatchedMean(
        which='predictions', ensemble_dim='sample', spatial_dims=('x',)
    ).transform_fn(da)
    np.testing.assert_allclose(out.values, expected)

  def test_2d_spatial_grid_with_leading_dims(self):
    rng = np.random.default_rng(0)
    data = rng.uniform(0.0, 50.0, size=(2, 3, 4, 5)).astype(np.float32)
    lat_2d, lon_2d = np.meshgrid(
        np.linspace(30.0, 45.0, 4),
        np.linspace(260.0, 280.0, 5),
        indexing='ij',
    )
    # Test curvilinear grid where 2D lat/lon coords share names with dims.
    da = xr.DataArray(
        data,
        dims=('lead_time', 'number', 'latitude', 'longitude'),
        coords={
            'latitude': (('latitude', 'longitude'), lat_2d),
            'longitude': (('latitude', 'longitude'), lon_2d),
        },
    )
    pmm = wrappers.ProbabilityMatchedMean(
        which='predictions',
        ensemble_dim='number',
        spatial_dims=('latitude', 'longitude'),
    )
    out = pmm.transform_fn(da)
    self.assertEqual(out.dims, ('lead_time', 'latitude', 'longitude'))
    self.assertEqual(out.dtype, np.float32)
    for t in range(da.sizes['lead_time']):
      np.testing.assert_allclose(
          out.isel(lead_time=t).values,
          pmm.transform_fn(da.isel(lead_time=t)).values,
      )
    np.testing.assert_allclose(out.coords['latitude'].values, lat_2d)
    np.testing.assert_allclose(out.coords['longitude'].values, lon_2d)

  @parameterized.named_parameters(
      dict(
          testcase_name='skipna_false',
          data=[[1.0, np.nan, 3.0, 4.0], [2.0, 5.0, 6.0, 8.0]],
          skipna=False,
          expected=[1.5, np.nan, 3.5, 7.0],
      ),
      dict(
          testcase_name='skipna_true_partial_nan',
          data=[[1.0, np.nan, 3.0, 4.0], [2.0, 5.0, 6.0, 8.0]],
          skipna=True,
          expected=[1.375, 4.875, 3.125, 7.25],
      ),
      dict(
          testcase_name='skipna_true_all_nan_member',
          data=[[0.0, 10.0], [np.nan, np.nan]],
          skipna=True,
          expected=[0.0, 10.0],
      ),
  )
  def test_nan_handling(
      self, data: list[list[float]], skipna: bool, expected: list[float]
  ):
    da = xr.DataArray(
        np.array(data, dtype=np.float32), dims=('sample', 'station')
    )
    pmm = wrappers.ProbabilityMatchedMean(
        which='predictions',
        ensemble_dim='sample',
        spatial_dims=('station',),
        skipna=skipna,
    )
    out = pmm.transform_fn(da)
    np.testing.assert_allclose(out.values, expected, equal_nan=True)

  def test_integer_and_empty_ensemble_inputs(self):
    int_da = xr.DataArray(
        np.array([[0, 1], [1, 2]], dtype=np.int32), dims=('sample', 'x')
    )
    pmm = wrappers.ProbabilityMatchedMean(
        which='predictions', ensemble_dim='sample', spatial_dims=('x',)
    )
    int_out = pmm.transform_fn(int_da)
    self.assertEqual(int_out.dtype, np.float64)
    np.testing.assert_allclose(int_out.values, [0.5, 1.5])

    empty_da = xr.DataArray(
        np.empty((0, 4), dtype=np.float32), dims=('sample', 'x')
    )
    empty_out = pmm.transform_fn(empty_da)
    self.assertEqual(empty_out.shape, (4,))
    self.assertTrue(np.all(np.isnan(empty_out.values)))


if __name__ == '__main__':
  absltest.main()
