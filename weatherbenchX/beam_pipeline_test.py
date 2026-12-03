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

import errno
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import apache_beam as beam
from apache_beam.testing import test_pipeline
import numpy as np
import pandas as pd
from weatherbenchX import aggregation
from weatherbenchX import beam_pipeline
from weatherbenchX import beam_utils
from weatherbenchX import binning
from weatherbenchX import interpolations
from weatherbenchX import test_utils
from weatherbenchX import time_chunks
from weatherbenchX import xarray_tree
from weatherbenchX.data_loaders import sparse_parquet
from weatherbenchX.data_loaders import xarray_loaders
from weatherbenchX.metrics import base as metrics_base
from weatherbenchX.metrics import deterministic
from weatherbenchX.metrics import wrappers
import xarray as xr
import xarray_beam as xbeam


def _check_combine_result(elements, lead_time_a, lead_time_b):
  assert len(elements) == 1
  _, result_da = elements[0]
  assert result_da.sizes['lead_time'] == 2
  np.testing.assert_array_equal(
      result_da.sel(lead_time=lead_time_a[0]).values,
      np.zeros((3, 2), dtype=np.float32),
  )
  np.testing.assert_array_equal(
      result_da.sel(lead_time=lead_time_b[0]).values,
      np.ones((3, 2), dtype=np.float32),
  )
  assert 'non_dim_coord_a' not in result_da.coords
  assert 'non_dim_coord_shared' in result_da.coords
  np.testing.assert_array_equal(
      result_da.coords['non_dim_coord_shared'].values, [12, 24]
  )


class BeamPipelineTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.predictions_path = self.create_tempdir('predictions.zarr').full_path
    self.targets_path = self.create_tempdir('targets.zarr').full_path

    self.predictions = test_utils.mock_prediction_data(
        time_start='2020-01-01T00',
        time_stop='2020-01-03T00',
        lead_start='0 days',
        lead_stop='1 day',
        random=True,
        seed=0,
    )
    self.targets = test_utils.mock_target_data(
        time_start='2020-01-01T00',
        time_stop='2020-01-05T00',
        random=True,
        seed=1,
    )

    self.predictions.to_zarr(self.predictions_path)
    self.targets.to_zarr(self.targets_path)

  @parameterized.parameters(
      {'reduce_dims': ['init_time', 'latitude', 'longitude']},
      {'reduce_dims': ['init_time']},
      {'reduce_dims': ['lead_time']},
      {'reduce_dims': ['latitude', 'longitude']},
      {'reduce_dims': []},
  )
  def test_pipeline(self, reduce_dims):
    """Test equivalence of pipeline results to directly computed results."""

    init_times = self.predictions.time.values
    lead_times = self.predictions.prediction_timedelta.values

    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )
    # We're testing something non-trivial here because there are multiple chunks
    # along each of these dimensions that the beam job chunks over.
    assert len(times.init_times) > 1
    assert len(times.lead_times) > 1

    target_loader = xarray_loaders.TargetsFromXarray(
        path=self.targets_path,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=self.predictions_path,
    )

    all_metrics = {'rmse': deterministic.RMSE(), 'mse': deterministic.MSE()}

    aggregation_method = aggregation.Aggregator(reduce_dims=reduce_dims)

    # Compute results directly, reading all the `times` as a single chunk:
    statistics = metrics_base.compute_unique_statistics_for_all_metrics(
        all_metrics,
        prediction_loader.load_chunk(init_times, lead_times),
        target_loader.load_chunk(init_times, lead_times),
    )

    direct_aggregation_state = aggregation_method.aggregate_statistics(
        statistics
    )

    direct_metrics = direct_aggregation_state.metric_values(
        all_metrics
    ).compute()

    # Compute results with pipeline
    metrics_path = self.create_tempfile('metrics.nc').full_path
    aggregation_state_path = self.create_tempfile(
        'aggregation_state.nc'
    ).full_path
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregation_method,
          out_path=metrics_path,
          aggregation_state_out_path=aggregation_state_path,
      )
    metrics_results = xr.open_dataset(metrics_path).compute()

    # There can be small differences due to numerical errors.
    xr.testing.assert_allclose(
        direct_metrics,
        metrics_results,
        atol=1e-5,
    )

    aggregation_state_results = aggregation.AggregationState.from_dataset(
        xr.open_dataset(aggregation_state_path).compute()
    )
    xarray_tree.map_structure(
        lambda x, y: xr.testing.assert_allclose(x, y, atol=1e-5),
        (
            direct_aggregation_state.sum_weighted_statistics,
            direct_aggregation_state.sum_weights,
        ),
        (
            aggregation_state_results.sum_weighted_statistics,
            aggregation_state_results.sum_weights,
        ),
    )

  def test_pipeline_multiple_aggregators(self):
    """Test pipeline with multiple aggregators configured."""
    init_times = self.predictions.time.values
    lead_times = self.predictions.prediction_timedelta.values

    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )

    target_loader = xarray_loaders.TargetsFromXarray(
        path=self.targets_path,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=self.predictions_path,
    )

    all_metrics = {'rmse': deterministic.RMSE(), 'mse': deterministic.MSE()}

    # We will test two aggregators reducing over different sets of dimensions.
    aggregator_init_time_latitude_longitude = aggregation.Aggregator(
        reduce_dims=['init_time', 'latitude', 'longitude']
    )
    aggregator_init_time = aggregation.Aggregator(reduce_dims=['init_time'])

    aggregators = {
        'init_time,latitude,longitude': aggregator_init_time_latitude_longitude,
        'init_time': aggregator_init_time,
    }

    # Compute expected results directly
    statistics = metrics_base.compute_unique_statistics_for_all_metrics(
        all_metrics,
        prediction_loader.load_chunk(init_times, lead_times),
        target_loader.load_chunk(init_times, lead_times),
    )

    expected_metrics_init_time_latitude_longitude = (
        aggregator_init_time_latitude_longitude.aggregate_statistics(statistics)
        .metric_values(all_metrics)
        .compute()
    )
    expected_metrics_init_time = (
        aggregator_init_time.aggregate_statistics(statistics)
        .metric_values(all_metrics)
        .compute()
    )

    # Define output paths as a single string (auto-format)
    metrics_path = self.create_tempfile('metrics.nc').full_path

    # We will also test dict out_path mapping
    aggregation_state_paths = {
        'init_time,latitude,longitude': self.create_tempfile(
            'agg_state_init_time,latitude,longitude.nc'
        ).full_path,
        'init_time': self.create_tempfile('agg_state_init_time.nc').full_path,
    }

    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregators,
          out_path=metrics_path,
          aggregation_state_out_path=aggregation_state_paths,
      )

    # Verify auto-formatted metrics output paths
    base, ext = os.path.splitext(metrics_path)
    metrics_init_time_latitude_longitude_path = (
        f'{base}_init_time,latitude,longitude{ext}'
    )
    metrics_init_time_path = f'{base}_init_time{ext}'

    metrics_init_time_latitude_longitude_results = xr.open_dataset(
        metrics_init_time_latitude_longitude_path
    ).compute()
    metrics_init_time_results = xr.open_dataset(
        metrics_init_time_path
    ).compute()

    xr.testing.assert_allclose(
        expected_metrics_init_time_latitude_longitude,
        metrics_init_time_latitude_longitude_results,
        atol=1e-5,
    )
    xr.testing.assert_allclose(
        expected_metrics_init_time, metrics_init_time_results, atol=1e-5
    )

    # Verify explicit mapping aggregation state output paths
    for name, path in aggregation_state_paths.items():
      agg_state_results = aggregation.AggregationState.from_dataset(
          xr.open_dataset(path).compute()
      )
      expected_agg_state = aggregators[name].aggregate_statistics(statistics)
      xarray_tree.map_structure(
          lambda x, y: xr.testing.assert_allclose(x, y, atol=1e-5),
          (
              expected_agg_state.sum_weighted_statistics,
              expected_agg_state.sum_weights,
          ),
          (
              agg_state_results.sum_weighted_statistics,
              agg_state_results.sum_weights,
          ),
      )

  def test_unaggregated_pipeline(self):
    """Test equivalence of unaggregated pipeline results."""

    init_times = self.predictions.time.values
    lead_times = self.predictions.prediction_timedelta.values

    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )

    target_loader = xarray_loaders.TargetsFromXarray(
        path=self.targets_path,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=self.predictions_path,
    )

    all_metrics = {
        'rmse': deterministic.RMSE(),
        'mse': deterministic.MSE(),
        # Example metric that excludes the "lead_time" dimension.
        'bias_5_to_10_days': wrappers.WrappedMetric(
            deterministic.Bias(),
            [
                wrappers.Select(
                    which='predictions',
                    sel={'lead_time': slice('5D', '10D')},
                ),
                wrappers.EnsembleMean(
                    which='predictions', ensemble_dim='lead_time'
                ),
            ],
            unique_name_suffix='5_to_10_days',
        ),
    }

    # Compute results directly
    statistics = metrics_base.compute_unique_statistics_for_all_metrics(
        all_metrics,
        prediction_loader.load_chunk(init_times, lead_times),
        target_loader.load_chunk(init_times, lead_times),
    )
    direct_results = xr.Dataset()
    for stat_name, var_dict in statistics.items():
      for var_name, da in var_dict.items():
        direct_results[f'{stat_name}.{var_name}'] = da
    direct_results = direct_results.transpose('init_time', 'lead_time', ...)

    # Compute results with pipeline
    results_path = self.create_tempdir('results.zarr').full_path
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_unaggregated_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          out_path=results_path,
      )
    pipeline_results = xr.open_dataset(results_path).compute()

    # There can be small differences due to numerical errors.
    xr.testing.assert_allclose(direct_results, pipeline_results, atol=1e-5)

  def test_unaggregated_pipeline_preserves_scalar_coords(self):
    preds_with_scalar = self.predictions.assign_coords(height=500)
    targets_with_scalar = self.targets.assign_coords(height=500)
    preds_path = self.create_tempdir('preds_scalar.zarr').full_path
    targets_path = self.create_tempdir('targets_scalar.zarr').full_path
    preds_with_scalar.to_zarr(preds_path)
    targets_with_scalar.to_zarr(targets_path)

    times = time_chunks.TimeChunks(
        self.predictions.time.values,
        self.predictions.prediction_timedelta.values,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(path=preds_path)
    target_loader = xarray_loaders.TargetsFromXarray(path=targets_path)
    all_metrics = {'rmse': deterministic.RMSE()}

    results_path = self.create_tempdir('results_scalar.zarr').full_path
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_unaggregated_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          out_path=results_path,
      )
    pipeline_results = xr.open_zarr(results_path).compute()
    self.assertIn('height', pipeline_results.coords)
    self.assertEqual(int(pipeline_results.coords['height'].values), 500)

  def test_zarr_chunks_time_override_raises(self):
    times = time_chunks.TimeChunks(
        self.predictions.time.values,
        self.predictions.prediction_timedelta.values,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=self.predictions_path
    )
    target_loader = xarray_loaders.TargetsFromXarray(path=self.targets_path)
    all_metrics = {'rmse': deterministic.RMSE()}
    agg = aggregation.Aggregator(reduce_dims=['latitude', 'longitude'])

    agg_state_path = self.create_tempdir('agg_state_rechunk.zarr').full_path
    with self.assertRaisesRegex(ValueError, 'lead_time'):
      with test_pipeline.TestPipeline() as root:
        beam_pipeline.define_pipeline(
            root,
            times,
            prediction_loader,
            target_loader,
            all_metrics,
            agg,
            aggregation_state_out_path=agg_state_path,
            zarr_chunks={'lead_time': 2},
        )

    # Matching TimeChunks time chunk sizes is allowed and stays on the worker
    # template path.
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          agg,
          aggregation_state_out_path=agg_state_path,
          zarr_chunks={'lead_time': 1},
      )
    agg_ds = xr.open_zarr(agg_state_path).compute()
    self.assertLen(agg_ds['lead_time'], len(times.lead_times))
    da = agg_ds['SquaredError#geopotential#sum_weighted_statistics']
    self.assertEqual(dict(zip(da.dims, da.encoding['chunks']))['lead_time'], 1)

  def test_merge_consecutive_offset_chunks_limits_and_duplicates(self):
    da_small = xr.DataArray(np.zeros((2,), dtype=np.float32), dims=('x',))

    # 1. max_vars triggers independently when max_bytes is high, and does not
    # leak unused coords from an earlier variable into a subsequent batch.
    da_3d = xr.DataArray(
        np.zeros((2, 1), dtype=np.float32),
        dims=('x', 'level'),
        coords={'level': [500]},
    )
    dofn_vars = beam_pipeline._MergeConsecutiveOffsetChunks(
        max_vars=2, max_bytes=1024
    )
    dofn_vars.start_bundle()
    self.assertEmpty(
        list(
            dofn_vars.process((
                xbeam.Key({'lead_time': 0}, vars={'a'}),
                xr.Dataset({'a': da_3d}),
            ))
        )
    )
    outputs_vars = list(
        dofn_vars.process((
            xbeam.Key({'lead_time': 0}, vars={'b'}),
            xr.Dataset({'b': da_small}),
        ))
    )
    self.assertLen(outputs_vars, 1)
    self.assertEqual(outputs_vars[0][0].vars, frozenset({'a', 'b'}))
    outputs_vars2 = list(
        dofn_vars.process((
            xbeam.Key({'lead_time': 0}, vars={'c'}),
            xr.Dataset({'c': da_small}),
        ))
    )
    outputs_vars2.extend(w.value for w in dofn_vars.finish_bundle())
    self.assertLen(outputs_vars2, 1)
    self.assertNotIn('level', outputs_vars2[0][1].coords)

    # 2. max_bytes triggers independently (including pre-insert flush) when
    # max_vars is high.
    da_large = xr.DataArray(np.zeros((3,), dtype=np.float32), dims=('x',))
    dofn_bytes = beam_pipeline._MergeConsecutiveOffsetChunks(
        max_vars=100, max_bytes=16
    )
    dofn_bytes.start_bundle()
    self.assertEmpty(
        list(
            dofn_bytes.process((
                xbeam.Key({'lead_time': 0}, vars={'a'}),
                xr.Dataset({'a': da_small}),
            ))
        )
    )
    # 8 + 12 > 16 must flush 'a' before inserting 'b'.
    outputs_pre = list(
        dofn_bytes.process((
            xbeam.Key({'lead_time': 0}, vars={'b'}),
            xr.Dataset({'b': da_large}),
        ))
    )
    self.assertLen(outputs_pre, 1)
    self.assertEqual(outputs_pre[0][0].vars, frozenset({'a'}))
    outputs_post = list(
        dofn_bytes.process((
            xbeam.Key({'lead_time': 0}, vars={'c'}),
            xr.Dataset({'c': da_small}),
        ))
    )
    self.assertLen(outputs_post, 1)
    self.assertEqual(outputs_post[0][0].vars, frozenset({'b'}))

    # 3. Duplicate detection and offset reset after a limit flush.
    dofn_dup = beam_pipeline._MergeConsecutiveOffsetChunks(
        max_vars=2, max_bytes=1024
    )
    dofn_dup.start_bundle()
    list(
        dofn_dup.process((
            xbeam.Key({'lead_time': 0}, vars={'a'}),
            xr.Dataset({'a': da_small}),
        ))
    )
    list(
        dofn_dup.process((
            xbeam.Key({'lead_time': 0}, vars={'b'}),
            xr.Dataset({'b': da_small}),
        ))
    )
    with self.assertRaises(ValueError):
      list(
          dofn_dup.process((
              xbeam.Key({'lead_time': 0}, vars={'a'}),
              xr.Dataset({'a': da_small}),
          ))
      )
    outputs_next = list(
        dofn_dup.process((
            xbeam.Key({'lead_time': 1}, vars={'a'}),
            xr.Dataset({'a': da_small}),
        ))
    )
    outputs_next.extend(w.value for w in dofn_dup.finish_bundle())
    self.assertLen(outputs_next, 1)
    self.assertEqual(outputs_next[0][0].offsets, {'lead_time': 1})
    self.assertEqual(outputs_next[0][0].vars, frozenset({'a'}))

  def test_spatial_only_zarr_chunks_use_worker_template(self):
    times = time_chunks.TimeChunks(
        self.predictions.time.values,
        self.predictions.prediction_timedelta.values,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=self.predictions_path
    )
    target_loader = xarray_loaders.TargetsFromXarray(path=self.targets_path)
    all_metrics = {'rmse': deterministic.RMSE()}
    agg = aggregation.Aggregator(reduce_dims=['init_time'])

    agg_state_path = self.create_tempdir('agg_state_spatial.zarr').full_path
    with mock.patch.object(
        beam_pipeline,
        '_get_template_aggregation_state_dataset',
        wraps=beam_pipeline._get_template_aggregation_state_dataset,
    ) as spy_template:
      with test_pipeline.TestPipeline() as root:
        beam_pipeline.define_pipeline(
            root,
            times,
            prediction_loader,
            target_loader,
            all_metrics,
            agg,
            aggregation_state_out_path=agg_state_path,
            zarr_chunks={'latitude': 2},
        )
        # Template generation must be deferred to a Beam worker, not run
        # eagerly during define_pipeline().
        spy_template.assert_not_called()
    agg_ds = xr.open_zarr(agg_state_path).compute()
    da = agg_ds['SquaredError#geopotential#sum_weighted_statistics']
    self.assertEqual(dict(zip(da.dims, da.encoding['chunks']))['latitude'], 2)

  def test_compute_agg_state_storage_chunks_caps_fine_grid_latitude(self):
    times = time_chunks.TimeChunks(
        self.predictions.time.values,
        self.predictions.prediction_timedelta.values,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )
    fine_template = xbeam.make_template(
        xr.Dataset(
            {
                'var': (
                    ('init_time', 'lead_time', 'latitude', 'longitude'),
                    np.zeros((2, 2, 1801, 3600), dtype=np.float32),
                )
            },
            coords={
                'init_time': self.predictions.time.values,
                'lead_time': self.predictions.prediction_timedelta.values,
                'latitude': np.linspace(-90, 90, 1801),
                'longitude': np.linspace(0, 359.9, 3600),
            },
        )
    )
    storage_chunks = beam_pipeline._compute_agg_state_storage_chunks(
        fine_template, times, zarr_chunks=None
    )
    self.assertEqual(storage_chunks['latitude'], 1_040_000 // 3600)
    self.assertEqual(storage_chunks['longitude'], 3600)

    # Also verify capping accounts for zarr_chunks['longitude'] when set.
    storage_chunks_lon_chunked = (
        beam_pipeline._compute_agg_state_storage_chunks(
            fine_template, times, zarr_chunks={'longitude': 400}
        )
    )
    self.assertEqual(storage_chunks_lon_chunked['latitude'], 1801)

  def _sparse_aggregation_setup(self, init_times, lead_times):
    predictions = test_utils.mock_prediction_data(
        time_start='2020-01-01T00',
        time_stop='2020-01-01T12',
        time_resolution='6 hours',
        lead_start='0 days',
        lead_stop='6 hours',
        lead_resolution='6 hours',
        random=False,
        seed=0,
        variables_3d=[],
    )
    predictions_path = self.create_tempdir(
        'predictions_for_sparse_tests.zarr'
    ).full_path
    predictions.to_zarr(predictions_path)

    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=predictions_path,
        interpolation=interpolations.InterpolateToReferenceCoords(
            method='nearest',
            wrap_longitude=True,
            extrapolate_out_of_bounds=True,
        ),
    )

    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )
    all_metrics = {'rmse': deterministic.RMSE()}
    return prediction_loader, times, all_metrics

  def test_sparse_aggregation_different_stations_per_lead_time(self):
    """Tests sparse aggregation with overlapping but different station names per lead time.

    Without the xr.align step in ConcatPerStatisticPerVariable, this will
    cause the following error: "ValueError: Resulting object does not have
    monotonic global indexes along dimension stationName"
    """
    init_times = np.array(['2020-01-01T00'], dtype='datetime64[ns]')
    lead_times = np.arange(0, 12, 6, dtype='timedelta64[h]').astype(
        'timedelta64[ns]'
    )
    prediction_loader, times, all_metrics = self._sparse_aggregation_setup(
        init_times, lead_times
    )
    test_df = pd.DataFrame({
        'stationName': ['A', 'B', 'C', 'B'],
        'latitude': [0, 0, 0, 0],
        'longitude': [0, 0, 0, 0],
        'timeNominal': np.array(
            [
                '2020-01-01T00',
                '2020-01-01T00',
                '2020-01-01T00',
                '2020-01-01T06',
            ],
            dtype='datetime64[ns]',
        ),
        '2m_temperature': [0, 0, 0, 0],
    })

    sparse_path = self.create_tempdir('test1/year=2020/month=1').full_path
    test_df.to_parquet(f'{sparse_path}/2020-01.parquet')
    target_loader = sparse_parquet.SparseObservationsFromParquet(
        path=sparse_path.split('/year')[0],
        variables=['2m_temperature'],
        partitioned_by='month',
        time_dim='timeNominal',
        file_tolerance=np.timedelta64(0, 'h'),
        coordinate_variables=['stationName', 'latitude', 'longitude'],
    )
    bin_by = [
        binning.ByExactCoord('lead_time'),
        binning.ByExactCoord('stationName'),
    ]
    aggregation_method = aggregation.Aggregator(
        reduce_dims=['index'], bin_by=bin_by
    )
    metrics_path = self.create_tempfile('metrics.nc').full_path
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregation_method,
          out_path=metrics_path,
      )
    metrics_results = xr.open_dataset(metrics_path).compute()
    expected = xr.Dataset({
        'rmse.2m_temperature': xr.DataArray(
            np.array([[0, 0, 0], [np.nan, 0, np.nan]]),
            dims=['lead_time', 'stationName'],
            coords={
                'lead_time': lead_times,
                'stationName': ['A', 'B', 'C'],
            },
        )
    })
    xr.testing.assert_allclose(metrics_results, expected)

  def test_sparse_aggregation_multiple_init_times(self):
    """Tests sparse aggregation with reduce_dims=['index'] across multiple init_time chunks."""
    init_times = np.array(
        ['2020-01-01T00', '2020-01-01T06'], dtype='datetime64[ns]'
    )
    lead_times = np.arange(0, 12, 6, dtype='timedelta64[h]').astype(
        'timedelta64[ns]'
    )
    prediction_loader, times, all_metrics = self._sparse_aggregation_setup(
        init_times, lead_times
    )
    test_df = pd.DataFrame({
        'stationName': ['A', 'A', 'A'],
        'latitude': [0, 0, 0],
        'longitude': [0, 0, 0],
        'timeNominal': np.array(
            ['2020-01-01T00', '2020-01-01T06', '2020-01-01T12'],
            dtype='datetime64[ns]',
        ),
        '2m_temperature': [0.0, 1.0, 2.0],
    })

    sparse_path = self.create_tempdir(
        'test_multi_init/year=2020/month=1'
    ).full_path
    test_df.to_parquet(f'{sparse_path}/2020-01.parquet')
    target_loader = sparse_parquet.SparseObservationsFromParquet(
        path=sparse_path.split('/year')[0],
        variables=['2m_temperature'],
        partitioned_by='month',
        time_dim='timeNominal',
        file_tolerance=np.timedelta64(0, 'h'),
        coordinate_variables=['stationName', 'latitude', 'longitude'],
    )
    aggregation_method = aggregation.Aggregator(
        reduce_dims=['index'],
        bin_by=[
            binning.ByExactCoord('init_time'),
            binning.ByExactCoord('stationName'),
        ],
    )
    metrics_path = self.create_tempfile('metrics_multi_init.nc').full_path
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregation_method,
          out_path=metrics_path,
      )
    pipeline_results = xr.open_dataset(metrics_path).compute()
    targets_chunk = target_loader.load_chunk(init_times, lead_times)
    predictions_chunk = prediction_loader.load_chunk(
        init_times, lead_times, targets_chunk
    )
    statistics = metrics_base.compute_unique_statistics_for_all_metrics(
        all_metrics, predictions_chunk, targets_chunk
    )
    expected = aggregation_method.aggregate_statistics(
        statistics
    ).metric_values(all_metrics)
    xr.testing.assert_allclose(pipeline_results, expected, atol=1e-5)

  def test_sparse_aggregation_no_stations_for_one_lead_time(self):
    """Tests sparse aggregation with one lead time having no stations.

    Using lead_time binning this will results in a zero-sized array.
    Without dropping those in ConcatPerStatisticPerVariable, this will
    cause the following error: "ValueError: Cannot handle size zero
    dimensions"
    """
    init_times = np.array(['2020-01-01T00'], dtype='datetime64[ns]')
    lead_times = np.arange(0, 12, 6, dtype='timedelta64[h]').astype(
        'timedelta64[ns]'
    )
    prediction_loader, times, all_metrics = self._sparse_aggregation_setup(
        init_times, lead_times
    )
    test_df = pd.DataFrame({
        'stationName': ['A', 'B', 'C'],
        'latitude': [0, 0, 0],
        'longitude': [0, 0, 0],
        'timeNominal': np.array(
            [
                '2020-01-01T00',
                '2020-01-01T00',
                '2020-01-01T00',
            ],
            dtype='datetime64[ns]',
        ),
        '2m_temperature': [0, 0, 0],
    })
    sparse_path = self.create_tempdir('test2/year=2020/month=1').full_path
    test_df.to_parquet(f'{sparse_path}/2020-01.parquet')
    target_loader = sparse_parquet.SparseObservationsFromParquet(
        path=sparse_path.split('/year')[0],
        variables=['2m_temperature'],
        partitioned_by='month',
        time_dim='timeNominal',
        file_tolerance=np.timedelta64(0, 'h'),
        coordinate_variables=['stationName', 'latitude', 'longitude'],
    )
    bin_by = [
        binning.ByExactCoord('lead_time'),
    ]
    aggregation_method = aggregation.Aggregator(
        reduce_dims=['index'], bin_by=bin_by
    )
    metrics_path = self.create_tempfile('metrics.nc').full_path
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregation_method,
          out_path=metrics_path,
      )
    metrics_results = xr.open_dataset(metrics_path).compute()
    expected = xr.Dataset({
        'rmse.2m_temperature': xr.DataArray(
            [0], dims=['lead_time'], coords={'lead_time': lead_times[:1]}
        )
    })
    xr.testing.assert_allclose(metrics_results, expected)

  def test_sparse_aggregation_no_stations_for_one_init_time(self):
    """Tests sparse aggregation with one init time having no stations.

    After the aggregation state, this will result in one array with a lead_time
    dimension of size 1 and one array with a lead_time dimension of size 0.

    Using combining sums in the aggregation (rather than simply using xarray's
    built-in sum which will use the intersection of coordinates) ensures that
    we take the sum over all stations.
    """
    init_times = np.array(
        ['2020-01-01T00', '2020-01-01T06'], dtype='datetime64[ns]'
    )
    lead_times = np.arange(0, 6, 6, dtype='timedelta64[h]').astype(
        'timedelta64[ns]'
    )
    prediction_loader, times, all_metrics = self._sparse_aggregation_setup(
        init_times, lead_times
    )
    test_df = pd.DataFrame({
        'stationName': ['A', 'B', 'C'],
        'latitude': [0, 0, 0],
        'longitude': [0, 0, 0],
        'timeNominal': np.array(
            [
                '2020-01-01T00',
                '2020-01-01T00',
                '2020-01-01T00',
            ],
            dtype='datetime64[ns]',
        ),
        '2m_temperature': [0, 0, 0],
    })
    sparse_path = self.create_tempdir('test/year=2020/month=1').full_path
    test_df.to_parquet(f'{sparse_path}/2020-01.parquet')
    target_loader = sparse_parquet.SparseObservationsFromParquet(
        path=sparse_path.split('/year')[0],
        variables=['2m_temperature'],
        partitioned_by='month',
        time_dim='timeNominal',
        file_tolerance=np.timedelta64(0, 'h'),
        coordinate_variables=['stationName', 'latitude', 'longitude'],
    )
    bin_by = [
        binning.ByExactCoord('lead_time'),
    ]
    aggregation_method = aggregation.Aggregator(
        reduce_dims=['index'], bin_by=bin_by
    )
    metrics_path = self.create_tempfile('metrics.nc').full_path
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregation_method,
          out_path=metrics_path,
      )
    metrics_results = xr.open_dataset(metrics_path).compute()
    self.assertLen(metrics_results.lead_time, 1)

  def test_sparse_aggregation_empty_data(self):
    """Tests sparse aggregation with all data_arrays empty.

    This should result in an empty dataset.
    In ConcatPerStatisticPerVariable this requires a special check, since
    combine_by_coords will return a Dataset, rather than a DataArray, which
    will cause the following error in AggregationState.metric_values:
    "TypeError: Cannot assign a Dataset to a single key"
    """
    init_times = np.array(['2020-01-01T00'], dtype='datetime64[ns]')
    lead_times = np.arange(0, 12, 6, dtype='timedelta64[h]').astype(
        'timedelta64[ns]'
    )
    prediction_loader, times, all_metrics = self._sparse_aggregation_setup(
        init_times, lead_times
    )
    test_df = pd.DataFrame({
        'stationName': pd.Series([], dtype=object),
        'latitude': pd.Series([], dtype=np.int64),
        'longitude': pd.Series([], dtype=np.int64),
        'timeNominal': pd.Series([], dtype='datetime64[ns]'),
        '2m_temperature': pd.Series([], dtype=np.int64),
    })
    sparse_path = self.create_tempdir('test3/year=2020/month=1').full_path
    test_df.to_parquet(f'{sparse_path}/2020-01.parquet')
    target_loader = sparse_parquet.SparseObservationsFromParquet(
        path=sparse_path.split('/year')[0],
        variables=['2m_temperature'],
        partitioned_by='month',
        time_dim='timeNominal',
        file_tolerance=np.timedelta64(0, 'h'),
        coordinate_variables=['stationName', 'latitude', 'longitude'],
    )
    bin_by = [
        binning.ByExactCoord('lead_time'),
    ]
    aggregation_method = aggregation.Aggregator(
        reduce_dims=['index'], bin_by=bin_by
    )
    metrics_path = self.create_tempfile('metrics.nc').full_path
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregation_method,
          out_path=metrics_path,
      )
    metrics_results = xr.open_dataset(metrics_path).compute()
    expected = xr.Dataset({'rmse.2m_temperature': xr.DataArray()})
    xr.testing.assert_allclose(metrics_results, expected)

  def test_combine_data_arrays_with_non_dimension_coordinate(self):
    """Tests combining DataArrays with mismatched non-dimension coordinates.

    da_a has non_dim_coord_a (not on da_b) — this should be dropped.
    Both arrays have non_dim_coord_shared — this should be retained.
    """

    lead_time_a = np.array([np.timedelta64(12, 'h')])
    da_a = xr.DataArray(
        np.zeros((3, 2, 1), dtype=np.float32),
        dims=['latitude', 'longitude', 'lead_time'],
        coords={
            'latitude': [0.0, 1.0, 2.0],
            'longitude': [0.0, 1.0],
            'lead_time': lead_time_a,
            'non_dim_coord_a': ('lead_time', [43200]),
            'non_dim_coord_shared': ('lead_time', [12]),
        },
    )

    lead_time_b = np.array([np.timedelta64(24, 'h')])
    da_b = xr.DataArray(
        np.ones((3, 2, 1), dtype=np.float32),
        dims=['latitude', 'longitude', 'lead_time'],
        coords={
            'latitude': [0.0, 1.0, 2.0],
            'longitude': [0.0, 1.0],
            'lead_time': lead_time_b,
            'non_dim_coord_shared': ('lead_time', [24]),
        },
    )

    key_a = beam_pipeline._AggregationKey(
        type='sum_weighted_statistics',
        statistic_name='squared_error',
        variable_name='mask',
        init_time_offset=None,
        lead_time_offset=0,
    )
    key_b = beam_pipeline._AggregationKey(
        type='sum_weighted_statistics',
        statistic_name='squared_error',
        variable_name='mask',
        init_time_offset=None,
        lead_time_offset=1,
    )

    with test_pipeline.TestPipeline() as p:
      result = (
          p
          | beam.Create([(key_a, da_a), (key_b, da_b)])
          | beam_pipeline.ConcatPerStatisticPerVariable()
      )

      _ = (
          result
          | beam.combiners.ToList()
          | beam.Map(
              _check_combine_result,
              lead_time_a=lead_time_a,
              lead_time_b=lead_time_b,
          )
      )

  def test_define_unreduced_pipeline(self):
    """Test define_pipeline outputs valid unaggregated AggregationState Zarr store."""
    init_times = self.predictions.time.values
    lead_times = self.predictions.prediction_timedelta.values

    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )

    target_loader = xarray_loaders.TargetsFromXarray(
        path=self.targets_path,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=self.predictions_path,
    )

    all_metrics = {'rmse': deterministic.RMSE(), 'mse': deterministic.MSE()}
    aggregator = aggregation.Aggregator(reduce_dims=[])

    # Compute expected aggregation state directly
    statistics = metrics_base.compute_unique_statistics_for_all_metrics(
        all_metrics,
        prediction_loader.load_chunk(init_times, lead_times),
        target_loader.load_chunk(init_times, lead_times),
    )
    direct_agg_state = aggregator.aggregate_statistics(statistics)

    results_path = self.create_tempdir('unaggregated_agg_state.zarr').full_path
    custom_attrs = {'custom_attr': 'test_val'}
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregator,
          aggregation_state_out_path=results_path,
          attrs=custom_attrs,
      )

    pipeline_ds = xr.open_zarr(results_path).compute()
    self.assertEqual(dict(pipeline_ds.attrs), custom_attrs)
    pipeline_agg_state = aggregation.AggregationState.from_dataset(pipeline_ds)

    def _transpose_to_leading_time_dims(agg_state):
      def _tr(da):
        dim_order = [d for d in ('init_time', 'lead_time') if d in da.dims] + [
            d for d in da.dims if d not in ('init_time', 'lead_time')
        ]
        return da.transpose(*dim_order)

      return aggregation.AggregationState(
          sum_weighted_statistics=xarray_tree.map_structure(
              _tr, agg_state.sum_weighted_statistics
          ),
          sum_weights=xarray_tree.map_structure(_tr, agg_state.sum_weights),
      )

    # The pipeline outputs the aggregation state with init_time and lead_time
    # dimensions transposed to the first two dimensions. Apply the same to the
    # directly computed aggregation state for comparison.
    direct_agg_state = _transpose_to_leading_time_dims(direct_agg_state)

    xarray_tree.map_structure(
        lambda x, y: xr.testing.assert_allclose(
            x, y.transpose(*x.dims), atol=1e-5
        ),
        (
            direct_agg_state.sum_weighted_statistics,
            direct_agg_state.sum_weights,
        ),
        (
            pipeline_agg_state.sum_weighted_statistics,
            pipeline_agg_state.sum_weights,
        ),
    )

  @parameterized.parameters(
      {
          'reduce_dims': ['init_time', 'latitude', 'longitude'],
          'lead_time_chunk_size': 1,
      },
      {'reduce_dims': ['init_time'], 'lead_time_chunk_size': 1},
      {'reduce_dims': ['init_time'], 'lead_time_chunk_size': None},
  )
  def test_define_pipeline_chunk_metrics_by_lead_time(
      self, reduce_dims, lead_time_chunk_size
  ):
    """Test define_pipeline with chunk_metrics_by_lead_time=True matches direct metrics."""
    init_times = self.predictions.time.values
    lead_times = self.predictions.prediction_timedelta.values

    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=lead_time_chunk_size,
    )

    # We'll check that this additional coordinate of lead time is dropped.
    # This happens because the template is constructed from a single lead time
    # chunk, so it doesn't contain these coords, and attempting to write them
    # to zarr would result in a ValueError if it isn't dropped.
    preds_with_aux_coord = self.predictions.assign_coords(
        lead_time_secs=(
            'prediction_timedelta',
            self.predictions.prediction_timedelta.dt.total_seconds().values,
        )
    )
    pred_loader = xarray_loaders.PredictionsFromXarray(ds=preds_with_aux_coord)
    target_loader = xarray_loaders.TargetsFromXarray(self.targets_path)
    all_metrics = {'rmse': deterministic.RMSE(), 'mse': deterministic.MSE()}
    aggregator = aggregation.Aggregator(reduce_dims=reduce_dims)

    # Compute results directly:
    statistics = metrics_base.compute_unique_statistics_for_all_metrics(
        all_metrics,
        pred_loader.load_chunk(init_times, lead_times),
        target_loader.load_chunk(init_times, lead_times),
    )
    direct_aggregation_state = aggregator.aggregate_statistics(statistics)
    direct_metrics = direct_aggregation_state.metric_values(
        all_metrics
    ).compute()

    results_path = self.create_tempdir('streamed_metrics.zarr').full_path
    custom_attrs = {'custom_attr': 'test_val'}
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          pred_loader,
          target_loader,
          all_metrics,
          aggregator,
          out_path=results_path,
          chunk_metrics_by_lead_time=True,
          attrs=custom_attrs,
      )

    pipeline_ds = xr.open_zarr(results_path).compute()
    self.assertEqual(dict(pipeline_ds.attrs), custom_attrs)
    self.assertNotIn('lead_time_secs', pipeline_ds.coords)
    direct_metrics = direct_metrics.drop_vars('lead_time_secs')

    for var in direct_metrics.data_vars:
      xr.testing.assert_allclose(
          direct_metrics[var],
          pipeline_ds[var].transpose(*direct_metrics[var].dims),
          atol=1e-5,
      )

  def test_define_pipeline_chunk_metrics_by_lead_time_multiple_aggregators(
      self,
  ):
    """Test define_pipeline with chunk_metrics_by_lead_time=True and multiple aggregators."""
    init_times = self.predictions.time.values
    lead_times = self.predictions.prediction_timedelta.values

    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )

    pred_loader = xarray_loaders.PredictionsFromXarray(self.predictions_path)
    target_loader = xarray_loaders.TargetsFromXarray(self.targets_path)
    all_metrics = {'rmse': deterministic.RMSE(), 'mse': deterministic.MSE()}
    aggregators = {
        'spatial': aggregation.Aggregator(reduce_dims=['init_time']),
        'global': aggregation.Aggregator(
            reduce_dims=['init_time', 'latitude', 'longitude']
        ),
    }

    statistics = metrics_base.compute_unique_statistics_for_all_metrics(
        all_metrics,
        pred_loader.load_chunk(init_times, lead_times),
        target_loader.load_chunk(init_times, lead_times),
    )

    base_dir = self.create_tempdir('multi_agg_metrics').full_path
    out_paths = {
        'spatial': f'{base_dir}/spatial.zarr',
        'global': f'{base_dir}/global.zarr',
    }

    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          pred_loader,
          target_loader,
          all_metrics,
          aggregators,
          out_path=out_paths,
          chunk_metrics_by_lead_time=True,
      )

    for agg_name, agg in aggregators.items():
      direct_metrics = (
          agg.aggregate_statistics(statistics)
          .metric_values(all_metrics)
          .compute()
      )
      pipeline_ds = xr.open_zarr(out_paths[agg_name]).compute()
      for var in direct_metrics.data_vars:
        xr.testing.assert_allclose(
            direct_metrics[var],
            pipeline_ds[var].transpose(*direct_metrics[var].dims),
            atol=1e-5,
        )

  def test_define_pipeline_unreduced_agg_state_with_spatial_coarsening(
      self,
  ):
    """Test define_pipeline with spatial coarsening on Aggregator."""
    init_times = self.predictions.time.values
    lead_times = self.predictions.prediction_timedelta.values

    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )

    target_loader = xarray_loaders.TargetsFromXarray(
        path=self.targets_path,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=self.predictions_path,
    )

    all_metrics = {'rmse': deterministic.RMSE(), 'mse': deterministic.MSE()}
    target_spatial_resolution = 20.0
    aggregator = aggregation.Aggregator(
        reduce_dims=[], target_spatial_resolution=target_spatial_resolution
    )

    # Compute expected aggregation state directly (which applies spatial
    # coarsening)
    statistics = metrics_base.compute_unique_statistics_for_all_metrics(
        all_metrics,
        prediction_loader.load_chunk(init_times, lead_times),
        target_loader.load_chunk(init_times, lead_times),
    )
    direct_agg_state = aggregator.aggregate_statistics(statistics)
    direct_ds = direct_agg_state.to_dataset()
    # The pipeline outputs the aggregation state with init_time and lead_time
    # dimensions transposed to the first two dimensions. Apply the same to the
    # directly computed aggregation state for comparison.
    direct_ds = direct_ds.transpose('init_time', 'lead_time', ...)

    results_path = self.create_tempdir('coarsened_agg_state.zarr').full_path
    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregator,
          aggregation_state_out_path=results_path,
      )

    pipeline_ds = xr.open_zarr(results_path).compute()

    # Verify spatial dimensions have been coarsened to target_spatial_resolution
    # (native 10.0 deg -> 20.0 deg yields window size 2).
    orig_lat_size = self.predictions.sizes['latitude']
    orig_lon_size = self.predictions.sizes['longitude']
    expected_lat_size = orig_lat_size // 2
    expected_lon_size = orig_lon_size // 2
    self.assertEqual(pipeline_ds.sizes['latitude'], expected_lat_size)
    self.assertEqual(pipeline_ds.sizes['longitude'], expected_lon_size)

    xr.testing.assert_allclose(pipeline_ds, direct_ds)

  def test_define_unreduced_pipeline_multiple_aggregators(
      self,
  ):
    """Test define_pipeline outputs valid unaggregated AggregationState Zarrs for multiple aggregators."""
    init_times = self.predictions.time.values
    lead_times = self.predictions.prediction_timedelta.values

    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )

    target_loader = xarray_loaders.TargetsFromXarray(
        path=self.targets_path,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=self.predictions_path,
    )

    all_metrics = {'rmse': deterministic.RMSE(), 'mse': deterministic.MSE()}
    aggregators = {
        'unreduced': aggregation.Aggregator(reduce_dims=[]),
        'coarsened': aggregation.Aggregator(
            reduce_dims=[], target_spatial_resolution=20.0
        ),
    }

    # Compute expected aggregation state directly for each aggregator.
    statistics = metrics_base.compute_unique_statistics_for_all_metrics(
        all_metrics,
        prediction_loader.load_chunk(init_times, lead_times),
        target_loader.load_chunk(init_times, lead_times),
    )

    base_dir = self.create_tempdir('multi_agg_unreduced').full_path
    out_paths = {
        'unreduced': f'{base_dir}/unreduced.zarr',
        'coarsened': f'{base_dir}/coarsened.zarr',
    }

    with test_pipeline.TestPipeline() as root:
      beam_pipeline.define_pipeline(
          root,
          times,
          prediction_loader,
          target_loader,
          all_metrics,
          aggregators,
          aggregation_state_out_path=out_paths,
      )

    for agg_name, agg in aggregators.items():
      direct_ds = (
          agg.aggregate_statistics(statistics)
          .to_dataset()
          .transpose('init_time', 'lead_time', ...)
      )
      pipeline_ds = xr.open_zarr(out_paths[agg_name]).compute()
      xr.testing.assert_allclose(pipeline_ds, direct_ds)

  def test_atomic_write_dir_success(self):
    target_dir = os.path.join(self.create_tempdir().full_path, 'test_dir')
    with beam_utils.atomic_write_dir(target_dir) as tmp_dir:
      self.assertTrue(tmp_dir.startswith(os.path.dirname(target_dir)))
      self.assertFalse(os.path.exists(target_dir))
      with open(os.path.join(tmp_dir, 'sample.txt'), 'w') as f:
        f.write('hello world')
      self.assertTrue(os.path.exists(os.path.join(tmp_dir, 'sample.txt')))

    self.assertTrue(os.path.exists(target_dir))
    with open(os.path.join(target_dir, 'sample.txt'), 'r') as f:
      self.assertEqual(f.read(), 'hello world')
    self.assertFalse(os.path.exists(tmp_dir))

  def test_atomic_write_dir_failure_cleans_up(self):
    """Tests that a mid-write failure cleans up temporary data and re-raises."""
    target_dir = os.path.join(self.create_tempdir().full_path, 'fail_dir')
    tmp_path_holder = []

    def _write_and_fail():
      with beam_utils.atomic_write_dir(target_dir) as tmp_dir:
        tmp_path_holder.append(tmp_dir)
        with open(os.path.join(tmp_dir, 'partial.txt'), 'w') as f:
          f.write('partial data')
        raise RuntimeError('Worker crashed')

    self.assertRaises(RuntimeError, _write_and_fail)
    self.assertFalse(os.path.exists(tmp_path_holder[0]))
    self.assertFalse(os.path.exists(target_dir))

  def test_atomic_write_dir_target_already_exists_abandons_temporary(self):
    target_dir = os.path.join(self.create_tempdir().full_path, 'existing_dir')
    os.makedirs(target_dir)
    with open(os.path.join(target_dir, 'original.txt'), 'w') as f:
      f.write('original content')

    with beam_utils.atomic_write_dir(target_dir) as tmp_dir:
      with open(os.path.join(tmp_dir, 'new.txt'), 'w') as f:
        f.write('redundant worker output')

    # The existing target directory should be preserved intact
    self.assertTrue(os.path.exists(os.path.join(target_dir, 'original.txt')))
    self.assertFalse(os.path.exists(os.path.join(target_dir, 'new.txt')))
    self.assertFalse(os.path.exists(tmp_dir))

  def test_atomic_write_dir_non_exists_error_reraises_even_if_target_exists(
      self,
  ):
    """Confirms running out of space is re-raised even if target exists."""
    target_dir = os.path.join(self.create_tempdir().full_path, 'existing_dir')
    os.makedirs(target_dir)
    tmp_path_holder = []

    fs, _ = beam_utils.fsspec.core.url_to_fs(target_dir)

    def _run_with_disk_full():
      with mock.patch.object(
          fs,
          'mv',
          side_effect=OSError(errno.ENOSPC, 'No space left on device'),
      ):
        with beam_utils.atomic_write_dir(target_dir) as tmp_dir:
          tmp_path_holder.append(tmp_dir)
          with open(os.path.join(tmp_dir, 'new.txt'), 'w') as f:
            f.write('partial data')

    with self.assertRaises(OSError) as cm:
      _run_with_disk_full()
    self.assertEqual(cm.exception.errno, errno.ENOSPC)
    self.assertFalse(os.path.exists(tmp_path_holder[0]))

  def test_write_dataset_zarr(self):
    ds = xr.Dataset(
        {'var1': (('x', 'y'), np.arange(6, dtype=np.float32).reshape(2, 3))},
        coords={'x': [0, 1], 'y': [10, 20, 30]},
        attrs={'some_attr': 'should_be_dropped'},
    )
    zarr_path = os.path.join(self.create_tempdir().full_path, 'output.zarr')
    beam_pipeline.write_dataset(ds, zarr_path, zarr_chunks={'x': 1, 'y': 2})

    self.assertTrue(os.path.exists(zarr_path))
    loaded = xr.open_zarr(zarr_path).compute()
    self.assertNotIn('some_attr', loaded.attrs)
    xr.testing.assert_allclose(loaded, ds.drop_attrs())

  @parameterized.parameters('nc', 'zarr')
  def test_write_dataset_attrs(self, ext):
    da = xr.DataArray(
        np.arange(6, dtype=np.float32).reshape(2, 3),
        dims=('x', 'y'),
        attrs={'var_attr': 'should_be_dropped'},
    )
    ds = xr.Dataset(
        {'var1': da},
        coords={'x': [0, 1], 'y': [10, 20, 30]},
        attrs={'some_attr': 'should_be_dropped'},
    )
    out_path = os.path.join(self.create_tempdir().full_path, f'output.{ext}')
    custom_attrs = {'xid': 12345, 'wid': 1, 'model_slug': 'fgn_test'}
    beam_pipeline.write_dataset(ds, out_path, attrs=custom_attrs)

    loaded = (
        xr.open_zarr(out_path).compute()
        if ext == 'zarr'
        else xr.open_dataset(out_path).compute()
    )
    self.assertNotIn('some_attr', loaded.attrs)
    self.assertNotIn('var_attr', loaded['var1'].attrs)
    self.assertEqual(dict(loaded.attrs), custom_attrs)

  @parameterized.named_parameters(
      dict(
          testcase_name='standard',
          chunk_metrics_by_lead_time=False,
          agg_state_zarr=False,
      ),
      dict(
          testcase_name='agg_state_zarr',
          chunk_metrics_by_lead_time=False,
          agg_state_zarr=True,
      ),
      dict(
          testcase_name='chunk_metrics_by_lead_time',
          chunk_metrics_by_lead_time=True,
          agg_state_zarr=False,
      ),
  )
  def test_pipeline_allow_prediction_mask(
      self, chunk_metrics_by_lead_time, agg_state_zarr
  ):
    init_times = self.predictions.time.values
    lead_times = self.predictions.prediction_timedelta.values
    times = time_chunks.TimeChunks(
        init_times,
        lead_times,
        init_time_chunk_size=1,
        lead_time_chunk_size=1,
    )
    prediction_loader = xarray_loaders.PredictionsFromXarray(
        path=self.predictions_path,
        add_nan_mask=True,
    )
    target_loader = xarray_loaders.TargetsFromXarray(path=self.targets_path)
    all_metrics = {'rmse': deterministic.RMSE()}
    aggregator = aggregation.Aggregator(
        reduce_dims=['init_time', 'latitude', 'longitude'],
        masked=True,
    )

    def _run(allow_prediction_mask: bool):
      if chunk_metrics_by_lead_time:
        out_path = os.path.join(self.create_tempdir().full_path, 'metrics.zarr')
      else:
        out_path = self.create_tempfile('metrics.nc').full_path
      if agg_state_zarr:
        agg_state_path = os.path.join(
            self.create_tempdir().full_path, 'agg_state.zarr'
        )
      else:
        agg_state_path = None
      with test_pipeline.TestPipeline() as root:
        beam_pipeline.define_pipeline(
            root,
            times,
            prediction_loader,
            target_loader,
            all_metrics,
            aggregator,
            out_path=out_path,
            aggregation_state_out_path=agg_state_path,
            chunk_metrics_by_lead_time=chunk_metrics_by_lead_time,
            allow_prediction_mask=allow_prediction_mask,
        )

    # PrismRunner (used by OSS Beam DirectRunner) wraps worker ValueErrors in
    # RuntimeError, whereas template-building paths raise ValueError directly.
    with self.assertRaisesRegex(
        (ValueError, RuntimeError), 'allow_prediction_mask=False'
    ):
      _run(allow_prediction_mask=False)

    _run(allow_prediction_mask=True)


class CombiningSumTest(absltest.TestCase):

  def test_merge_empty_or_all_none_returns_none(self):
    combine_fn = beam_utils.CombiningSum()
    self.assertIsNone(combine_fn.merge_accumulators(iter([])))
    self.assertIsNone(combine_fn.merge_accumulators(iter([None, None])))

  def test_merge_single_accumulator(self):
    combine_fn = beam_utils.CombiningSum()
    a = xr.DataArray(
        np.array([1.0, 2.0], dtype=np.float32), dims=['x'], coords={'x': [0, 1]}
    )
    merged = combine_fn.merge_accumulators(iter([None, a, None]))
    self.assertIsNotNone(merged)
    xr.testing.assert_identical(merged, a)

  def test_add_input_and_merge_do_not_mutate_inputs(self):
    combine_fn = beam_utils.CombiningSum()
    a = xr.DataArray(
        np.array([1.0, 2.0], dtype=np.float32), dims=['x'], coords={'x': [0, 1]}
    )
    b = xr.DataArray(
        np.array([3.0, 4.0], dtype=np.float32), dims=['x'], coords={'x': [0, 1]}
    )
    a_orig, b_orig = a.copy(deep=True), b.copy(deep=True)

    acc = combine_fn.create_accumulator()
    acc = combine_fn.add_input(acc, a)
    acc = combine_fn.add_input(acc, b)
    merged = combine_fn.merge_accumulators(iter([None, a, b, acc, None]))
    output = combine_fn.extract_output(merged)

    xr.testing.assert_identical(
        output,
        xr.DataArray(
            np.array([8.0, 12.0], dtype=np.float32),
            dims=['x'],
            coords={'x': [0, 1]},
        ),
    )
    xr.testing.assert_identical(a, a_orig)
    xr.testing.assert_identical(b, b_orig)


if __name__ == '__main__':
  absltest.main()
