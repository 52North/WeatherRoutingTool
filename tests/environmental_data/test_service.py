import os
from datetime import datetime

import astropy.units as u
import numpy as np
import pytest
import xarray as xr

from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.environmental_data.files import open_environmental_file
from WeatherRoutingTool.environmental_data.interface import Coverage, EnvironmentalDataProvider, VariableRequest
from WeatherRoutingTool.environmental_data.providers import FileProvider, SyntheticProvider
from WeatherRoutingTool.environmental_data.service import NEAREST_VALID_CELLS, EnvironmentalDataService, resolve
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError
from WeatherRoutingTool.utils.maps import Map

DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
WEATHER_FILE = os.path.join(DATA, 'reduced_testdata_weather.nc')
DEPTH_FILE = os.path.join(DATA, 'reduced_testdata_depth.nc')

WIND = ['eastward_wind', 'northward_wind']
WAVES = ['sea_surface_wave_significant_height', 'sea_surface_wave_from_direction']


@pytest.fixture(scope='module')
def file_service():
    service = EnvironmentalDataService(FileProvider(WEATHER_FILE, DEPTH_FILE))
    service.request(WIND + WAVES, 'ship')
    service.request(['water_depth'], 'constraint WaterDepth')
    service.setup()
    return service


def _points(n=50, seed=1):
    rng = np.random.default_rng(seed)
    lat = rng.uniform(54.1, 54.95, n)
    lon = rng.uniform(13.1, 13.95, n)
    time = np.datetime64('2023-07-20T10') + rng.integers(0, 27 * 60, n).astype('timedelta64[m]')
    return lat, lon, time


def test_resolve_reports_missing_variables_with_requester():
    """
    Test that every variable that is not available is named together with all modules that requested it.
    """
    provider = FileProvider(WEATHER_FILE)
    requests = [VariableRequest('eastward_wind', 'ship'), VariableRequest('sea_floor_depth', 'constraint WaterDepth'),
                VariableRequest('sea_floor_depth', 'graphics')]
    with pytest.raises(WRTEnvironmentalDataError) as error:
        resolve(requests, [provider])
    assert "'sea_floor_depth' required by constraint WaterDepth, graphics" in str(error.value)
    assert "'file'" in str(error.value)
    assert resolve(requests[:1], [provider]) == {'eastward_wind': provider}


def test_service_setup_loads_requested_variables_only(file_service):
    """
    Test that the requested variables (also by alias) are loaded once and that others cannot be queried.
    """
    assert file_service.requested_variables == WIND + WAVES + ['sea_floor_depth']
    assert file_service.is_set_up
    with pytest.raises(WRTEnvironmentalDataError, match='have not been requested'):
        file_service.field('surface_temperature')
    with pytest.raises(WRTEnvironmentalDataError, match='after the setup'):
        file_service.request(['surface_temperature'], 'late module')
    file_service.request(['eastward_wind'], 'late module')  # already loaded


def test_service_query_before_setup():
    """
    Test that queries before the setup fail, while the coverage is already known from the provider.
    """
    service = EnvironmentalDataService(FileProvider(WEATHER_FILE))
    service.request(WIND, 'ship')
    with pytest.raises(WRTEnvironmentalDataError, match='has not been set up'):
        service.field('eastward_wind')
    assert service.coverage().time_start == datetime(2023, 7, 20, 10)


def test_sample_nearest_matches_xarray_selection(file_service):
    """
    Test that nearest-neighbour sampling gives the same values as the vectorised selection used by the ship models.
    Where the nearest cell has no value, the wave variables (missing-data policy 'nearest_valid') get the value of a
    nearby cell instead.
    """
    lat, lon, time = _points()
    env = file_service.sample(WIND + WAVES, lat, lon, time)
    assert isinstance(env, EnvironmentAlongRoute)

    ds = open_environmental_file(WEATHER_FILE, lazy=False)
    expected = ds[WIND + WAVES].sel(latitude=xr.DataArray(lat, dims='point'),
                                    longitude=xr.DataArray(lon, dims='point'),
                                    time=xr.DataArray(time, dims='point'), method='nearest')
    for name in WIND + WAVES:
        valid = ~np.isnan(expected[name].values)
        np.testing.assert_array_equal(env[name].value[valid], expected[name].values[valid])
    # cells near the coast are filled, points further inland (Rügen) stay NaN
    n_nan_nearest = np.isnan(expected['sea_surface_wave_significant_height'].values).sum()
    n_nan_sampled = np.isnan(env['sea_surface_wave_significant_height'].value).sum()
    assert n_nan_sampled < n_nan_nearest
    assert env['eastward_wind'].unit == u.m / u.s
    assert env['sea_surface_wave_from_direction'].unit == u.deg
    ds.close()


def test_sample_keeps_shape_and_mixes_static_and_dynamic(file_service):
    """
    Test that the values have the shape of the input and static variables are sampled without time.
    """
    lat, lon, time = _points(12)
    env = file_service.sample(['eastward_wind'], lat.reshape(3, 4), lon.reshape(3, 4), time.reshape(3, 4))
    assert env['eastward_wind'].shape == (3, 4)

    depth = file_service.sample(['sea_floor_depth'], [52.0, 51.5], [2.5, 2.1])
    assert depth['sea_floor_depth'].shape == (2,)
    with pytest.raises(WRTEnvironmentalDataError, match='depend on time'):
        file_service.sample(['eastward_wind'], lat, lon)


def test_sample_linear_matches_xarray_interp(file_service):
    """
    Test that linear sampling gives the values of xarray's linear interpolation, in space and in space and time, and
    NaN outside the data.
    """
    depth = open_environmental_file(DEPTH_FILE, lazy=False)
    lat = np.array([51.2, 52.33, 52.9, 60.0])
    lon = np.array([2.1, 2.77, 2.95, 2.5])
    sampled = file_service.sample(['sea_floor_depth'], lat, lon, method='linear')['sea_floor_depth'].value
    expected = depth['sea_floor_depth'].interp(latitude=xr.DataArray(lat, dims='p'),
                                               longitude=xr.DataArray(lon, dims='p')).values
    np.testing.assert_allclose(sampled[:3], expected[:3], rtol=1e-6)
    assert np.isnan(sampled[3])
    depth.close()

    weather = open_environmental_file(WEATHER_FILE, lazy=False)
    lat, lon, time = _points(20)
    sampled = file_service.sample(['eastward_wind'], lat, lon, time, method='linear')['eastward_wind'].value
    expected = weather['eastward_wind'].interp(latitude=xr.DataArray(lat, dims='p'),
                                               longitude=xr.DataArray(lon, dims='p'),
                                               time=xr.DataArray(time, dims='p')).values
    np.testing.assert_allclose(sampled, expected, rtol=1e-5)
    weather.close()


def test_sample_linear_does_not_copy_the_data(file_service):
    """
    Test that the interpolator of linear sampling uses the float32 data of the dataset instead of a float64 copy
    (which would double the memory of the grid), while the sampled values are float64.
    """
    sampled = file_service.sample(['sea_floor_depth'], [52.33], [2.77], method='linear')['sea_floor_depth'].value
    data = file_service._datasets['sea_floor_depth']['sea_floor_depth'].values
    interpolator = file_service._interpolators['sea_floor_depth'][0]
    assert data.dtype == np.float32
    assert np.shares_memory(interpolator.values, data)
    assert sampled.dtype == np.float64


def test_sample_unknown_method(file_service):
    with pytest.raises(WRTEnvironmentalDataError, match="Unknown sampling method"):
        file_service.sample(['sea_floor_depth'], [52.0], [2.5], method='cubic')


def test_field_and_coverage(file_service):
    """
    Test that a field is returned with canonical name and unit, optionally at the nearest time step, and that the
    coverage of variables on different grids is their intersection.
    """
    field = file_service.field('eastward_wind', time=datetime(2023, 7, 20, 11, 40))
    assert field.dims == ('latitude', 'longitude')
    assert field['time'].values == np.datetime64('2023-07-20T13')
    assert field.attrs['units'] == 'm / s'
    assert file_service.field('water_depth').name == 'sea_floor_depth'

    weather = file_service.coverage(WIND)
    assert weather.time_start == datetime(2023, 7, 20, 10)
    depth = file_service.coverage(['sea_floor_depth'])
    assert depth.time_start is None
    assert file_service.coverage() == weather.intersection(depth)


def test_setup_checks_required_coverage():
    """
    Test that the setup fails if a requested variable does not cover the area and time range of the routing; static
    variables are only checked for the area. The error names the variables and their coverage.
    """
    provider = FileProvider(WEATHER_FILE, DEPTH_FILE)
    weather, depth = provider.coverage('eastward_wind'), provider.coverage('sea_floor_depth')
    area = weather.intersection(depth)
    inside = Coverage(area.lat_min + 0.1, area.lat_max - 0.1, area.lon_min + 0.1, area.lon_max - 0.1,
                      weather.time_start, weather.time_end)

    def service(required):
        result = EnvironmentalDataService(provider, required_coverage=required)
        result.request(WIND + ['sea_floor_depth'], 'test')
        return result

    service(inside).setup()

    too_late = Coverage(inside.lat_min, inside.lat_max, inside.lon_min, inside.lon_max, weather.time_start,
                        datetime(2030, 1, 1))
    with pytest.raises(WRTEnvironmentalDataError, match="does not cover the area and time range") as excinfo:
        service(too_late).setup()
    assert f"eastward_wind, northward_wind only cover {weather}" in str(excinfo.value)
    assert 'sea_floor_depth' not in str(excinfo.value)

    too_large = Coverage(inside.lat_min, inside.lat_max + 10, inside.lon_min, inside.lon_max)
    with pytest.raises(WRTEnvironmentalDataError) as excinfo:
        service(too_large).setup()
    assert 'eastward_wind' in str(excinfo.value) and 'sea_floor_depth' in str(excinfo.value)


def test_service_with_synthetic_provider():
    """
    Test the service with synthetic data: constant values are sampled with the catalogue units.
    """
    provider = SyntheticProvider(Map(50, 0, 51, 1), datetime(2025, 1, 1), datetime(2025, 1, 2), coord_res=0.25,
                                 var_dict={'VHM0': 1.5}, sea_floor_depth=30)
    service = EnvironmentalDataService(provider)
    service.request(['sea_surface_wave_significant_height', 'sea_floor_depth'], 'test')
    service.setup()
    env = service.sample(['sea_surface_wave_significant_height', 'sea_floor_depth'], [50.3, 50.8], [0.2, 0.9],
                         np.array(['2025-01-01T05', '2025-01-01T20'], dtype='datetime64[ns]'))
    assert env['sea_surface_wave_significant_height'].to_value(u.m) == pytest.approx([1.5, 1.5])
    assert env['sea_floor_depth'].to_value(u.m) == pytest.approx([30, 30])
    assert service.coverage() == Coverage(50, 51, 0, 1, datetime(2025, 1, 1), datetime(2025, 1, 2))


def test_service_without_provider():
    """
    Test that a service without provider can be set up without requests, but rejects requested variables.
    """
    service = EnvironmentalDataService(None)
    service.setup()
    assert service.is_set_up

    service = EnvironmentalDataService(None)
    service.request(['eastward_wind'], 'ship')
    with pytest.raises(WRTEnvironmentalDataError, match="No environmental data provider configured: "
                                                        "'eastward_wind' required by ship"):
        service.setup()


def test_service_with_more_than_one_provider():
    provider = FileProvider(WEATHER_FILE)
    with pytest.raises(WRTEnvironmentalDataError, match='At most one'):
        EnvironmentalDataService([provider, provider])


# ---------------------------------------------------------------------------------------------------------------------
# missing-data policy and circular variables
# ---------------------------------------------------------------------------------------------------------------------
class _DatasetProvider(EnvironmentalDataProvider):
    """Provider of an in-memory canonical dataset."""
    name = 'memory'

    def __init__(self, ds):
        self.ds = ds

    def available_variables(self):
        return set(self.ds.data_vars)

    def coverage(self, variable):
        return Coverage.from_dataset(self.ds)

    def load(self, variables):
        return [self.ds[list(variables)]]


def _grid_dataset(values, name, times=1, units='m'):
    """Canonical dataset on a 1° grid (latitude 50…, longitude 0…) with the same field at every time step."""
    values = np.asarray(values, dtype='float32')
    lat = 50.0 + np.arange(values.shape[0])
    lon = 0.0 + np.arange(values.shape[1])
    time = np.datetime64('2025-01-01T00', 'ns') + np.arange(times) * np.timedelta64(3, 'h')
    data = np.repeat(values[None], times, axis=0)
    return xr.Dataset({name: (('time', 'latitude', 'longitude'), data, {'units': units})},
                      coords={'time': time, 'latitude': lat, 'longitude': lon})


def _service(ds, required_coverage=None):
    service = EnvironmentalDataService(_DatasetProvider(ds), required_coverage=required_coverage)
    service.request(list(ds.data_vars), 'test')
    service.setup()
    return service


def test_nearest_valid_takes_nearest_cell_with_value():
    """
    Test that a point whose nearest cell is NaN (e.g. a land cell of ocean data) gets the value of the nearest cell
    with a value, and that points without a value within NEAREST_VALID_CELLS cells stay NaN.
    """
    n = 2 * NEAREST_VALID_CELLS + 6
    values = np.full((n, n), np.nan)
    values[:, 0] = 1.0  # "sea" in the first column, everything else "land"
    values[0, 0] = 2.0
    service = _service(_grid_dataset(values, 'sea_surface_wave_significant_height'))
    time = np.full(4, np.datetime64('2025-01-01T00'))
    # nearest cells: (50.4, 1.2) -> lat 50, lon 1 (NaN), nearest valid (50, 0) = 2.0;
    # (53.1, 1.4) -> lat 53, lon 1 (NaN), nearest valid (53, 0) = 1.0; (51, 0) has a value; (51, n-1) is too far
    lat = np.array([50.4, 53.1, 51.0, 51.0])
    lon = np.array([1.2, 1.4, 0.0, n - 1.0])
    sampled = service.sample(['wave_height'], lat, lon, time)['sea_surface_wave_significant_height'].value
    np.testing.assert_array_equal(sampled[:3], [2.0, 1.0, 1.0])
    assert np.isnan(sampled[3])
    # fields are not filled
    assert np.isnan(service.field('wave_height').values).sum() == np.isnan(values).sum()


def test_nearest_valid_also_applies_to_linear_sampling():
    """Test that linear sampling falls back to the nearest cell with a value where the interpolation gives NaN."""
    values = np.array([[1.0, np.nan], [1.0, np.nan]])
    service = _service(_grid_dataset(values, 'sea_surface_wave_significant_height', times=2))
    time = np.array([np.datetime64('2025-01-01T01')])
    sampled = service.sample(['wave_height'], [50.5], [0.8], time, method='linear')
    assert sampled['sea_surface_wave_significant_height'].value[0] == pytest.approx(1.0)


def test_missing_policy_error_at_setup():
    """
    Test that a variable that must never be missing (wind) is checked at setup within the required coverage (widened
    by one grid cell), and that a NaN outside it is accepted.
    """
    values = np.zeros((6, 6))
    values[5, 5] = np.nan
    ds = _grid_dataset(values, 'eastward_wind', times=2, units='m s-1')
    inside = Coverage(50, 54, 0, 4, datetime(2025, 1, 1), datetime(2025, 1, 1, 3))
    with pytest.raises(WRTEnvironmentalDataError, match="'eastward_wind' has 2 missing values"):
        _service(ds, required_coverage=inside)
    outside = Coverage(50, 53, 0, 3, datetime(2025, 1, 1), datetime(2025, 1, 1, 3))
    _service(ds, required_coverage=outside)


def test_missing_policy_error_when_sampling():
    """Test that a NaN of a variable that must never be missing raises an error when it is sampled."""
    values = np.zeros((3, 3))
    values[2, 2] = np.nan  # outside the required coverage (widened by one cell), so accepted at setup
    service = _service(_grid_dataset(values, 'eastward_wind', units='m s-1'),
                       required_coverage=Coverage(50, 50, 0, 0, datetime(2025, 1, 1), datetime(2025, 1, 1)))
    time = np.array([np.datetime64('2025-01-01T00')])
    service.sample(['eastward_wind'], [50.0], [0.0], time)
    with pytest.raises(WRTEnvironmentalDataError, match="'eastward_wind' is missing at 1 of 1 points"):
        service.sample(['eastward_wind'], [52.0], [2.0], time)


def test_missing_policy_nan_is_passed_on(file_service):
    """Test that the depth (missing-data policy 'nan') is NaN outside the data."""
    depth = file_service.sample(['sea_floor_depth'], [60.0], [2.5], method='linear')['sea_floor_depth']
    assert np.isnan(depth.value[0])


@pytest.mark.parametrize("directions,expected", [((350.0, 10.0), 0.0), ((90.0, 180.0), 135.0), ((300.0, 0.0), 330.0)])
def test_linear_sampling_of_circular_variables(directions, expected):
    """Test that angles are interpolated on the circle, not linearly across 0°/360°."""
    values = np.array([[directions[0], directions[1]], [directions[0], directions[1]]])
    service = _service(_grid_dataset(values, 'sea_surface_wave_from_direction', units='degree'))
    time = np.array([np.datetime64('2025-01-01T00')])
    sampled = service.sample(['wave_direction'], [50.5], [0.5], time, method='linear')
    value = sampled['sea_surface_wave_from_direction'].value[0]
    assert value == pytest.approx(expected, abs=1e-4) or value == pytest.approx(expected + 360, abs=1e-4)
