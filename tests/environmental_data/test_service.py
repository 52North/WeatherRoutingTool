import os
from datetime import datetime

import astropy.units as u
import numpy as np
import pytest
import xarray as xr

from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.environmental_data.files import open_environmental_file
from WeatherRoutingTool.environmental_data.interface import Coverage, VariableRequest
from WeatherRoutingTool.environmental_data.providers import FileProvider, SyntheticProvider
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService, resolve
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
    """
    lat, lon, time = _points()
    env = file_service.sample(WIND + WAVES, lat, lon, time)
    assert isinstance(env, EnvironmentAlongRoute)

    ds = open_environmental_file(WEATHER_FILE, lazy=False)
    expected = ds[WIND + WAVES].sel(latitude=xr.DataArray(lat, dims='point'),
                                    longitude=xr.DataArray(lon, dims='point'),
                                    time=xr.DataArray(time, dims='point'), method='nearest')
    for name in WIND + WAVES:
        np.testing.assert_array_equal(env[name].value, expected[name].values)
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
