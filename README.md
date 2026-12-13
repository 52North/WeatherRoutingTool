# Weather Routing Tool (WRT)

A tool to perform optimization of ship routes based on fuel consumption in different weather conditions.

Documentation: https://52north.github.io/WeatherRoutingTool/

Introduction: [WRT-sandbox](https://github.com/52North/WRT-sandbox) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/52North/WRT-sandbox.git/HEAD?urlpath=%2Fdoc%2Ftree%2FNotebooks/execute-WRT.ipynb)

QGIS Plugin for configuration and visualization: https://github.com/52North/WRT-QGIS

## Installation

The package is installed with `pip`. By default a full installation pulls in a
large number of scientific and geospatial dependencies. The dependency set is
split into a core group (always installed) and several optional groups so you
can install only what you need.

### Default installation

```bash
pip install .
```

This installs the package together with the core runtime dependencies listed
in `requirements.txt`.

### Optional dependency groups

Additional dependencies are grouped by feature and can be installed on top of
the core package:

| Extra | Dependencies | Used for |
|---|---|---|
| `viz` | matplotlib, seaborn | plotting and visualisation |
| `geo` | cartopy, geopandas, shapely, geographiclib, global_land_mask | geospatial data handling |
| `data` | xarray, dask, datacube, netcdf4 | large scientific datasets |
| `download` | maridatadownloader, boto3 | downloading environmental data |
| `genetic` | pymoo, scikit-image | genetic algorithm optimisation |
| `test` | pytest, flake8, pytest-plt, psycopg2 | running the test suite |
| `all` | everything above | full installation |

Examples:

```bash
# install plotting support on top of the core package
pip install ".[viz]"

# install everything needed for development and testing
pip install ".[all,test]"
```

### Running tests

```bash
# with the test extra installed
python -m pytest tests
```

## Funding

|                                                                                      Project/Logo                                                                                      | Description                                                                                                                                                                                                                                                                                 |
|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [<img alt="MariData" align="middle" width="267" height="50" src="https://github.com/52North/WeatherRoutingTool/blob/main/docs/_static/maridata_logo.png"/>](https://www.maridata.org/) | MariGeoRoute is funded by the German Federal Ministry of Economic Affairs and Energy (BMWi)[<img alt="BMWi" align="middle" width="144" height="72" src="https://github.com/52North/WeatherRoutingTool/blob/main/docs/_static/bmwi_logo_en.png" style="float:right"/>](https://www.bmvi.de/) |
|               [<img alt="TwinShip" align="middle" src="https://github.com/52North/WeatherRoutingTool/blob/main/docs/_static/twinship_logo.png"/>](https://twin-ship.eu/)               | Co-funded by the European Union’s Horizon Europe programme under grant agreement No. 101192583                                                                                                                                                                                              |
