
# DAF-MIT AIA Open Flight Data — MagNav

## Dataset overview

This dataset, published on [Zenodo](https://zenodo.org/records/12723700), was collected by Sander Geophysics Ltd. (SGL) near Ottawa, Ontario, Canada, using a Cessna Grand Caravan equipped with multiple sensors.

The data collection was carried out during two campaigns:
- **Year 1 (2020):** Flights 1002–1007.
- **Year 2 (2021):** Flights 2001–2017 (only the flights listed below are available in this deposit).

The dataset was developed as part of the DAF-MIT Artificial Intelligence Accelerator (AIA) to support research in Magnetic Anomaly Navigation (MagNav), an alternative navigation approach based on Earth's magnetic field.

The aircraft was equipped with several magnetometers, an inertial navigation system (INS), GPS, and additional sensors. The dataset includes magnetic measurements with varying levels of aircraft interference, navigation data, electrical measurements, and other sensor signals.

During the flights, various maneuvers and events were deliberately performed, including control surface movements, fuel pump switching, radio use and movement of magnetic materials inside the aircraft. Flight trajectories and altitudes were also varied.

## Available flight data

All flight data files are provided in HDF5 (`.h5`) format.

| Flight | Year | File | Size | Description |
|---|---|---|---:|---|
| 1002 | 2020 | `Flt1002_train.h5` | 153.0 MB | Flight data, magnetic and navigation measurements |
| 1003 | 2020 | `Flt1003_train.h5` | 123.1 MB | Flight data, magnetic and navigation measurements |
| 1004 | 2020 | `Flt1004_train.h5` | 62.7 MB | Flight data, magnetic and navigation measurements |
| 1005 | 2020 | `Flt1005_train.h5` | 63.0 MB | Flight data, magnetic and navigation measurements |
| 1006 | 2020 | `Flt1006_train.h5` | 83.4 MB | Flight data, magnetic and navigation measurements |
| 1007 | 2020 | `Flt1007_train.h5` | 88.1 MB | Flight data, magnetic and navigation measurements |
| 2001 | 2021 | `Flt2001_train.h5` | 40.7 MB | Flight data, magnetic and navigation measurements |
| 2002 | 2021 | `Flt2002_train.h5` | 68.3 MB | Flight data, magnetic and navigation measurements |
| 2004 | 2021 | `Flt2004_train.h5` | 84.6 MB | Flight data, magnetic and navigation measurements |
| 2005 | 2021 | `Flt2005_train.h5` | 3.2 MB | Flight data, magnetic and navigation measurements |
| 2006 | 2021 | `Flt2006_train.h5` | 97.9 MB | Flight data, magnetic and navigation measurements |
| 2007 | 2021 | `Flt2007_train.h5` | 41.4 MB | Flight data, magnetic and navigation measurements |
| 2008 | 2021 | `Flt2008_train.h5` | 42.3 MB | Flight data, magnetic and navigation measurements |
| 2015 | 2021 | `Flt2015_train.h5` | 113.5 MB | Flight data, magnetic and navigation measurements |
| 2016 | 2021 | `Flt2016_train.h5` | 79.5 MB | Flight data, magnetic and navigation measurements |
| 2017 | 2021 | `Flt2017_train.h5` | 9.2 MB | Flight data, magnetic and navigation measurements |

Flight-specific information (flight plans, survey lines, transit sections, available fields, etc.) is provided in the readme archives and datasheets available on the Zenodo record.

## Data retrieval

The dataset can be downloaded directly from the Zenodo record:

[https://zenodo.org/records/12723700](https://zenodo.org/records/12723700)

The individual flight files can be downloaded manually or retrieved programmatically using the Zenodo API.

### Python download example

The following example downloads a specific flight file using the Zenodo API:

```python
import requests

record_id = "12723700"
filename = "Flt1002_train.h5"

api_url = f"https://zenodo.org/api/records/{record_id}"
record = requests.get(api_url).json()

for file in record["files"]:
    if file["key"] == filename:
        download_url = file["links"]["self"]
        response = requests.get(download_url)

        with open(filename, "wb") as f:
            f.write(response.content)

        print(f"{filename} downloaded successfully")
        break
```

Change `filename` to retrieve another flight.

## Data format and exploration

The flight files are stored in HDF5 format (`.h5`), which allows structured storage of large datasets and multiple data fields.

Python libraries such as `h5py` can be used to explore and access the data:

```python
import h5py

filename = "Flt1002_train.h5"

with h5py.File(filename, "r") as f:
    print("Available data fields:")
    for key in f.keys():
        print(key)
```

The available variables, their dimensions and their associated metadata can be explored within the HDF5 structure. For detailed field descriptions, refer to the datasheets and flight-specific readmes provided on Zenodo.

## References

- Dataset: [DAF-MIT AIA Open Flight Data for Magnetic Navigation Research](https://zenodo.org/records/12723700)
- DOI: [10.5281/zenodo.12723700](https://doi.org/10.5281/zenodo.12723700)
- MagNav Challenge: [https://magnav.mit.edu](https://magnav.mit.edu)
