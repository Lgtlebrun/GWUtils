# GWUtils
### A helper library for working with GW events

## Rationale 
The GW events data is scattered among human-vetted catalogs such as GWTC (mde avilable via the gwosc package) and wide-scoped databases such as GraceDB. This library incorporates several APIs into data fetching utilities, allowing ergonomic access to the data.

## Installation
From source :
- Clone this repository to a local directory
- Create environment (e.g., ```python3 -m venv .venv```)
- Run ```pip install .```, optionally ```pip install -e .``` for development

## Usage
The most important input of this library resides in the classes provided under ```GWutils.models_gw```.

### The GWEvent model
This model incorporates all the fetching logic from GraceDB. While it can be instantiated from a dictionary, the most convenient way to create such objects is to parse them via the qeury utils under ```query_utils.py```. For example, to query GraceDB for CBC events :

```python
from GWUtils.query_utils import query_cbc
events = query_cbc('far < 4')
```
will yield a list of corresponding GWEvent objects.

You can now load the latest Healpix skymap of a given event :
```python
event = events[0]
skymap, metadata = event.load_skymap()
```

Plot it :
```python
event.plot_event()
```

or convert the event to a one-row dataframe :

```python
df = event.to_dataframe()
```

If you are in possession of a list of events, i.e. : (see next section for description of the child GWTCEvent model)

```python
from GWUtils.models_gw import GWTCEvent
events = ["GW230627_015337", "GW230919_215712", "GW230922_020344", "GW231206_233901", "GW231226_101520"]
gwevents = [GWTCEvent(ev) for ev in events]
```
N.B. : GWUtils will download skymaps locally to your computer when not already available, and will preferentially fetch the skymap from there if existing.

you can also create a multi-rows dataframe directly via :
```python
from GWUtils.models_gw import to_dataframe
df = to_dataframe(gwevents)
```


### Events from GWTC
The ```gwosc``` package allows to fetch from the GWOSC database, especially from the GWTC catalog. 

For a given human-vetted GW event id, e.g. *GW231226_101520*, you can instantiate a ```GWTCEvent``` that inherits from ```GWEvent``` :
```python
from GWUtils.models_gw import GWTCEvent

event_name = "GW231226_101520"
event = GWTCEvent(event_name)
```

The GWOSC database is then fetched to obtain the latest CBC parameters posteriors, and the corresponding GraceDB superevent id. The latest skymap along with other metadata are then fetched from graceDB, and all thisinfo is stored in a single structure, the `event` object.

Several GWTC events at once, by name, by the start of their names, or by a GWOSC selection (operators `>=` and `<=`):
```python
from GWUtils.query_utils import query_gwtc_events
events = query_gwtc_events("network-matched-filter-snr >= 25")
events = query_gwtc_events(["network-matched-filter-snr >= 20", "luminosity-distance <= 300"])
```

### Making a footprint from a catalogue
`scripts/make_footprint.py` makes a footprint (a MOC FITS file) from the positions in one or several CSV files, with the column names given on the command line:
```bash
python scripts/make_footprint.py circular part1.csv part2.csv --ra RA --dec DEC --radius 1.0 -o survey_moc.fits
```
`circular` puts a circle of `--radius` degrees around every position and keeps their union (`--unit rad` for columns in radians, `--max-depth` for the HEALPix order, `--overwrite` to replace an existing file). The same in Python:
```python
from GWUtils.footprint import CircularFootprint
CircularFootprint(radius=1.0).from_csv(["part1.csv", "part2.csv"], "RA", "DEC").save("survey_moc.fits")
```
Each survey is a subclass of `GWUtils.footprint.Footprint` implementing `moc(ra, dec)` (positions in degrees, all files at once, returns a `MOC`); reading the CSV files comes with the base class. Add a subcommand for it in the script.

### Matching events to a survey footprint
A footprint is a sky region, held as a [mocpy](https://cds-astro.github.io/mocpy/) `MOC`. `load_footprint` reads it from a MOC FITS file, a HEALPix map (file or array; pixels with a value of at least `threshold` are in), or a list of polygons with (ra, dec) vertices in degrees:
```python
from GWUtils.footprint import load_footprint, match_events
footprint = load_footprint("survey_moc.fits")
footprint = load_footprint("survey_mask.fits", threshold=0.5)
footprint = load_footprint([[(150, -5), (210, -5), (210, 30), (150, 30)]])
```

For one event, the share of its localisation inside the footprint:
```python
event.footprint_coverage(footprint, percentile=90)
# {'prob_in_footprint': ..., 'credible_area_deg2': ..., 'credible_area_in_footprint_deg2': ..., 'credible_area_fraction_in_footprint': ...}
```
`prob_in_footprint` is the share of the sky-map probability inside the footprint; the areas are those of the 90% credible region, in total and inside the footprint.

For many events, a table sorted by `prob_in_footprint` (highest first), with the columns of `to_dataframe` for further cuts:
```python
table = match_events(events, footprint, min_probability=0.1)
table.query("far < 1e-7 and credible_area_deg2 < 100")
event.plot_event(footprint=footprint)
```
An event whose sky map cannot be loaded stays in the table, at the end, with the reason in `coverage_error`. A sky map at nside 2048 takes about 15 s per event (reading included).
