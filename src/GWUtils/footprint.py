"""Survey footprints as sky regions (mocpy MOC): made from a catalogue, read from a file, matched to GW events.

    from GWUtils.footprint import CircularFootprint, load_footprint, match_events
    CircularFootprint(radius=1.0).from_csv(["part1.csv", "part2.csv"], "ra", "dec").save("survey_moc.fits")
    footprint = load_footprint("survey_moc.fits")
    table = match_events(events, footprint)                    # one row per event, most covered first
    table.query("prob_in_footprint > 0.5 and far < 1e-7")
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import healpy as hp
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import Angle, Latitude, Longitude, SkyCoord
from astropy.io import fits
from mocpy import MOC

from .models_gw import GWEvent


# footprints made from catalogues

class Footprint(ABC):
    """A survey footprint made from the sky positions of a dataset (its objects or its pointings).

    A survey is a subclass that implements `moc`, the rule turning positions into a sky region. `from_csv` reads
    the positions from CSV files, the same way for every survey.

    Examples
    --------
    >>> footprint = CircularFootprint(radius=1.0).from_csv(["part1.csv", "part2.csv"], "ra", "dec")
    >>> footprint.save("survey_moc.fits")
    """

    @abstractmethod
    def moc(self, ra: np.ndarray, dec: np.ndarray) -> MOC:
        """The footprint of these positions.

        Parameters
        ----------
        ra, dec : numpy.ndarray
            Right ascension in [0, 360) and declination, in degrees (ICRS).

        Returns
        -------
        mocpy.MOC
        """

    def from_csv(self, paths, ra_column: str, dec_column: str, unit: str = "deg") -> MOC:
        """The footprint of all the positions in one or several CSV files.

        All positions go to one `moc` call. Rows without coordinates are skipped; the positions read and the rows
        skipped are printed for each file.

        Parameters
        ----------
        paths : str, Path or list of them
            The CSV file(s).
        ra_column, dec_column : str
            Names of the right-ascension and declination columns.
        unit : str
            Unit of those columns, "deg" or "rad" (any astropy angle unit). Right ascensions beyond a full turn wrap.

        Returns
        -------
        mocpy.MOC

        Raises
        ------
        ValueError
            When a file lacks one of the columns, or when the files hold no position.
        """
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        ra, dec = [], []
        for path in paths:
            columns = pd.read_csv(path, nrows=0).columns.tolist()
            missing = [name for name in (ra_column, dec_column) if name not in columns]
            if missing:
                raise ValueError(f"{path} has no column {', '.join(missing)}; its columns are {', '.join(columns)}")
            table = pd.read_csv(path, usecols=[ra_column, dec_column])
            kept = table.dropna()
            print(f"{path}: {len(kept)} positions, {len(table) - len(kept)} rows without coordinates skipped")
            ra.append(kept[ra_column].to_numpy(float))
            dec.append(kept[dec_column].to_numpy(float))
        if sum(len(values) for values in ra) == 0:
            raise ValueError(f"No positions in {', '.join(str(path) for path in paths) or 'an empty list of files'}")
        ra, dec = np.concatenate(ra), np.concatenate(dec)
        return self.moc(Longitude(ra, unit).deg, Latitude(dec, unit).deg)


class CircularFootprint(Footprint):
    """A circle of `radius` around every position; the footprint is the union of the circles.

    The MOC keeps every cell that a circle touches, so the footprint is never smaller than the circles and its edge
    is drawn to the size of the cells.

    Parameters
    ----------
    radius : float
        Radius of the circles, in degrees.
    max_depth : int, optional
        HEALPix order of the MOC. Default: cells of about a tenth of the radius.
    """

    def __init__(self, radius: float, max_depth: Optional[int] = None):
        if radius <= 0:
            raise ValueError(f"The radius must be positive, got {radius} deg")
        self.radius = radius
        if max_depth is None:
            max_depth = int(MOC.spatial_resolution_to_order(Angle(radius / 10, "deg")))
        self.max_depth = max_depth

    def moc(self, ra: np.ndarray, dec: np.ndarray) -> MOC:
        return MOC.from_cones(Longitude(ra, u.deg), Latitude(dec, u.deg), radius=self.radius * u.deg,
                              max_depth=self.max_depth, union_strategy="small_cones")


# footprints read from files


def load_footprint(source, threshold: float = 0.5, nest: bool = False, max_depth: int = 10) -> MOC:
    """A survey footprint as a MOC.

    Parameters
    ----------
    source : mocpy.MOC, str, Path, numpy.ndarray or list of polygons
        One of: a MOC (returned as is); a FITS file holding a MOC (IVOA standard) or a HEALPix map; a HEALPix map
        as an array; a list of polygons, each a SkyCoord or a list of (ra, dec) vertices in degrees (ICRS).
        Polygon edges are great circles: for a box bounded by lines of constant RA and Dec, give
        ``MOC.from_zone(...)`` instead.
    threshold : float
        A pixel of a HEALPix map is in the footprint when its value is at least `threshold` (maps of 0/1, or of
        the covered fraction of each pixel).
    nest : bool
        Pixel ordering of a HEALPix map given as an array: True for NESTED, False for RING. A FITS map's ordering
        is read from its header.
    max_depth : int
        HEALPix order of the MOC built from polygons (10 = cells of 3.4 arcmin).

    Returns
    -------
    mocpy.MOC

    Raises
    ------
    TypeError
        When `source` is none of the above.

    Examples
    --------
    >>> load_footprint("survey_moc.fits")
    >>> load_footprint("survey_mask_nside256.fits", threshold=0.9)
    >>> load_footprint([[(150, -5), (210, -5), (210, 30), (150, 30)]])   # one polygon, vertices in degrees
    """
    if isinstance(source, MOC):
        return source
    if isinstance(source, (str, Path)):
        if _is_moc_fits(source):
            return MOC.from_fits(str(source))
        return _from_healpix_map(hp.read_map(source, nest=True), threshold, nest=True)
    if isinstance(source, np.ndarray):
        return _from_healpix_map(source, threshold, nest)
    if not isinstance(source, (list, tuple)):
        raise TypeError(f"Cannot read a footprint from a {type(source).__name__}: give a MOC, a FITS file, "
                        "a HEALPix map array or a list of polygons")
    polygons = [p if isinstance(p, SkyCoord) else SkyCoord(*np.transpose(p), unit="deg") for p in source]
    footprint, *others = MOC.from_polygons(polygons, max_depth=max_depth)
    for moc in others:
        footprint = footprint.union(moc)
    return footprint


def _is_moc_fits(path) -> bool:
    """True when the FITS file holds a MOC rather than a HEALPix map."""
    header = fits.getheader(path, 1)
    return "MOCORDER" in header or "MOCORD_S" in header or header.get("ORDERING") in ("NUNIQ", "RANGE")


def _from_healpix_map(values: np.ndarray, threshold: float, nest: bool) -> MOC:
    """The pixels of a HEALPix map with a value of at least `threshold`, as a MOC."""
    nside = hp.npix2nside(len(values))
    order = hp.nside2order(nside)
    ipix = np.flatnonzero(np.asarray(values) >= threshold)
    if not nest:
        ipix = hp.ring2nest(nside, ipix)
    depth = np.full(len(ipix), order, dtype=np.uint8)
    return MOC.from_healpix_cells(ipix.astype(np.uint64), depth, max_depth=order)


# GW events matched to a footprint

def match_events(events: list[GWEvent], footprint: MOC, percentile: float = 90,
                 min_probability: float = 0.0) -> pd.DataFrame:
    """The events with the share of their localisation inside a footprint, most covered first.

    One row per event: the columns of `GWEvent.to_dict` and those of `GWEvent.footprint_coverage`. Sky maps that
    were not loaded before are unloaded after use, so long lists of events fit in memory. An event whose sky map
    cannot be loaded keeps its row, with empty coverage and the reason in ``coverage_error``, at the end.
    Other cuts are pandas queries on the result, e.g. ``table.query("far < 1e-7 and p_astro > 0.9")``.

    Parameters
    ----------
    events : list of GWEvent
        The events, e.g. from `query_cbc` or `query_gwtc_events`.
    footprint : mocpy.MOC
        The survey footprint (see `load_footprint`).
    percentile : float
        Credible level in percent of the credible region compared with the footprint.
    min_probability : float
        Drop the events with less than this share of their sky-map probability inside the footprint.

    Returns
    -------
    pandas.DataFrame
        Sorted by ``prob_in_footprint``, highest first.
    """
    rows = []
    for event in events:
        was_loaded = event._skymap is not None
        row = event.to_dict()
        try:
            row.update(event.footprint_coverage(footprint, percentile), coverage_error=None)
        except Exception as error:
            print(f"No footprint coverage for {event.identifier}: {error}")
            row.update(prob_in_footprint=np.nan, coverage_error=str(error))
        if not was_loaded:
            event.unload_skymap()
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    keep = table.prob_in_footprint.isna() | (table.prob_in_footprint >= min_probability)
    return table[keep].sort_values("prob_in_footprint", ascending=False, na_position="last", ignore_index=True)
