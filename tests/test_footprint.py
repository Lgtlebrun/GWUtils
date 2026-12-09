"""Survey footprints and the coverage of events, on synthetic sky maps and catalogues: no network."""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import healpy as hp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from ligo.skymap.io import write_sky_map  # noqa: E402
from ligo.skymap.postprocess import find_greedy_credible_levels  # noqa: E402
from mocpy import MOC  # noqa: E402
from astropy import units as u  # noqa: E402

from GWUtils.footprint import CircularFootprint, Footprint, load_footprint, match_events  # noqa: E402
from GWUtils.models_gw import FULL_SKY_DEG2, GWEvent  # noqa: E402

NSIDE = 64
PIXEL_AREA_DEG2 = hp.nside2pixarea(NSIDE, degrees=True)
RA, DEC = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)), lonlat=True)


def blob(ra, dec, sigma=5.0):
    """A Gaussian sky map (RING, sums to 1) centred on (ra, dec), all in degrees."""
    centre = hp.ang2vec(ra, dec, lonlat=True)
    pixels = np.array(hp.pix2vec(NSIDE, np.arange(hp.nside2npix(NSIDE))))
    angle = np.degrees(np.arccos(np.clip(centre @ pixels, -1, 1)))
    skymap = np.exp(-0.5 * (angle / sigma) ** 2)
    return skymap / skymap.sum()


def event(name, skymap):
    """A GWEvent with its sky map already in memory."""
    ev = GWEvent(gw_id=name, group="CBC")
    ev._skymap = skymap
    return ev


def cone(ra, dec, radius):
    return MOC.from_cone(lon=ra * u.deg, lat=dec * u.deg, radius=radius * u.deg, max_depth=12)


# footprints

def test_probability_in_a_pixel_mask_is_the_sum_over_its_pixels():
    skymap = blob(180, 3)
    north = DEC > 0
    coverage = event("GWA", skymap).footprint_coverage(load_footprint(north.astype(float)))
    assert coverage["prob_in_footprint"] == pytest.approx(skymap[north].sum(), abs=1e-9)


def test_ring_and_nested_masks_give_the_same_footprint():
    north = (DEC > 0).astype(float)
    nested = hp.reorder(north, r2n=True)
    assert load_footprint(nested, nest=True) == load_footprint(north)


def test_threshold_selects_the_pixels_of_a_fractional_map():
    fraction = np.where(DEC > 0, 0.95, 0.3)
    assert load_footprint(fraction, threshold=0.9) == load_footprint((DEC > 0).astype(float))


def test_moc_file_and_healpix_file_load_the_same_footprint(tmp_path):
    north = (DEC > 0).astype(float)
    expected = load_footprint(north)
    hp.write_map(tmp_path / "mask.fits", north, dtype=np.float32)
    expected.save(str(tmp_path / "footprint_moc.fits"))
    assert load_footprint(tmp_path / "mask.fits") == expected
    assert load_footprint(str(tmp_path / "footprint_moc.fits")) == expected


def test_polygon_around_the_event_holds_all_its_probability():
    box = [[(140, -40), (220, -40), (220, 40), (140, 40)]]
    coverage = event("GWA", blob(180, 0)).footprint_coverage(load_footprint(box))
    assert coverage["prob_in_footprint"] > 0.9999
    assert coverage["credible_area_fraction_in_footprint"] == pytest.approx(1)


def test_several_polygons_make_one_footprint():
    left, right = [(170, -5), (175, -5), (175, 5), (170, 5)], [(185, -5), (190, -5), (190, 5), (185, 5)]
    both = load_footprint([left, right])
    assert both.sky_fraction == pytest.approx(load_footprint([left]).sky_fraction + load_footprint([right]).sky_fraction)


def test_a_moc_is_returned_as_is():
    footprint = cone(0, 0, 5)
    assert load_footprint(footprint) is footprint


def test_unknown_source_is_refused():
    with pytest.raises(TypeError, match="Cannot read a footprint"):
        load_footprint(42)


# coverage of one event

def test_cone_probability_matches_the_pixels_inside_the_cone():
    skymap = blob(180, 0)
    inside = hp.query_disc(NSIDE, hp.ang2vec(180, 0, lonlat=True), np.radians(10))
    coverage = event("GWA", skymap).footprint_coverage(cone(180, 0, 10))
    # pixels on the cone's edge count with the share of their area inside, the direct sum takes them whole or not at all
    assert coverage["prob_in_footprint"] == pytest.approx(skymap[inside].sum(), abs=0.01)
    assert coverage["prob_in_footprint"] == pytest.approx(1 - np.exp(-2), abs=0.01)  # Gaussian within 2 sigma


def test_footprint_far_from_the_event_holds_nothing():
    coverage = event("GWA", blob(180, 0)).footprint_coverage(cone(0, 0, 10))
    assert coverage["prob_in_footprint"] < 1e-10
    assert coverage["credible_area_in_footprint_deg2"] == 0


def test_empty_footprint_holds_nothing():
    coverage = event("GWA", blob(180, 0)).footprint_coverage(MOC.new_empty(10))
    assert coverage["prob_in_footprint"] == 0
    assert coverage["credible_area_fraction_in_footprint"] == 0


def test_credible_area_is_the_area_of_the_most_probable_pixels():
    skymap = blob(180, 0)
    expected = (find_greedy_credible_levels(skymap) <= 0.9).sum() * PIXEL_AREA_DEG2
    area = event("GWA", skymap).footprint_coverage(cone(0, 0, 1))["credible_area_deg2"]
    assert area == pytest.approx(expected, abs=2 * PIXEL_AREA_DEG2)


def test_credible_area_in_a_mask_counts_the_credible_pixels_inside():
    skymap = blob(180, 0)
    credible, north = find_greedy_credible_levels(skymap) <= 0.9, DEC > 0
    coverage = event("GWA", skymap).footprint_coverage(load_footprint(north.astype(float)))
    assert coverage["credible_area_in_footprint_deg2"] == pytest.approx((credible & north).sum() * PIXEL_AREA_DEG2,
                                                                        abs=2 * PIXEL_AREA_DEG2)


def test_coarse_region_of_interest_still_contains_the_exact_credible_region():
    ev = event("GWA", blob(180, 20))
    exact, coarse = ev.credible_moc(90), ev.get_roi(percentile=90, n_vertices=20, format="moc")
    assert exact.intersection(coarse) == exact


# many events

def test_events_are_sorted_by_probability_inside():
    events = [event("GWOUT", blob(0, 0)), event("GWIN", blob(180, 0)), event("GWEDGE", blob(190, 0))]
    table = match_events(events, cone(180, 0, 10))
    assert table.gw_id.tolist() == ["GWIN", "GWEDGE", "GWOUT"]


def test_events_below_min_probability_are_dropped():
    events = [event("GWOUT", blob(0, 0)), event("GWIN", blob(180, 0))]
    table = match_events(events, cone(180, 0, 10), min_probability=0.5)
    assert table.gw_id.tolist() == ["GWIN"]


def test_event_without_sky_map_is_kept_last_with_the_reason(monkeypatch, tmp_path):
    monkeypatch.setattr("GWUtils.models_gw.SKYMAP_FITS_DIRECTORY", tmp_path)
    events = [GWEvent(gw_id="GWNOMAP", group="CBC"), event("GWIN", blob(180, 0))]
    table = match_events(events, cone(180, 0, 10), min_probability=0.5)
    assert table.gw_id.tolist() == ["GWIN", "GWNOMAP"]
    assert np.isnan(table.prob_in_footprint[1]) and table.coverage_error[1]
    assert table.coverage_error[0] is None


def test_maps_loaded_for_matching_are_unloaded_and_others_kept(tmp_path):
    write_sky_map(str(tmp_path / "GWFILE.fits"), blob(180, 0), nest=False)
    from_file = GWEvent(gw_id="GWFILE", group="CBC", skymap_path=str(tmp_path / "GWFILE.fits"))
    in_memory = event("GWMEM", blob(180, 0))
    table = match_events([from_file, in_memory], cone(180, 0, 10))
    assert table.prob_in_footprint.tolist() == pytest.approx([1 - np.exp(-2)] * 2, abs=0.01)
    assert from_file._skymap is None and in_memory._skymap is not None


def test_no_events_give_an_empty_table():
    assert match_events([], cone(0, 0, 10)).empty


# footprints made from catalogues

SCRIPT = Path(__file__).parents[1] / "scripts" / "make_footprint.py"


class RecordedFootprint(Footprint):
    """Keeps the positions it is given; its footprint is the order-5 cells holding them."""

    def moc(self, ra, dec):
        self.ra, self.dec = ra, dec
        return MOC.from_lonlat(lon=ra * u.deg, lat=dec * u.deg, max_norder=5)


def write_csv(path, **columns):
    pd.DataFrame(columns).to_csv(path, index=False)
    return path


def run_script(argv):
    spec = importlib.util.spec_from_file_location("make_footprint", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main([str(arg) for arg in argv])


def test_footprint_gets_the_positions_of_all_files_in_degrees(tmp_path):
    first = write_csv(tmp_path / "a.csv", RA_deg=[10.0, 20.0], DEC_deg=[-5.0, 5.0], z=[0.1, 0.2])
    second = write_csv(tmp_path / "b.csv", RA_deg=[30.0], DEC_deg=[15.0])
    footprint = RecordedFootprint()
    footprint.from_csv([first, second], "RA_deg", "DEC_deg")
    assert footprint.ra.tolist() == [10.0, 20.0, 30.0] and footprint.dec.tolist() == [-5.0, 5.0, 15.0]


def test_radian_columns_are_converted_and_right_ascension_wraps(tmp_path):
    path = write_csv(tmp_path / "a.csv", ra=[np.pi, 2 * np.pi + 0.1], dec=[np.pi / 4, 0.0])
    footprint = RecordedFootprint()
    footprint.from_csv(path, "ra", "dec", unit="rad")
    assert footprint.ra == pytest.approx([180.0, np.degrees(0.1)]) and footprint.dec == pytest.approx([45.0, 0.0])


def test_rows_without_coordinates_are_skipped_and_reported(tmp_path, capsys):
    path = write_csv(tmp_path / "a.csv", ra=[10.0, np.nan, 30.0], dec=[0.0, 1.0, 2.0])
    footprint = RecordedFootprint()
    footprint.from_csv(path, "ra", "dec")
    assert footprint.ra.tolist() == [10.0, 30.0]
    assert "2 positions, 1 rows without coordinates skipped" in capsys.readouterr().out


def test_missing_column_is_named_with_the_columns_of_the_file(tmp_path):
    path = write_csv(tmp_path / "a.csv", ra=[10.0], declination=[0.0])
    with pytest.raises(ValueError, match="has no column dec; its columns are ra, declination"):
        RecordedFootprint().from_csv(path, "ra", "dec")


def test_files_without_positions_are_refused(tmp_path):
    path = write_csv(tmp_path / "a.csv", ra=[np.nan], dec=[np.nan])
    with pytest.raises(ValueError, match="No positions"):
        RecordedFootprint().from_csv(path, "ra", "dec")


def test_circle_holds_its_inside_and_nothing_beyond():
    footprint = CircularFootprint(radius=1.0).moc(np.array([180.0]), np.array([20.0]))
    inside = footprint.contains_lonlat([180, 180, 180] * u.deg, [20, 20.95, 21.1] * u.deg)
    assert inside.tolist() == [True, True, False]


def test_circle_area_is_at_least_the_area_of_the_circle_and_close_to_it():
    exact = 2 * np.pi * (1 - np.cos(np.radians(1.0))) * FULL_SKY_DEG2 / (4 * np.pi)
    area = CircularFootprint(radius=1.0).moc(np.array([180.0]), np.array([20.0])).sky_fraction * FULL_SKY_DEG2
    assert exact <= area <= 1.1 * exact


def test_default_cells_are_at_most_a_tenth_of_the_radius():
    footprint = CircularFootprint(radius=1.0)
    assert MOC.order_to_spatial_resolution(footprint.max_depth).to_value(u.deg) <= 0.1
    assert CircularFootprint(radius=1.0, max_depth=7).max_depth == 7


def test_circles_from_several_files_make_one_footprint(tmp_path):
    first = write_csv(tmp_path / "a.csv", ra=[10.0, 12.0], dec=[0.0, 1.0])
    second = write_csv(tmp_path / "b.csv", ra=[200.0], dec=[-40.0])
    footprint = CircularFootprint(radius=2.0)
    assert footprint.from_csv([first, second], "ra", "dec") == footprint.moc(np.array([10.0, 12.0, 200.0]),
                                                                              np.array([0.0, 1.0, -40.0]))


def test_script_writes_a_footprint_that_load_footprint_reads(tmp_path):
    first = write_csv(tmp_path / "a.csv", RA=[10.0, 12.0], DEC=[0.0, 1.0])
    second = write_csv(tmp_path / "b.csv", RA=[200.0], DEC=[-40.0])
    output = tmp_path / "survey_moc.fits"
    run_script(["circular", first, second, "--ra", "RA", "--dec", "DEC", "--radius", 2, "-o", output])
    expected = CircularFootprint(radius=2.0).from_csv([first, second], "RA", "DEC")
    assert load_footprint(output) == expected


def test_script_refuses_to_overwrite_an_existing_output(tmp_path):
    path = write_csv(tmp_path / "a.csv", ra=[10.0], dec=[0.0])
    output = tmp_path / "survey_moc.fits"
    output.write_text("keep me")
    with pytest.raises(SystemExit, match="pass --overwrite"):
        run_script(["circular", path, "--ra", "ra", "--dec", "dec", "--radius", 1, "-o", output])
    assert output.read_text() == "keep me"
    run_script(["circular", path, "--ra", "ra", "--dec", "dec", "--radius", 1, "-o", output, "--overwrite"])
    assert load_footprint(output) == CircularFootprint(radius=1.0).moc(np.array([10.0]), np.array([0.0]))


# plot

def test_plot_event_draws_the_footprint():
    fig, ax = event("GWA", blob(180, 0)).plot_event(footprint=cone(180, 0, 10), show=False)
    assert "footprint" in [text.get_text() for text in ax.get_legend().get_texts()]
    plt.close(fig)
