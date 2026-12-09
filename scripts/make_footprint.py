"""Make a survey footprint (a MOC FITS file) from the sky positions in one or several CSV files.

Usage:
    python make_footprint.py circular CSV [CSV ...] --ra RA_COLUMN --dec DEC_COLUMN --radius DEG -o OUT.fits
                             [--unit rad] [--max-depth ORDER] [--overwrite]

Footprints (one subcommand each, a subclass of GWUtils.footprint.Footprint):
    circular       a circle of --radius degrees around every position; the footprint is their union
                   (--max-depth: HEALPix order of the MOC, default cells of about a tenth of the radius)

Arguments of every footprint:
    CSV            one or several CSV files; all their positions make one footprint
    --ra, --dec    names of the right-ascension and declination columns
    --unit         unit of those columns: deg (default) or rad
    -o, --output   the MOC FITS file to write; read it back with GWUtils.footprint.load_footprint
    --overwrite    replace an existing output file (refused otherwise)

Prints the positions read from each file, then the area and HEALPix order of the footprint.
"""

import argparse
from pathlib import Path

from GWUtils.footprint import CircularFootprint
from GWUtils.models_gw import FULL_SKY_DEG2


def parse_args(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("csv", nargs="+", type=Path, help="CSV file(s) holding the positions")
    common.add_argument("--ra", required=True, help="name of the right-ascension column")
    common.add_argument("--dec", required=True, help="name of the declination column")
    common.add_argument("--unit", default="deg", choices=["deg", "rad"], help="unit of the RA and Dec columns")
    common.add_argument("-o", "--output", required=True, type=Path, help="MOC FITS file to write")
    common.add_argument("--overwrite", action="store_true", help="replace an existing output file")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    footprints = parser.add_subparsers(dest="footprint", required=True)
    circular = footprints.add_parser("circular", parents=[common], help="a circle around every position")
    circular.add_argument("--radius", required=True, type=float, help="radius of the circles, in degrees")
    circular.add_argument("--max-depth", type=int, help="HEALPix order of the MOC (default: cells ~ radius / 10)")
    return parser.parse_args(argv)


def footprint_of(args):
    """The footprint object named by the subcommand."""
    if args.footprint == "circular":
        return CircularFootprint(args.radius, max_depth=args.max_depth)
    raise ValueError(f"Unknown footprint {args.footprint!r}")


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists: pass --overwrite to replace it")
    moc = footprint_of(args).from_csv(args.csv, args.ra, args.dec, unit=args.unit)
    moc.save(str(args.output), overwrite=args.overwrite)
    print(f"footprint: {moc.sky_fraction * FULL_SKY_DEG2:,.1f} deg2 at HEALPix order {moc.max_order} -> {args.output}")


if __name__ == "__main__":
    main()
