"""Fit a completed bare-arm recording using its measured servo settings."""

import argparse

from sysid.io import session_folder
from sysid.session_fit import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=session_folder)
    parser.add_argument("--maxiter", type=int, default=25)
    args = parser.parse_args()
    fit(args.session, args.maxiter)


if __name__ == "__main__":
    main()
