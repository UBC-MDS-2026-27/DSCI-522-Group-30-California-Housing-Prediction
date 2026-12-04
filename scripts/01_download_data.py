# 01_download_data.py
# author: Lise Gong
# date: 2026-12-03
"""Download the California housing data set from a URL and save it as a CSV file.

Example:
    python scripts/01_download_data.py \
        --url https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv \
        --write-to data/raw/california_housing_raw.csv
"""

import urllib.request
from pathlib import Path

import click


@click.command()
@click.option(
    "--url",
    type=str,
    required=True,
    help="URL of the raw California housing CSV file to download.",
)
@click.option(
    "--write-to",
    type=str,
    required=True,
    help="Path where the downloaded CSV file will be saved, "
    "e.g. data/raw/california_housing_raw.csv.",
)
def main(url, write_to):
    """Download the data from URL and save it to WRITE_TO."""
    write_path = Path(write_to)
    write_path.parent.mkdir(parents=True, exist_ok=True)

    urllib.request.urlretrieve(url, write_path)

    click.echo(f"Downloaded {url} to {write_path}")


if __name__ == "__main__":
    main()