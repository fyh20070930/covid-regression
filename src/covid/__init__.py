"""Reproduction of NTU ML 2022 Spring HW1: COVID-19 positive-rate regression.

The package deliberately keeps the dependency surface small: numpy does the
linear algebra, pandas is used only to read the course CSV files. Nothing is
imported from the course starter notebook or from third-party solutions.

Run ``python -m covid.cli --help`` (with ``src`` on ``PYTHONPATH``) for the
command line entry points.
"""

__version__ = "1.0.0"
