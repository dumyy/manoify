# Contributing

Use a Python 3.11 virtual environment and follow the [first-run guide](docs/start.md). Run `python -m unittest discover -s tests -v` from the source root. Optional model tests use `MANO_FILE` pointing to a trusted right-hand PKL. Report skips and your environment.

For an adapter, document input order, side, units, crop and coordinate system. Compare its predictions with the original implementation on identical inputs. For a fitting change, report both input displacement and reference error with the [alignment protocol](docs/evaluation.md). For a UI change, exercise the running workbench, export and reimport an annotation and check both languages.

Use small synthetic fixtures. Keep model weights, licensed assets, dataset archives, personal media, credentials and machine-specific paths out of contributions. See [third-party terms](THIRD_PARTY_NOTICES.md).
