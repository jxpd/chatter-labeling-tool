# Labeling Tool

A desktop tool for inspecting milling measurements and labeling process state
and chatter on separate tracks.

## Run

Install [uv](https://docs.astral.sh/uv/) and run this from the project directory.

```sh
uv run --locked --no-dev labeling-tool
```

With Python 3.12 and pip, use `python -m pip install -r requirements.txt`
and run `labeling-tool`.

At startup, create or select a measurement folder. Organize files as
`<data folder>/<project>/<machine>/<file>` and open a measurement on **Start**.
The tool reads supported MATLAB (`.mat`) files and CSV (`.csv`) files with a
column mapping. Supply acceleration in **m/s²**.
Keep `.label_tool_project.json` beside the machine directories if the dataset
includes it.

For ML-assisted prelabeling, train or supply a compatible model separately.
See [Annotation JSON](docs/annotation_json_format.md) for the label formats.

Source code is licensed under [GPL-3.0-only](LICENSE).

Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL

See [CITATION.cff](CITATION.cff) for citation details.
