# Native builds

Run this from the repository root on the target macOS or Windows machine.

```sh
uv run --locked python packaging/build.py --target auto
```

The launcher uses `labeling_tool.spec` and writes macOS `.app` and `.dmg`
output to `packaging/dist/macos` or a Windows application ZIP to
`packaging/dist/windows`.

Use `--core` for a build without ML support. An ML build includes any models
approved in `src/labeling_tool/ml/models/model_manifest.json`. The
source release ships with an empty manifest.

`uv run --locked python packaging/build.py --help` lists the build options.
Use `uv run --locked python -m tools.release --check` to verify that the
version matches in the Python package, `pyproject.toml`, and `uv.lock`.
