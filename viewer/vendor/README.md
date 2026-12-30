# Vendored viewer libraries

Same-origin copies of the third-party JavaScript/CSS libraries used by `viewer/index.html` and
`viewer/spz.html`, so the viewer loads no library code from a CDN at runtime. (The base map's vector tiles and
style still stream from OpenFreeMap at run time; only the library code is vendored.) Every file is the unmodified build
artifact of the pinned version, and each package directory also carries the package's own upstream license
text (`LICENSE` / `LICENSE.txt`), which these licenses require to accompany redistributed copies.
`manifest.json` records the package, version, license, source URL, size, and SHA-256 of every file.

| Directory | Upstream | License | Loaded by |
| :--- | :--- | :--- | :--- |
| `maplibre-gl-4.7.1/` | [maplibre/maplibre-gl-js](https://github.com/maplibre/maplibre-gl-js) | BSD-3-Clause | `index.html` at page load |
| `deck-gl-9.1.14/` | [visgl/deck.gl](https://github.com/visgl/deck.gl) | MIT | `index.html` on the first LoD2.2 / I3S layer toggle |
| `loaders-gl-i3s-4.3.4/` | [visgl/loaders.gl](https://github.com/visgl/loaders.gl) | MIT | `index.html` together with deck.gl |
| `three-0.188.0/` | [mrdoob/three.js](https://github.com/mrdoob/three.js) | MIT | `spz.html` and `city.html` via the import map |
| `spark-2.5.0/` | [sparkjsdev/spark](https://github.com/sparkjsdev/spark) | MIT | `spz.html` via the import map |

## Upgrading a library

1. Edit the `source_url` / `dest` pin in `pipeline/vendor_viewer_assets.py` (rename the directory to the new
   version, and refresh the package's `LICENSE` entry), then update the matching paths in `viewer/index.html`,
   `viewer/spz.html`, and the import map. Delete the superseded version directory: `--check` rejects any file
   that is not in the regenerated manifest.
2. Run `.venv/bin/python -m pipeline.vendor_viewer_assets` to download the new files and rewrite `manifest.json`.
3. Run `.venv/bin/python -m pipeline.vendor_viewer_assets --check` (also run by CI) and commit `viewer/vendor/`.
