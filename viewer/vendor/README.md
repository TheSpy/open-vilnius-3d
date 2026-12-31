# Vendored Viewer Libraries (50m Micro-Lab)

Same-origin copies of the pinned Three.js and SparkJS modules used by `viewer/index.html` via its local import map — zero external CDN requests at runtime. Each package directory retains its upstream `LICENSE` file, and `manifest.json` records exact byte sizes and SHA-256 digests.

| Directory | Upstream | License | Role |
| :--- | :--- | :--- | :--- |
| `three-0.188.0/` | `mrdoob/three.js` (`0.188.0`) | MIT | Core WebGL2 engine, `OrbitControls`, `GLTFLoader`, addon helpers |
| `spark-2.5.0/` | `sparkjsdev/spark` (`2.5.0`) | MIT | Native `.spz` / `.ply` / `.sog` Gaussian Splat renderer |

## Offline Integrity Check

```bash
python -m lab.vendor_check
```
