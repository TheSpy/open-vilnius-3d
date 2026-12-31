# Vendored Viewer Libraries (Open Vilnius 3D)

Same-origin copy of the pinned Three.js `0.188.0` modules used by `viewer/index.html` via its local import map — zero external CDN requests at runtime. Upstream `LICENSE` is retained alongside `manifest.json` recording exact byte sizes and SHA-256 digests.

| Directory | Upstream | License | Role |
| :--- | :--- | :--- | :--- |
| `three-0.188.0/` | `mrdoob/three.js` (`0.188.0`) | MIT | Core WebGL2 PBR renderer, `OrbitControls`, `GLTFLoader`, addon helpers |

## Offline Integrity Check

```bash
python -m lab.vendor_check
```
