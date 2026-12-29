# Derived Per-Building LiDAR Heights Attribution

- **File:** `lidar_heights_2025.csv` (`972` GRPK buildings inside the 2.1 km² Vilnius pilot tile `vilnius_582_6062`, `EPSG:3346` `E 581800..583200, N 6061500..6063000`).
- **Source datasets:**
  - **Airborne LiDAR (`Lidar_DR_LT`, 2025, M 1:10,000 sheet `76/32`, sub-tiles `12, 13, 14, 17, 18, 19`):** VšĮ Statybos sektoriaus vystymo agentūra (SSVA) / [geoportal.lt](https://www.geoportal.lt/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  - **GRPK Building Polygons (`bu:BU.Building_polygon`, snapshot `2026-11-29Z`):** VšĮ Statybos sektoriaus vystymo agentūra (SSVA) / [geoportal.lt](https://www.geoportal.lt/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Modifications / derivation method:** Computed via `pipeline/enrich_lidar_heights.py` as per-building LAS07 2 m ASPRS class-2 ground median (`z_ground_las07_m`), exact polygon-contained ASPRS class-6 roof 90th percentile (`z_roof_p90_las07_m`), relative height (`height_m = z_roof_p90_las07_m - z_ground_las07_m`, `>= 1.8 m`), and roof point count (`lidar_point_count`). Contains only derived per-building scalar summaries — no raw `.laz` point clouds and no personal `geoportal.lt` order URLs.
