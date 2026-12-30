/**
 * Pure ES module for Open City 3D dataset base-URL resolution, auto-fallback
 * (`/api/open-city` -> `./data/open_city_v1`), and strict fail-closed manifest/JSON checks.
 */

export const DEFAULT_LOCAL_BASES = Object.freeze(["/api/open-city", "./data/open_city_v1"]);
export const DEFAULT_STATIC_BASES = Object.freeze(["./data/open_city_v1", "/api/open-city"]);
export const ALLOWED_RELEASE_TAG_URL_PREFIX = "https://github.com/TheSpy/open-vilnius-3d/releases/tag/";

export function isLocalDevHost(hostname = "") {
  const h = String(hostname || "").toLowerCase();
  return h === "" || h === "localhost" || h === "127.0.0.1" || h === "[::1]" || h === "::1";
}

export function resolveCandidateBases(searchString = "", hostname = "") {
  const qs = new URLSearchParams(searchString);
  const custom = qs.get("base");
  if (custom && (/^https?:\/\//i.test(custom) || custom.startsWith("/") || custom.startsWith("./"))) {
    return [custom.replace(/\/+$/, "")];
  }
  return isLocalDevHost(hostname) ? [...DEFAULT_LOCAL_BASES] : [...DEFAULT_STATIC_BASES];
}

export function safeReleaseTagUrl(url) {
  if (typeof url !== "string" || !url.startsWith(ALLOWED_RELEASE_TAG_URL_PREFIX)) {
    return null;
  }
  const tag = url.slice(ALLOWED_RELEASE_TAG_URL_PREFIX.length);
  if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{1,63}$/.test(tag)) return null;
  return url;
}

export async function fetchStrictJson(url, assetLabel, fetchFn = fetch) {
  let resp;
  try {
    resp = await fetchFn(url, { cache: "no-store" });
  } catch (err) {
    const netErr = new Error(`${assetLabel} network error (${err?.message || String(err)})`);
    netErr.fallbackable = true;
    throw netErr;
  }
  if (!resp.ok) {
    const httpErr = new Error(`${assetLabel} failed with HTTP ${resp.status}`);
    httpErr.status = resp.status;
    httpErr.fallbackable = resp.status === 404;
    throw httpErr;
  }
  try {
    return await resp.json();
  } catch (err) {
    const parseErr = new Error(`${assetLabel} is not valid JSON (${err.message})`);
    parseErr.fallbackable = false;
    throw parseErr;
  }
}

export function validateDatasetManifestShape(manifest) {
  if (
    !manifest ||
    !Array.isArray(manifest.coordinate_system?.origin_epsg3346_en) ||
    manifest.coordinate_system.origin_epsg3346_en.length !== 2 ||
    !Number.isFinite(manifest.coordinate_system?.origin_las07_m) ||
    !manifest.assets?.terrain_glb?.path ||
    !manifest.assets?.buildings_glb?.path ||
    !manifest.assets?.water_bridge_glb?.path ||
    !manifest.assets?.buildings_index_json?.path
  ) {
    const shapeErr = new Error("dataset_manifest.json is missing required coordinate_system or assets entries.");
    shapeErr.fallbackable = false;
    throw shapeErr;
  }
  return manifest;
}

/**
 * Probe candidate bases in order until one serves a valid `dataset_manifest.json`.
 * Falls back ONLY on HTTP 404 or network errors so a corrupt 200 manifest on the primary
 * source fails loudly instead of silently masking a broken local build.
 * Once a base succeeds, callers MUST load all remaining GLB/JSON assets strictly from
 * that locked `base`.
 */
export async function discoverOpenCityManifest(candidateBases, fetchFn = fetch) {
  const attempts = [];
  for (const base of candidateBases) {
    const manifestUrl = `${base}/dataset_manifest.json`;
    try {
      const manifest = await fetchStrictJson(manifestUrl, "dataset_manifest.json", fetchFn);
      validateDatasetManifestShape(manifest);
      return { base, manifest, attempts };
    } catch (err) {
      attempts.push({ base, error: err?.message || String(err) });
      if (!err?.fallbackable) {
        err.attempts = attempts;
        throw err;
      }
    }
  }
  const summary = attempts.map((a) => `${a.base} (${a.error})`).join("; ");
  const err = new Error(`Tried ${summary}`);
  err.attempts = attempts;
  throw err;
}

export async function fetchOptionalReleaseMeta(base, fetchFn = fetch) {
  try {
    const resp = await fetchFn(`${base}/release_meta.json`, { cache: "no-store" });
    if (!resp.ok) return null;
    const meta = await resp.json();
    if (!meta || typeof meta !== "object") return null;
    const releaseUrl = safeReleaseTagUrl(meta.release_url);
    if (!releaseUrl || typeof meta.release_tag !== "string") return null;
    return {
      releaseTag: meta.release_tag,
      releaseUrl,
      license: meta.license || "CC-BY-4.0",
    };
  } catch {
    return null;
  }
}
