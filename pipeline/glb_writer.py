#!/usr/bin/env python3
"""Zero-dependency, spec-compliant glTF 2.0 binary (.glb) writer and validator.

Produces clean, standard glTF 2.0 .glb files consumable directly by Three.js,
Blender, Godot, Unity, Unreal Engine, Cesium, and Python 3D pipelines without
requiring external mesh-packaging dependencies in CI.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A  # b"JSON"
CHUNK_BIN = 0x004E4942   # b"BIN\0"

COMPONENT_UNSIGNED_SHORT = 5123
COMPONENT_UNSIGNED_INT = 5125
COMPONENT_FLOAT = 5126

TARGET_ARRAY_BUFFER = 34962
TARGET_ELEMENT_ARRAY_BUFFER = 34963


@dataclass(frozen=True)
class GlbMaterial:
    name: str
    base_color_factor: tuple[float, float, float, float]
    metallic_factor: float = 0.0
    roughness_factor: float = 0.85
    double_sided: bool = False
    alpha_mode: str = "OPAQUE"


@dataclass
class GlbNodeMesh:
    """Single glTF node + mesh with one indexed triangle primitive."""

    name: str
    positions: np.ndarray  # (V, 3) float32
    normals: np.ndarray    # (V, 3) float32
    uvs: np.ndarray        # (V, 2) float32
    indices: np.ndarray    # (3*T,) uint16 or uint32
    material_index: int
    extras: dict[str, Any] = field(default_factory=dict)


def _pad4(data: bytes, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def encode_glb_bytes(
    nodes: list[GlbNodeMesh],
    materials: list[GlbMaterial],
    scene_name: str = "VilniusOpenCity",
    asset_extras: dict[str, Any] | None = None,
) -> bytes:
    """Encode validated node meshes and PBR materials into a glTF 2.0 binary (.glb) buffer."""
    if not nodes:
        raise ValueError("Cannot encode empty GLB with zero nodes.")
    if not materials:
        raise ValueError("Cannot encode GLB with zero materials.")

    bin_chunks: list[bytes] = []
    bin_offset = 0

    def _append_buffer(raw: bytes, target: int) -> int:
        nonlocal bin_offset
        if bin_offset % 4 != 0:
            pad = 4 - (bin_offset % 4)
            bin_chunks.append(b"\x00" * pad)
            bin_offset += pad
        bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": bin_offset,
                "byteLength": len(raw),
                "target": target,
            }
        )
        bin_chunks.append(raw)
        bin_offset += len(raw)
        return bv_idx

    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    gltf_meshes: list[dict[str, Any]] = []
    gltf_nodes: list[dict[str, Any]] = []

    for node in nodes:
        pos = np.ascontiguousarray(node.positions, dtype="<f4")
        nrm = np.ascontiguousarray(node.normals, dtype="<f4")
        uv = np.ascontiguousarray(node.uvs, dtype="<f4")
        idx_raw = np.asarray(node.indices).reshape(-1)
        if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) == 0:
            raise ValueError(f"Node {node.name!r}: positions must be non-empty (V, 3).")
        if nrm.shape != pos.shape:
            raise ValueError(f"Node {node.name!r}: normals shape {nrm.shape} != positions {pos.shape}.")
        if uv.shape != (len(pos), 2):
            raise ValueError(f"Node {node.name!r}: uvs shape {uv.shape} != ({len(pos)}, 2).")
        if len(idx_raw) == 0 or len(idx_raw) % 3 != 0:
            raise ValueError(f"Node {node.name!r}: indices count must be a positive multiple of 3.")
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(nrm)) and np.all(np.isfinite(uv))):
            raise ValueError(f"Node {node.name!r}: non-finite geometry values.")
        if int(idx_raw.min()) < 0 or int(idx_raw.max()) >= len(pos):
            raise ValueError(f"Node {node.name!r}: index out of vertex bounds [0, {len(pos)}).")
        if not (0 <= node.material_index < len(materials)):
            raise ValueError(f"Node {node.name!r}: material_index {node.material_index} out of range.")

        pos_bv = _append_buffer(pos.tobytes(), TARGET_ARRAY_BUFFER)
        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": COMPONENT_FLOAT,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": [float(v) for v in pos.min(axis=0)],
                "max": [float(v) for v in pos.max(axis=0)],
            }
        )

        nrm_bv = _append_buffer(nrm.tobytes(), TARGET_ARRAY_BUFFER)
        nrm_acc = len(accessors)
        accessors.append(
            {
                "bufferView": nrm_bv,
                "componentType": COMPONENT_FLOAT,
                "count": int(len(nrm)),
                "type": "VEC3",
            }
        )

        uv_bv = _append_buffer(uv.tobytes(), TARGET_ARRAY_BUFFER)
        uv_acc = len(accessors)
        accessors.append(
            {
                "bufferView": uv_bv,
                "componentType": COMPONENT_FLOAT,
                "count": int(len(uv)),
                "type": "VEC2",
            }
        )

        # Prefer compact 16-bit indices whenever vertex count fits (< 65535 reserves primitive-restart index 0xFFFF)
        if len(pos) < 65535:
            idx_arr = np.ascontiguousarray(idx_raw, dtype="<u2")
            idx_comp = COMPONENT_UNSIGNED_SHORT
        else:
            idx_arr = np.ascontiguousarray(idx_raw, dtype="<u4")
            idx_comp = COMPONENT_UNSIGNED_INT
        idx_bv = _append_buffer(idx_arr.tobytes(), TARGET_ELEMENT_ARRAY_BUFFER)
        idx_acc = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv,
                "componentType": idx_comp,
                "count": int(len(idx_arr)),
                "type": "SCALAR",
                "min": [int(idx_arr.min())],
                "max": [int(idx_arr.max())],
            }
        )

        mesh_idx = len(gltf_meshes)
        mesh_obj: dict[str, Any] = {
            "name": node.name,
            "primitives": [
                {
                    "attributes": {
                        "POSITION": pos_acc,
                        "NORMAL": nrm_acc,
                        "TEXCOORD_0": uv_acc,
                    },
                    "indices": idx_acc,
                    "material": int(node.material_index),
                    "mode": 4,
                }
            ],
        }
        node_obj: dict[str, Any] = {"name": node.name, "mesh": mesh_idx}
        if node.extras:
            node_obj["extras"] = node.extras
        gltf_meshes.append(mesh_obj)
        gltf_nodes.append(node_obj)

    bin_body = _pad4(b"".join(bin_chunks), b"\x00")
    gltf_materials: list[dict[str, Any]] = []
    for mat in materials:
        m_obj: dict[str, Any] = {
            "name": mat.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(c) for c in mat.base_color_factor],
                "metallicFactor": float(mat.metallic_factor),
                "roughnessFactor": float(mat.roughness_factor),
            },
            "doubleSided": bool(mat.double_sided),
        }
        if mat.alpha_mode != "OPAQUE":
            m_obj["alphaMode"] = mat.alpha_mode
        gltf_materials.append(m_obj)

    asset_hdr: dict[str, Any] = {
        "version": "2.0",
        "generator": "open-vilnius-3d/pipeline/glb_writer.py",
        "copyright": "CC-BY-4.0 (Lidar_DR_LT © NŽT 2025; GRPK © AM/SSVA)",
    }
    if asset_extras:
        asset_hdr["extras"] = asset_extras

    gltf_doc: dict[str, Any] = {
        "asset": asset_hdr,
        "scene": 0,
        "scenes": [{"name": scene_name, "nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_body)}],
    }

    json_body = _pad4(json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_body) + 8 + len(bin_body)
    header = struct.pack("<3I", GLB_MAGIC, GLB_VERSION, total_len)
    json_hdr = struct.pack("<2I", len(json_body), CHUNK_JSON)
    bin_hdr = struct.pack("<2I", len(bin_body), CHUNK_BIN)
    return b"".join([header, json_hdr, json_body, bin_hdr, bin_body])


def write_glb(
    out_path: Path,
    nodes: list[GlbNodeMesh],
    materials: list[GlbMaterial],
    scene_name: str = "VilniusOpenCity",
    asset_extras: dict[str, Any] | None = None,
) -> bytes:
    """Write a glTF 2.0 .glb atomically to out_path and return the written bytes."""
    blob = encode_glb_bytes(nodes, materials, scene_name=scene_name, asset_extras=asset_extras)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(out_path)
    return blob


def read_glb_summary(source: Path | bytes) -> dict[str, Any]:
    """Parse and strictly validate a glTF 2.0 .glb binary buffer, returning structural stats and bounds."""
    raw = source.read_bytes() if isinstance(source, Path) else bytes(source)
    if len(raw) < 28:
        raise ValueError(f"Truncated GLB ({len(raw)} bytes).")
    magic, version, total_len = struct.unpack_from("<3I", raw, 0)
    if magic != GLB_MAGIC or version != GLB_VERSION:
        raise ValueError(f"Invalid GLB header: magic=0x{magic:08x}, version={version}.")
    if total_len != len(raw):
        raise ValueError(f"GLB length mismatch: header={total_len} != actual={len(raw)}.")

    j_len, j_type = struct.unpack_from("<2I", raw, 12)
    if j_type != CHUNK_JSON or j_len % 4 != 0 or 20 + j_len + 8 > len(raw):
        raise ValueError("Malformed GLB JSON chunk.")
    doc = json.loads(raw[20 : 20 + j_len].decode("utf-8"))

    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<2I", raw, b_off)
    if b_type != CHUNK_BIN or b_len % 4 != 0 or b_off + 8 + b_len != len(raw):
        raise ValueError("Malformed GLB BIN chunk.")
    bin_bytes = raw[b_off + 8 : b_off + 8 + b_len]

    if doc.get("asset", {}).get("version") != "2.0":
        raise ValueError("Expected glTF asset.version == '2.0'.")
    bvs = doc["bufferViews"]
    accs = doc["accessors"]

    total_verts = 0
    total_tris = 0
    bbox_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    bbox_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    node_names: list[str] = []

    for node in doc.get("nodes", []):
        node_names.append(str(node.get("name", "")))
        m_idx = node.get("mesh")
        if m_idx is None:
            continue
        mesh = doc["meshes"][m_idx]
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            p_acc = accs[attrs["POSITION"]]
            n_acc = accs[attrs["NORMAL"]]
            uv_acc = accs[attrs["TEXCOORD_0"]]
            i_acc = accs[prim["indices"]]

            p_bv = bvs[p_acc["bufferView"]]
            pos = np.frombuffer(bin_bytes, dtype="<f4", count=p_acc["count"] * 3, offset=p_bv["byteOffset"]).reshape(-1, 3)
            n_bv = bvs[n_acc["bufferView"]]
            nrm = np.frombuffer(bin_bytes, dtype="<f4", count=n_acc["count"] * 3, offset=n_bv["byteOffset"]).reshape(-1, 3)
            uv_bv = bvs[uv_acc["bufferView"]]
            uv = np.frombuffer(bin_bytes, dtype="<f4", count=uv_acc["count"] * 2, offset=uv_bv["byteOffset"]).reshape(-1, 2)

            idx_dtype = "<u2" if i_acc["componentType"] == COMPONENT_UNSIGNED_SHORT else "<u4"
            i_bv = bvs[i_acc["bufferView"]]
            idx = np.frombuffer(bin_bytes, dtype=idx_dtype, count=i_acc["count"], offset=i_bv["byteOffset"])

            if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(nrm)) and np.all(np.isfinite(uv))):
                raise ValueError(f"Non-finite vertex data in node {node.get('name')!r}.")
            if len(idx) == 0 or len(idx) % 3 != 0 or int(idx.max()) >= len(pos):
                raise ValueError(f"Invalid triangle indices in node {node.get('name')!r}.")

            total_verts += int(len(pos))
            total_tris += int(len(idx) // 3)
            bbox_min = np.minimum(bbox_min, pos.min(axis=0))
            bbox_max = np.maximum(bbox_max, pos.max(axis=0))

    return {
        "size_bytes": len(raw),
        "node_count": len(node_names),
        "node_names": node_names,
        "material_count": len(doc.get("materials", [])),
        "vertex_count": total_verts,
        "triangle_count": total_tris,
        "bbox_min": [round(float(v), 3) for v in bbox_min],
        "bbox_max": [round(float(v), 3) for v in bbox_max],
        "asset": doc.get("asset", {}),
        "nodes": doc.get("nodes", []),
    }
