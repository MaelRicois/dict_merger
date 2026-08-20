#!/usr/bin/env python3
"""
Export georeference d'un plan de synthese (PNG -> GeoTIFF + Worldfile + KML).

CRS cible : EPSG:4326 (WGS84). Emprise lue depuis meta["bounds_wgs84"].
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from assemble_dict_plans import imread_unicode, imwrite_unicode


def bounds_from_meta(meta: dict) -> dict[str, float]:
    b = meta.get("bounds_wgs84") or {}
    required = ("west", "south", "east", "north")
    if not all(k in b for k in required):
        raise KeyError("meta.bounds_wgs84 incomplet (west/south/east/north requis)")
    return {
        "west": float(b["west"]),
        "south": float(b["south"]),
        "east": float(b["east"]),
        "north": float(b["north"]),
    }


def canvas_size_from_meta(meta: dict, image: np.ndarray | None = None) -> tuple[int, int]:
    size = meta.get("canvas_size_px") or {}
    if "width" in size and "height" in size:
        return int(size["width"]), int(size["height"])
    if image is not None:
        return int(image.shape[1]), int(image.shape[0])
    raise KeyError("meta.canvas_size_px manquant")


def pixel_size_deg(bounds: dict[str, float], width: int, height: int) -> tuple[float, float]:
    """Taille d'un pixel en degres (x positif est, y positif sud pour worldfile)."""
    if width <= 0 or height <= 0:
        raise ValueError("dimensions image invalides")
    px = (bounds["east"] - bounds["west"]) / width
    py = (bounds["south"] - bounds["north"]) / height  # negatif si north>south
    return px, py


def write_world_file(
    path: Path,
    bounds: dict[str, float],
    width: int,
    height: int,
) -> Path:
    """
    Worldfile ESRI (6 lignes) :
      A  pixel size X
      D  rotation Y
      B  rotation X
      E  pixel size Y (negatif = nord en haut)
      C  centre X du pixel (0,0) = west + A/2
      F  centre Y du pixel (0,0) = north + E/2
    """
    a, e = pixel_size_deg(bounds, width, height)
    c = bounds["west"] + a / 2.0
    f = bounds["north"] + e / 2.0
    path.write_text(f"{a}\n0.0\n0.0\n{e}\n{c}\n{f}\n", encoding="utf-8")
    return path


def write_kml_ground_overlay(
    kml_path: Path,
    overlay_href: str,
    bounds: dict[str, float],
    name: str = "DICT Plan de synthese",
) -> Path:
    """KML minimal avec GroundOverlay + LatLonBox (Google Earth)."""
    kml = ET.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
    doc = ET.SubElement(kml, "Document")
    ET.SubElement(doc, "name").text = name

    overlay = ET.SubElement(doc, "GroundOverlay")
    ET.SubElement(overlay, "name").text = name
    ET.SubElement(overlay, "visibility").text = "1"
    icon = ET.SubElement(overlay, "Icon")
    ET.SubElement(icon, "href").text = overlay_href

    box = ET.SubElement(overlay, "LatLonBox")
    ET.SubElement(box, "north").text = f"{bounds['north']:.10f}"
    ET.SubElement(box, "south").text = f"{bounds['south']:.10f}"
    ET.SubElement(box, "east").text = f"{bounds['east']:.10f}"
    ET.SubElement(box, "west").text = f"{bounds['west']:.10f}"
    ET.SubElement(box, "rotation").text = "0"

    tree = ET.ElementTree(kml)
    ET.indent(tree, space="  ")
    tree.write(kml_path, encoding="utf-8", xml_declaration=True)
    return kml_path


def _to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        # Fond transparent -> blanc pour GeoTIFF RGB
        bgr = image[:, :, :3].astype(np.float32)
        a = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = bgr * a + 255.0 * (1.0 - a)
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_geotiff_epsg4326(
    tif_path: Path,
    image: np.ndarray,
    bounds: dict[str, float],
) -> Path:
    """
    Ecrit un GeoTIFF georeference EPSG:4326.
    Preferer rasterio ; fallback GDAL si disponible.
    """
    height, width = image.shape[:2]
    rgb = _to_rgb_uint8(image)

    try:
        import rasterio
        from rasterio.transform import from_bounds
    except ImportError:
        rasterio = None  # type: ignore

    if rasterio is not None:
        transform = from_bounds(
            bounds["west"],
            bounds["south"],
            bounds["east"],
            bounds["north"],
            width,
            height,
        )
        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 3,
            "dtype": "uint8",
            "crs": "EPSG:4326",
            "transform": transform,
            "compress": "lzw",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }
        with rasterio.open(tif_path, "w", **profile) as dst:
            for i in range(3):
                dst.write(rgb[:, :, i], i + 1)
        return tif_path

    # Fallback GDAL
    try:
        from osgeo import gdal, osr
    except ImportError as exc:
        raise RuntimeError(
            "Ni rasterio ni GDAL disponibles pour ecrire le GeoTIFF. "
            "Installez : py -m pip install rasterio"
        ) from exc

    driver = gdal.GetDriverByName("GTiff")
    ds = driver.Create(
        str(tif_path),
        width,
        height,
        3,
        gdal.GDT_Byte,
        options=["COMPRESS=LZW", "TILED=YES"],
    )
    px = (bounds["east"] - bounds["west"]) / width
    py = (bounds["north"] - bounds["south"]) / height
    # GT: [originX, pixelWidth, 0, originY, 0, -pixelHeight]
    ds.SetGeoTransform([bounds["west"], px, 0.0, bounds["north"], 0.0, -py])
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    ds.SetProjection(srs.ExportToWkt())
    for i in range(3):
        ds.GetRasterBand(i + 1).WriteArray(rgb[:, :, i])
    ds.FlushCache()
    ds = None
    return tif_path


def load_meta_for_image(image_path: Path, meta: dict | None = None) -> dict:
    if meta is not None:
        return meta
    json_path = image_path.with_suffix(".json")
    if not json_path.is_file():
        raise FileNotFoundError(f"JSON de georef introuvable : {json_path}")
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def write_kmz(
    kmz_path: Path,
    kml_path: Path,
    overlay_png: Path,
) -> Path:
    """Archive KMZ (KML + PNG) pour Google Earth."""
    import zipfile

    with zipfile.ZipFile(kmz_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(kml_path, arcname=kml_path.name)
        zf.write(overlay_png, arcname=overlay_png.name)
    return kmz_path


def export_georeferenced_plan(
    png_path: Path,
    meta: dict | None = None,
    *,
    out_stem: str | Path | None = None,
    write_tif: bool = True,
    write_world: bool = True,
    write_kml: bool = True,
    write_kmz: bool = True,
) -> dict[str, Any]:
    """
    Genere GeoTIFF + worldfile (.pgw/.tfw) + KML/KMZ a cote du PNG.

    Si out_stem est fourni (ex: PLAN_SYNTHESE_FINAL), les fichiers portent ce nom
    dans le meme dossier que png_path (le PNG source peut deja avoir ce nom).
    """
    png_path = Path(png_path).resolve()
    if not png_path.is_file():
        raise FileNotFoundError(f"PNG introuvable : {png_path}")

    meta = load_meta_for_image(png_path, meta)
    bounds = bounds_from_meta(meta)
    image = imread_unicode(png_path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Lecture impossible : {png_path}")

    width, height = canvas_size_from_meta(meta, image)
    if image.shape[1] != width or image.shape[0] != height:
        width, height = int(image.shape[1]), int(image.shape[0])

    px_deg, py_deg = pixel_size_deg(bounds, width, height)
    out_dir = png_path.parent
    stem = Path(out_stem).stem if out_stem else png_path.stem

    out_png = out_dir / f"{stem}.png"
    if out_png.resolve() != png_path.resolve():
        imwrite_unicode(out_png, image)

    out_json = out_dir / f"{stem}.json"
    geo_meta = {
        **meta,
        "crs": "EPSG:4326",
        "bounds_wgs84": bounds,
        "canvas_size_px": {"width": width, "height": height},
        "pixel_size_deg": {
            "x": float(px_deg),
            "y": float(abs(py_deg)),
        },
        "export_files": {},
    }

    results: dict[str, Any] = {
        "png": out_png,
        "bounds_wgs84": bounds,
        "pixel_size_deg": {"x": float(px_deg), "y": float(abs(py_deg))},
        "files": {},
    }

    if write_world:
        pgw = write_world_file(out_dir / f"{stem}.pgw", bounds, width, height)
        results["files"]["pgw"] = pgw
        geo_meta["export_files"]["pgw"] = pgw.name

    kml_path: Path | None = None
    if write_kml:
        kml_path = write_kml_ground_overlay(
            out_dir / f"{stem}.kml",
            overlay_href=f"{stem}.png",
            bounds=bounds,
            name=stem.replace("_", " "),
        )
        results["files"]["kml"] = kml_path
        geo_meta["export_files"]["kml"] = kml_path.name

    if write_kmz and kml_path is not None and out_png.is_file():
        kmz = write_kmz(out_dir / f"{stem}.kmz", kml_path, out_png)
        results["files"]["kmz"] = kmz
        geo_meta["export_files"]["kmz"] = kmz.name

    if write_tif:
        tif_path = out_dir / f"{stem}.tif"
        try:
            write_geotiff_epsg4326(tif_path, image, bounds)
            tfw = write_world_file(out_dir / f"{stem}.tfw", bounds, width, height)
            results["files"]["tif"] = tif_path
            results["files"]["tfw"] = tfw
            geo_meta["export_files"]["tif"] = tif_path.name
            geo_meta["export_files"]["tfw"] = tfw.name
        except Exception as exc:
            results["tif_error"] = str(exc)
            print(f"  [warn] GeoTIFF non ecrit : {exc}", flush=True)

    out_json.write_text(
        json.dumps(geo_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    results["files"]["json"] = out_json
    results["files"]["png"] = out_png
    return results


def print_export_summary(results: dict[str, Any]) -> None:
    b = results["bounds_wgs84"]
    px = results["pixel_size_deg"]
    print("  Emprise WGS84 :", flush=True)
    print(
        f"    lon [{b['west']:.8f} .. {b['east']:.8f}]  "
        f"lat [{b['south']:.8f} .. {b['north']:.8f}]",
        flush=True,
    )
    print(f"  Pixel size   : {px['x']:.10f} deg (x), {px['y']:.10f} deg (y)", flush=True)
    print("  Fichiers     :", flush=True)
    for kind, path in results.get("files", {}).items():
        print(f"    - {kind}: {path}", flush=True)
    if results.get("tif_error"):
        print(f"    - tif: ECHEC ({results['tif_error']})", flush=True)
