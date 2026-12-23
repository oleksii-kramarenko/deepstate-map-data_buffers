"""Build the not-controlled area and its two buffer bands from DeepStateMap data."""
import argparse
import json
import math
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests
import shapely
import yaml
from pyproj import CRS, Geod, Transformer
from shapely.geometry import LineString, MultiPolygon, mapping, shape
from shapely.geometry.polygon import orient

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
GEOD = Geod(ellps="WGS84")
GRID = 1e-5  # degrees: 5 decimals, about 1 m
SOURCE_TEXT = "DeepStateMap.live via cyterat/deepstate-map-data"
FILE_RE = re.compile(r"^deepstatemap_data_(\d{8})\.geojson$")
# (file, zone), innermost first
LAYERS = [
    ("not_controlled.geojson", "not_controlled"),
    ("buffer_20km.geojson", "buffer_0_20km"),
    ("buffer_50km.geojson", "buffer_20_50km"),
]


class UpdateError(Exception):
    """Bad input or result: nothing may be written."""


# ---------- input ----------

def load_config():
    return yaml.safe_load((ROOT / "config.yml").read_text(encoding="utf-8"))


def pick_latest(names):
    """Return (date, name) of the newest source file."""
    found = []
    for name in names:
        m = FILE_RE.match(name)
        if m:
            try:
                found.append((datetime.strptime(m[1], "%Y%m%d").date(), name))
            except ValueError:
                pass
    if not found:
        raise UpdateError("no deepstatemap_data_YYYYMMDD.geojson files in the source")
    latest = max(found)
    if latest[0] > datetime.now(timezone.utc).date() + timedelta(days=1):
        raise UpdateError(f"source date is in the future: {latest[1]}")
    return latest


def find_latest(cfg):
    # The trees API is used because the contents API stops at 1000 files.
    src = cfg["source"]
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    url = f"https://api.github.com/repos/{src['repo']}/git/trees/{src['branch']}:{src['folder']}"
    r = requests.get(url, headers=headers, timeout=60)
    r.raise_for_status()
    tree = r.json()
    if tree.get("truncated"):
        raise UpdateError("source file list is truncated")
    return pick_latest(item["path"] for item in tree["tree"])


def download(cfg, name):
    src = cfg["source"]
    url = f"https://raw.githubusercontent.com/{src['repo']}/{src['branch']}/{src['folder']}/{name}"
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.json()


def polygons_of(geom):
    """Keep only polygonal parts (make_valid may also return lines and points)."""
    parts = [g for g in shapely.get_parts(geom, return_index=False)]
    out = []
    for g in parts:
        if g.geom_type == "GeometryCollection":
            out += polygons_of(g)
        elif g.geom_type == "MultiPolygon":
            out += list(g.geoms)
        elif g.geom_type == "Polygon" and not g.is_empty:
            out.append(g)
    return out


def read_geometry(collection, label):
    features = (collection or {}).get("features") or []
    polys = []
    for f in features:
        if f.get("geometry"):
            try:
                polys += polygons_of(shapely.make_valid(shapely.force_2d(shape(f["geometry"]))))
            except Exception as e:
                raise UpdateError(f"{label}: geometry cannot be read or repaired: {e}") from e
    geom = shapely.union_all(polys) if polys else MultiPolygon()
    if geom.is_empty or not geom.is_valid:
        raise UpdateError(f"{label}: geometry is empty or cannot be repaired")
    w, s, e, n = geom.bounds
    if not (20 < w and e < 42 and 43 < s and n < 54):
        raise UpdateError(f"{label}: coordinates are not WGS84 lon/lat within Ukraine: {geom.bounds}")
    return geom


# ---------- geometry ----------

def area_km2(geom):
    """Geodesic area on the WGS84 ellipsoid, holes subtracted."""
    total = 0.0
    for p in polygons_of(geom):
        # GeoJSON edges are straight in lon/lat, so densify before measuring geodesics.
        p = orient(shapely.segmentize(p, 0.01))
        total += GEOD.geometry_area_perimeter(p)[0]
    return total / 1e6


def simplify_m(geom, tolerance):
    """Simplify with a tolerance in metres.

    A plain axis scaling is used, so edges that are straight in lon/lat stay straight.
    """
    ky = 111_320.0
    kx = ky * math.cos(math.radians(49))
    scaled = shapely.transform(geom, lambda c: c * [kx, ky])
    scaled = scaled.simplify(tolerance, preserve_topology=True)
    return shapely.make_valid(shapely.transform(scaled, lambda c: c / [kx, ky]))


def drop_small(geom, min_km2):
    """Remove small parts and fill small holes."""
    keep = []
    for p in polygons_of(geom):
        holes = [r for r in p.interiors if area_km2(shapely.Polygon(r)) >= min_km2]
        p = shapely.Polygon(p.exterior, holes)
        if area_km2(p) >= min_km2:
            keep.append(p)
    return shapely.union_all(keep)


def densify_ring(ring, max_m=1000.0):
    """Coordinates of a ring with lon/lat-straight edges no longer than max_m."""
    pts = list(ring.coords)
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(1, math.ceil(GEOD.inv(x0, y0, x1, y1)[2] / max_m))
        out += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(1, n + 1)]
    return out


def geodesic_buffer(geom, distances_m, group=40):
    """Buffer geom by each distance, using a local AEQD projection per ~40 km of outline."""
    pieces = [[] for _ in distances_m]
    for poly in polygons_of(geom):
        for ring in (poly.exterior, *poly.interiors):
            pts = densify_ring(ring)
            for i in range(0, len(pts) - 1, group):
                chunk = pts[i:i + group + 1]
                lon, lat = LineString(chunk).envelope.centroid.coords[0]
                local = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m")
                fwd = Transformer.from_crs("EPSG:4326", local, always_xy=True)
                line = LineString(list(zip(*fwd.transform(*zip(*chunk)))))
                for k, d in enumerate(distances_m):
                    b = shapely.segmentize(line.buffer(d, quad_segs=32), 1000)
                    pieces[k].append(shapely.transform(
                        b, lambda x, y: fwd.transform(x, y, direction="INVERSE"), interleaved=False))
    return [shapely.union_all([geom, *(shapely.make_valid(p) for p in ps)]) for ps in pieces]


def partition(lines, zones, min_km2):
    """Split the plane by `lines` and return one geometry per zone.

    All layers are cut from the same noded linework on a 5-decimal grid, so shared
    borders have identical vertices: no overlaps and no gaps.
    `zones` is a list of tests, the first that contains a face wins.
    """
    noded = shapely.union_all(lines, grid_size=GRID)
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    groups = [[] for _ in zones]
    for z in zones:
        shapely.prepare(z)
    for face in faces:
        pt = face.representative_point()
        for k, z in enumerate(zones):
            if z.contains(pt):
                groups[k].append(face)
                break
    # Give slivers to the neighbouring zone with the longest shared border, or drop them.
    parts = [(k, p) for k, g in enumerate(groups) for p in polygons_of(shapely.union_all(g))]
    small = [area_km2(p) < min_km2 for _, p in parts]
    big = [[p for (k2, p), s in zip(parts, small) if k2 == k and not s] for k in range(len(zones))]
    merged = [shapely.union_all(g) for g in big]
    extra = [[] for _ in zones]
    for (_, p), s in zip(parts, small):
        if s:
            shared = [0.0 if m.is_empty else p.boundary.intersection(m.boundary).length for m in merged]
            if max(shared) > 0:
                extra[shared.index(max(shared))].append(p)
    return [shapely.union_all([m, *e]) for m, e in zip(merged, extra)]


def drop_isolated(inner, outer):
    """Keep only the parts of the inner band that share a border with the outer band."""
    keep, dropped = [], []
    for p in polygons_of(inner):
        (keep if p.intersection(outer).length > 0 else dropped).append(p)
    print(f"Isolated parts of the inner band removed: {len(dropped)}, "
          f"{sum(map(area_km2, dropped)):.1f} km2")
    return shapely.union_all(keep)


def build_layers(occupied, boundary, cfg):
    """Return [N, inner band, outer band]."""
    inner, outer = cfg["buffers_km"]["inner"], cfg["buffers_km"]["outer"]
    if not 0 < inner < outer:
        raise UpdateError("buffers_km must satisfy 0 < inner < outer")
    min_km2 = cfg["min_part_km2"]
    occ = simplify_m(occupied, cfg["simplify_m"])
    lines = [occ.boundary]
    n = occ
    if cfg["clip_to_boundary"]:
        ua = simplify_m(boundary, cfg["simplify_m"])
        lines.append(ua.boundary)
        n = shapely.intersection(occ, ua)
    n = drop_small(n, min_km2)
    if n.is_empty:
        raise UpdateError("no not-controlled area inside the boundary")
    # Buffers are built from the simplified N, i.e. from the geometry that is published.
    b_in, b_out = (simplify_m(b, cfg["simplify_buffer_m"])
                   for b in geodesic_buffer(n, [inner * 1000, outer * 1000]))
    lines += [b_in.boundary, b_out.boundary]
    zones = [n, b_in, b_out]
    if cfg["clip_to_boundary"]:
        zones = [n, shapely.intersection(b_in, ua), shapely.intersection(b_out, ua)]
    n, band_in, band_out = partition(lines, zones, min_km2)
    if cfg["drop_isolated_parts"]:
        band_in = drop_isolated(band_in, band_out)
    return [n, band_in, band_out]


# ---------- output ----------

def to_collection(geom, zone, data_date, updated):
    polys = [orient(p) for p in polygons_of(geom)]  # exterior rings counter-clockwise
    polys.sort(key=lambda p: -p.area)
    geom = MultiPolygon(polys)
    if geom.is_empty or not geom.is_valid:
        raise UpdateError(f"{zone}: result is empty or invalid")
    geometry = mapping(geom)
    geometry = {
        "type": "MultiPolygon",
        "coordinates": [[[[round(x, 5), round(y, 5)] for x, y in ring] for ring in poly]
                        for poly in geometry["coordinates"]],
    }
    # Validity and area are taken from exactly the numbers that are written.
    final = shape(geometry)
    if not final.is_valid:
        raise UpdateError(f"{zone}: result is invalid after rounding")
    return {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {
                "zone": zone,
                "data_date": data_date.isoformat(),
                "updated_utc": updated,
                "area_km2": round(area_km2(final), 2),
                "source": SOURCE_TEXT,
            },
            "geometry": geometry,
        }],
    }


def previous_properties():
    path = DATA / LAYERS[0][0]
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["features"][0]["properties"]


def check_area_change(new, old, limit_pct):
    change = abs(new - old) / old * 100
    if change > limit_pct:
        raise UpdateError(f"not_controlled area changed by {change:.1f} % "
                          f"({old} -> {new} km2), limit is {limit_pct} %")


def run(force=False):
    """Return True if the files were rewritten."""
    cfg = load_config()
    prev = previous_properties()
    data_date, name = find_latest(cfg)
    missing = any(not (DATA / f).exists() for f, _ in LAYERS)
    if prev and not force and not missing and data_date <= date.fromisoformat(prev["data_date"]):
        print(f"No new data: source {data_date}, published {prev['data_date']}")
        return False

    occupied = read_geometry(download(cfg, name), name)
    boundary = read_geometry(
        json.loads((ROOT / cfg["boundary"]).read_text(encoding="utf-8-sig")), "boundary")
    layers = build_layers(occupied, boundary, cfg)
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results = [to_collection(g, zone, data_date, updated) for g, (_, zone) in zip(layers, LAYERS)]
    if prev:
        check_area_change(results[0]["features"][0]["properties"]["area_km2"],
                          prev["area_km2"], cfg["max_area_change_pct"])

    # Everything is checked: only now touch data/.
    DATA.mkdir(exist_ok=True)
    for (file, _), result in zip(LAYERS, results):
        tmp = DATA / (file + ".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for file, _ in LAYERS:
        os.replace(DATA / (file + ".tmp"), DATA / file)
        props = json.loads((DATA / file).read_text(encoding="utf-8"))["features"][0]["properties"]
        print(f"{file}: {props['area_km2']} km2, {(DATA / file).stat().st_size / 1e6:.2f} MB, {props['data_date']}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="rebuild even if the source date is unchanged")
    args = ap.parse_args()
    try:
        changed = run(args.force)
    except (UpdateError, requests.RequestException, ValueError) as e:
        sys.exit(f"ERROR: {e}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"changed={'true' if changed else 'false'}\n")


if __name__ == "__main__":
    main()
