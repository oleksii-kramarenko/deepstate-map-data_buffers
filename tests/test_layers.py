"""Checks on the published files in data/ and on the bad-data guards.

Run from the repository root: python -m unittest discover -s tests -v
"""
import json
import random
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import shapely
from pyproj import CRS, Geod, Transformer
from shapely.geometry import Point, shape

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import update  # noqa: E402

GEOD = Geod(ellps="WGS84")
SAMPLES = 600


def geodesic_distance(pt, target, reach_deg=1.5):
    """Geodesic distance from pt to target, independent of the buffer code.

    In an AEQD projection centred on pt, distances from pt are exact, so the nearest
    point is found there and then measured with pyproj.Geod.
    """
    near = shapely.clip_by_rect(target, pt.x - reach_deg, pt.y - reach_deg, pt.x + reach_deg, pt.y + reach_deg)
    crs = CRS.from_proj4(f"+proj=aeqd +lat_0={pt.y} +lon_0={pt.x} +ellps=WGS84 +units=m")
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    local = shapely.transform(near, tr.transform, interleaved=False)
    line = shapely.shortest_line(Point(0, 0), local)
    lon, lat = tr.transform(*line.coords[-1], direction="INVERSE")
    return GEOD.inv(pt.x, pt.y, lon, lat)[2]


class PublishedFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = update.load_config()
        cls.fc = [json.loads((update.DATA / f).read_text(encoding="utf-8")) for f, _ in update.LAYERS]
        cls.geom = [shape(c["features"][0]["geometry"]) for c in cls.fc]
        raw = json.loads((update.ROOT / cls.cfg["boundary"]).read_text(encoding="utf-8-sig"))
        cls.boundary = update.read_geometry(raw, "boundary")
        cls.ua = update.simplify_m(cls.boundary, cls.cfg["simplify_m"])

    def test_boundary_includes_crimea(self):
        for name, lon, lat in [("Simferopol", 34.10, 44.95), ("Sevastopol", 33.60, 44.58), ("Kerch", 36.45, 45.35)]:
            self.assertTrue(self.boundary.contains(Point(lon, lat)), name)

    def test_structure_and_attributes(self):
        for c, (_, zone) in zip(self.fc, update.LAYERS):
            self.assertEqual(c["type"], "FeatureCollection")
            self.assertEqual(len(c["features"]), 1)
            f = c["features"][0]
            self.assertEqual(f["geometry"]["type"], "MultiPolygon")
            self.assertEqual(set(f["properties"]), {"zone", "data_date", "updated_utc", "area_km2", "source"})
            self.assertEqual(f["properties"]["zone"], zone)
            date.fromisoformat(f["properties"]["data_date"])
        self.assertEqual(len({c["features"][0]["properties"]["data_date"] for c in self.fc}), 1)

    def test_valid_and_rfc7946(self):
        for g, (name, _) in zip(self.geom, update.LAYERS):
            self.assertTrue(g.is_valid, name)
            for p in g.geoms:
                self.assertTrue(p.exterior.is_ccw, name)
                self.assertFalse(any(r.is_ccw for r in p.interiors), name)
                self.assertGreaterEqual(update.area_km2(p), self.cfg["min_part_km2"] * 0.99, name)
            for x, y in shapely.get_coordinates(g):
                self.assertEqual((x, y), (round(x, 5), round(y, 5)))

    def test_area_attribute(self):
        for c, g in zip(self.fc, self.geom):
            self.assertAlmostEqual(c["features"][0]["properties"]["area_km2"], update.area_km2(g), delta=0.01)

    def test_no_overlaps_no_gaps(self):
        n, a, b = self.geom
        overlap = sum(update.area_km2(x.intersection(y)) for x, y in [(n, a), (n, b), (a, b)])
        self.assertLessEqual(overlap, 0.1)
        # A gap is a hole in the union that the outer buffer should have covered.
        # Holes that touch neither band are the isolated parts removed on purpose.
        union = shapely.union_all(self.geom)
        bands = shapely.union_all([a, b])
        gaps = 0.0
        for p in update.polygons_of(union):
            for r in p.interiors:
                hole = shapely.Polygon(r)
                if self.cfg["drop_isolated_parts"] and hole.intersection(bands).length == 0:
                    continue
                pt = hole.representative_point()
                if geodesic_distance(pt, n) < self.cfg["buffers_km"]["outer"] * 1000 * 0.995:
                    if self.ua.contains(pt):
                        gaps += update.area_km2(hole)
        self.assertLessEqual(gaps, 0.1)
        # The parts add up to the whole.
        self.assertAlmostEqual(sum(map(update.area_km2, self.geom)), update.area_km2(union), delta=0.1)

    def test_no_isolated_parts(self):
        if self.cfg["drop_isolated_parts"]:
            for p in self.geom[1].geoms:
                self.assertGreater(p.intersection(self.geom[2]).length, 0, p.representative_point())

    def test_front_is_covered(self):
        """Uncovered land next to the outer band must not touch N or the inner band."""
        n, a, b = self.geom
        if not self.cfg["clip_to_boundary"]:
            self.skipTest("needs the boundary")
        rest = [p for p in update.polygons_of(self.ua.difference(shapely.union_all(self.geom)))
                if update.area_km2(p) >= 0.01 and p.intersection(b).length > 0.001]
        self.assertTrue(rest)
        for p in rest:
            for inner in (n, a):
                self.assertLess(p.intersection(inner).length, 1e-4, p.representative_point())

    def test_inside_boundary(self):
        if self.cfg["clip_to_boundary"]:
            outside = shapely.union_all(self.geom).difference(self.ua)
            # 5-decimal rounding moves the border by up to 1 m
            self.assertLess(outside.difference(self.ua.buffer(2e-5)).area, 1e-9)

    def _check_accuracy(self, covered, km):
        """Sample the outer edge of `covered`, skipping stretches cut by the boundary."""
        n = self.geom[0]
        # Where isolated parts were removed, the edge of N itself is exposed: not a buffer
        # edge. test_front_is_covered checks that this never happens along the front.
        edge = covered.boundary.difference(n.boundary)
        if self.cfg["clip_to_boundary"]:
            edge = edge.difference(self.ua.boundary.buffer(0.001))
        rng = random.Random(1)
        pts = [edge.interpolate(rng.uniform(0, edge.length)) for _ in range(SAMPLES)]
        d = [geodesic_distance(p, n) for p in pts]
        worst = max(abs(x - km * 1000) for x in d)
        print(f"\n  {km} km: {len(d)} points, min {min(d):.0f} m, max {max(d):.0f} m, "
              f"worst deviation {worst / km / 10:.3f} %")
        self.assertGreaterEqual(len(d), 500)
        self.assertLessEqual(worst, km * 1000 * 0.005)

    def test_accuracy_inner(self):
        n, a, _ = self.geom
        self._check_accuracy(shapely.union_all([n, a]), self.cfg["buffers_km"]["inner"])

    def test_accuracy_outer(self):
        self._check_accuracy(shapely.union_all(self.geom), self.cfg["buffers_km"]["outer"])


class BadDataGuards(unittest.TestCase):
    """update.run() must raise and leave the published files untouched."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for f, _ in update.LAYERS:
            (self.dir / f).write_bytes((update.DATA / f).read_bytes())
        self.before = {p.name: p.read_bytes() for p in self.dir.iterdir()}
        p = mock.patch.object(update, "DATA", self.dir)
        p.start()
        self.addCleanup(p.stop)
        self.published = date.fromisoformat(update.previous_properties()["data_date"])

    def run_with(self, payload, day=None, force=True):
        day = day or self.published
        with mock.patch.object(update, "find_latest", return_value=(day, "x.geojson")), \
                mock.patch.object(update, "download", return_value=payload) as dl:
            return update.run(force), dl

    def assert_rejected(self, payload):
        with self.assertRaises(update.UpdateError) as e:
            self.run_with(payload)
        self.assertEqual({p.name: p.read_bytes() for p in self.dir.iterdir()}, self.before)
        return str(e.exception)

    def test_empty_source(self):
        self.assert_rejected({"type": "FeatureCollection", "features": []})
        self.assert_rejected({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry": None}]})

    def test_broken_geometry(self):
        self.assert_rejected({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry": {
                "type": "Polygon", "coordinates": [[[37, 48], [38, 48], [37, 48], [37, 48]]]}}]})

    def test_area_jump(self):
        box = {"type": "Feature", "properties": {}, "geometry": {
            "type": "Polygon", "coordinates": [[[37, 48], [38, 48], [38, 49], [37, 49], [37, 48]]]}}
        self.assertIn("changed by", self.assert_rejected({"type": "FeatureCollection", "features": [box]}))

    def test_same_date_does_nothing(self):
        changed, dl = self.run_with(None, force=False)
        self.assertFalse(changed)
        dl.assert_not_called()

    def test_pick_latest(self):
        names = ["deepstatemap_data_20260101.geojson", "deepstatemap_data_20251231.geojson",
                 "deepstatemap_data_20269999.geojson", "readme.md"]
        self.assertEqual(update.pick_latest(names), (date(2026, 1, 1), names[0]))
        with self.assertRaises(update.UpdateError):
            update.pick_latest(["readme.md"])


if __name__ == "__main__":
    unittest.main()
