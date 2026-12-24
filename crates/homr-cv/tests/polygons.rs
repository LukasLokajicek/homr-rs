//! Compares the functions for rotated rectangles, ellipses and polygons with OpenCV's answers
//! (tools/make_polygon_cases.py).
use homr_cv::*;
use homr_testdata::{read_npz, Array};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

fn data(name: &str) -> &'static Array {
    static DATA: OnceLock<BTreeMap<String, Array>> = OnceLock::new();
    &DATA.get_or_init(|| read_npz(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/polygons.npz")))[name]
}

/// Lists of points, stored one after the other.
fn point_lists(kind: &str) -> Vec<Vec<Point>> {
    let points: Vec<Point> =
        data(&format!("{kind}/points")).i32().chunks_exact(2).map(|p| Point { x: p[0], y: p[1] }).collect();
    let mut points = points.into_iter();
    let lengths = data(&format!("{kind}/lengths")).i32();
    lengths.iter().map(|&n| points.by_ref().take(n as usize).collect()).collect()
}

fn rect(v: &[f64]) -> RotatedRect {
    RotatedRect { center: (v[0], v[1]), size: (v[2], v[3]), angle: v[4] }
}

fn rects(name: &str) -> Vec<RotatedRect> {
    data(name).f64().chunks_exact(5).map(rect).collect()
}

#[test]
fn smallest_rectangles() {
    let (points, expected) = (point_lists("contours"), rects("contours/min_area_rect"));
    assert!(points.len() >= 1500 && points.len() == expected.len());
    for (p, expected) in points.iter().zip(&expected) {
        assert_eq!(&min_area_rect(p), expected, "{p:?}");
    }
}

#[test]
fn corners_of_rectangles() {
    let expected = data("box_points/output").f32();
    let input = rects("box_points/input");
    assert!(input.len() >= 2000);
    for (r, expected) in input.iter().zip(expected.chunks_exact(8)) {
        assert_eq!(box_points(r).map(|p| [p.0, p.1]).concat(), expected, "{r:?}");
    }
}

#[test]
fn outlines_of_ellipses() {
    let expected = point_lists("ellipse");
    let input = data("ellipse/input").i32();
    assert!(expected.len() >= 300 && input.len() == expected.len() * 8);
    for (v, expected) in input.chunks_exact(8).zip(&expected) {
        let points = ellipse_2_poly(Point { x: v[0], y: v[1] }, (v[2], v[3]), v[4], v[5], v[6], v[7]);
        assert_eq!(&points, expected, "{v:?}");
    }
}

#[test]
fn common_area_and_points_inside() {
    let lists = point_lists("pairs");
    let areas = data("pairs/area").f32();
    let tests = data("pairs/point_test").i32();
    assert!(areas.len() >= 4000 && lists.len() == areas.len() * 3);
    for ((lists, &area), tests) in lists.chunks_exact(3).zip(&areas).zip(tests.chunks_exact(6)) {
        let [a, b, around] = lists else { unreachable!() };
        assert_eq!(intersect_convex_convex(a, b), area, "{a:?} {b:?}");
        let answers: Vec<i32> = around.iter().map(|&p| point_polygon_test(b, p)).collect();
        assert_eq!(answers, tests, "{around:?} in {b:?}");
    }
}

#[test]
fn rectangles_that_intersect() {
    let (a, b, expected) = (rects("rects/a"), rects("rects/b"), data("rects/intersect").u8());
    assert!(a.len() >= 5000 && a.len() == expected.len());
    for ((a, b), &expected) in a.iter().zip(&b).zip(expected) {
        assert_eq!(rotated_rectangles_intersect(a, b), expected == 1, "{a:?} {b:?}");
    }
}

#[test]
fn ellipses_that_fit() {
    let points: Vec<_> = point_lists("contours").into_iter().filter(|p| p.len() >= 5).collect();
    let (expected, in_a_row) = (rects("contours/fit_ellipse"), rects("contours/fit_ellipse_in_a_row"));
    assert!(points.len() >= 500 && points.len() == expected.len() && points.len() == in_a_row.len());
    let mut one_rng = Rng::new(77);
    for (i, p) in points.iter().enumerate() {
        assert_eq!(fit_ellipse(p, &mut Rng::new(i as u32 + 1)), expected[i], "{p:?}");
        assert_eq!(fit_ellipse(p, &mut one_rng), in_a_row[i], "after others: {p:?}");
    }
}
