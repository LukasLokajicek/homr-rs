//! Compares homr-cv with what OpenCV and Pillow answered to the same inputs (tools/make_cv_cases.py).
use homr_cv::*;
use homr_testdata::{read_npz, Array};
use std::collections::BTreeMap;
use std::path::Path;

type Case = BTreeMap<String, Array>;

fn cases(kind: &str, expected: usize) -> Vec<Case> {
    let all = read_npz(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/cases.npz"));
    let mut cases: BTreeMap<usize, Case> = BTreeMap::new();
    for (name, array) in all {
        let parts: Vec<&str> = name.split('/').collect();
        if parts[0] == kind {
            cases.entry(parts[1].parse().unwrap()).or_default().insert(parts[2].into(), array);
        }
    }
    assert_eq!(cases.len(), expected, "{kind}");
    cases.into_values().collect()
}

fn image(a: &Array) -> Image {
    let (h, w, c) = a.image_shape();
    Image::new(w, h, c, a.u8().to_vec())
}

fn points(a: &Array) -> Vec<Point> {
    a.i32().chunks_exact(2).map(|p| Point { x: p[0], y: p[1] }).collect()
}

#[test]
fn pixels_and_blur() {
    for (i, c) in cases("gray", 12).iter().enumerate() {
        assert_eq!(bgr_to_gray(&image(&c["input"])), image(&c["output"]), "gray {i}");
    }
    for (i, c) in cases("blur", 12).iter().enumerate() {
        assert_eq!(blur(&image(&c["input"]), 7, 7), image(&c["output"]), "blur {i}");
    }
    for c in cases("threshold", 7) {
        let t = c["t"].i32()[0];
        assert_eq!(threshold_binary(&image(&c["input"]), t, 255), image(&c["output"]), "threshold {t}");
    }
}

#[test]
fn morphology() {
    for (i, c) in cases("morph", 60).iter().enumerate() {
        let img = image(&c["input"]);
        assert_eq!(close(&img, 7, 7), image(&c["close7"]), "close {i}");
        assert_eq!(erode(&img, 9, 9), image(&c["erode9"]), "erode {i}");
        assert_eq!(dilate(&img, 5, 5), image(&c["dilate5"]), "dilate {i}");
        assert_eq!(dilate(&img, 4, 3), image(&c["dilate4x3"]), "dilate 4x3 {i}");
        assert_eq!(erode(&img, 4, 3), image(&c["erode4x3"]), "erode 4x3 {i}");
    }
}

#[test]
fn contours_and_their_shapes() {
    let mut total = 0;
    for (i, c) in cases("contours", 200).iter().enumerate() {
        let found = find_external_contours(&image(&c["input"]));
        let lengths: Vec<i32> = found.iter().map(|c| c.len() as i32).collect();
        assert_eq!(lengths, c["lengths"].i32(), "contours {i}");
        assert_eq!(found.concat(), points(&c["points"]), "contours {i}");
        let areas: Vec<f64> = found.iter().map(|c| contour_area(c)).collect();
        assert_eq!(areas, c["area"].f64(), "area {i}");
        let rects: Vec<i32> =
            found.iter().map(|c| bounding_rect(c)).flat_map(|r| [r.x, r.y, r.width, r.height]).collect();
        assert_eq!(rects, c["rect"].i32(), "rect {i}");
        let hulls: Vec<Point> = found.iter().flat_map(|c| convex_hull(c)).collect();
        assert_eq!(hulls, points(&c["hull_points"]), "hulls {i}");
        total += found.len();
    }
    assert!(total > 1000, "only {total} contours");
}

#[test]
fn hulls_of_random_points() {
    for (i, c) in cases("hull", 200).iter().enumerate() {
        assert_eq!(convex_hull(&points(&c["input"])), points(&c["output"]), "hull {i}");
    }
}

#[test]
fn polygons() {
    for (i, c) in cases("fill", 300).iter().enumerate() {
        let expected = image(&c["output"]);
        let mut img = Image::filled(expected.width, expected.height, 1, 1);
        let p = points(&c["points"]);
        fill_poly(&mut img, &[&p], 0);
        assert_eq!(img, expected, "polygon {i}: {p:?}");
    }
}

#[test]
fn several_polygons_at_once() {
    for (i, c) in cases("fills", 60).iter().enumerate() {
        let expected = image(&c["output"]);
        let mut img = Image::filled(expected.width, expected.height, 1, 1);
        let all = points(&c["points"]);
        let mut rest = &all[..];
        let polygons: Vec<&[Point]> = c["lengths"]
            .i32()
            .iter()
            .map(|&n| {
                let (polygon, after) = rest.split_at(n as usize);
                rest = after;
                polygon
            })
            .collect();
        fill_poly(&mut img, &polygons, 0);
        assert_eq!(img, expected, "polygons {i}");
    }
}

#[test]
fn bicubic_resize() {
    for (i, c) in cases("resample", 60).iter().enumerate() {
        let expected = image(&c["output"]);
        assert_eq!(resample_bicubic(&image(&c["input"]), expected.width, expected.height), expected, "resample {i}");
    }
}

/// OpenCV's native build rounds the interpolation with fused multiply-adds: single pixels may differ by one level.
#[test]
fn clahe_within_one_level() {
    let (mut off, mut total) = (0, 0);
    for (i, c) in cases("clahe", 30).iter().enumerate() {
        let (actual, expected) = (clahe(&image(&c["input"]), 1.0, 8, 8), image(&c["output"]));
        for (a, b) in actual.data.iter().zip(&expected.data) {
            assert!(a.abs_diff(*b) <= 1, "clahe {i}: {a}, expected {b}");
            off += (a != b) as usize;
            total += 1;
        }
    }
    println!("clahe: {off} of {total} pixels differ by one level");
    assert!(off * 1000 <= total, "{off} of {total} pixels differ");
}
