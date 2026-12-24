//! Compares the functions that the straightening of pages needs with what OpenCV answered to the same inputs
//! (tools/make_straighten_cv_cases.py).
use homr_cv::*;
use homr_testdata::{read_npz, Array};
use std::collections::BTreeMap;
use std::path::Path;

type Case = BTreeMap<String, Array>;

fn cases(kind: &str, at_least: usize) -> Vec<Case> {
    let all = read_npz(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/straighten.npz"));
    let mut cases: BTreeMap<usize, Case> = BTreeMap::new();
    for (name, array) in all {
        let parts: Vec<&str> = name.split('/').collect();
        if parts[0] == kind {
            cases.entry(parts[1].parse().unwrap()).or_default().insert(parts[2].into(), array);
        }
    }
    assert!(cases.len() >= at_least, "{} cases of {kind}", cases.len());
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
fn medians_and_elliptic_closing() {
    for (i, c) in cases("filters", 60).iter().enumerate() {
        let img = image(&c["input"]);
        assert_eq!(median_blur(&img, 7), image(&c["median7"]), "median 7 of {i}");
        assert_eq!(median_blur(&img, 21), image(&c["median21"]), "median 21 of {i}");
        assert_eq!(close_ellipse(&img, 17), image(&c["close17"]), "close 17 of {i}");
        assert_eq!(close_ellipse(&img, 41), image(&c["close41"]), "close 41 of {i}");
    }
}

#[test]
fn gaussian() {
    for (i, c) in cases("gauss", 30).iter().enumerate() {
        let img = image(&c["input"]);
        assert_eq!(gaussian_blur(&img, 8.0), image(&c["sigma8"]), "sigma 8 of {i}");
        assert_eq!(gaussian_blur(&img, 2.3), image(&c["sigma2"]), "sigma 2.3 of {i}");
    }
}

#[test]
fn edges() {
    let mut found = 0;
    for (i, c) in cases("canny", 80).iter().enumerate() {
        let limits = c["limits"].i32();
        let edges = canny(&image(&c["input"]), limits[0], limits[1]);
        assert_eq!(edges, image(&c["output"]), "canny {i}");
        found += edges.data.iter().filter(|&&v| v > 0).count();
    }
    assert!(found > 1000, "only {found} edge pixels");
}

/// The labels numbered anew in the order of a scan.
fn renumbered(labels: &[u32]) -> Vec<u32> {
    let mut names = BTreeMap::from([(0, 0)]);
    labels
        .iter()
        .map(|&l| {
            let next = names.len() as u32;
            *names.entry(l).or_insert(next)
        })
        .collect()
}

#[test]
fn regions() {
    for (i, c) in cases("regions", 60).iter().enumerate() {
        let labels = |name: &str| c[name].i32().iter().map(|&v| v as u32).collect::<Vec<u32>>();
        let (sides, count) = connected_components(&image(&c["input"]), false);
        assert_eq!(sides, labels("sides"), "sides of {i}");
        assert_eq!(count as u32, sides.iter().max().unwrap() + 1);
        let (corners, _) = connected_components(&image(&c["input"]), true);
        assert_eq!(corners, renumbered(&labels("corners")), "corners of {i}");
    }
}

#[test]
fn outlines() {
    for (i, c) in cases("approx", 200).iter().enumerate() {
        let p = points(&c["input"]);
        assert_eq!(arc_length(&p), c["length"].f64()[0], "length of {i}");
        assert_eq!(approx_poly_dp(&p, c["epsilon"].f64()[0]), points(&c["output"]), "approx {i}: {p:?}");
    }
}

/// OpenCV's native build computes with fused multiply-adds: single values may differ by one level.
#[test]
fn perspective_within_one_level() {
    let (mut off, mut total) = (0, 0);
    for (i, c) in cases("warp", 40).iter().enumerate() {
        let expected = image(&c["output"]);
        let p = c["corners"].f64();
        let corners = [0, 1, 2, 3].map(|i| [p[2 * i] as f32, p[2 * i + 1] as f32]);
        let (w, h) = (expected.width as f32, expected.height as f32);
        let m = get_perspective_transform(&corners, &[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]).unwrap();
        for (a, b) in m.iter().zip(c["matrix"].f64()) {
            assert!((a - b).abs() <= 1e-9 * b.abs().max(1e-3), "matrix {i}: {a}, expected {b}");
        }
        let back = invert_matrix(&m).unwrap();
        let actual = warp_perspective_cubic(&image(&c["input"]), &back, expected.width, expected.height);
        for (a, b) in actual.data.iter().zip(&expected.data) {
            assert!(a.abs_diff(*b) <= 1, "warp {i}: {a}, expected {b}");
            off += (a != b) as usize;
            total += 1;
        }
    }
    println!("warp: {off} of {total} values differ by one level");
    assert!(off * 1000 <= total, "{off} of {total} values differ");
}

#[test]
fn no_perspective_from_points_on_a_line() {
    let line = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    assert_eq!(get_perspective_transform(&line, &[[0.0, 0.0], [9.0, 0.0], [9.0, 9.0], [0.0, 9.0]]), None);
}

#[test]
fn division() {
    let c = &cases("divide", 1)[0];
    assert_eq!(divide(&image(&c["a"]), &image(&c["b"]), 255.0), image(&c["output"]));
}

#[test]
fn shrinking() {
    for (i, c) in cases("area", 80).iter().enumerate() {
        let expected = image(&c["output"]);
        assert_eq!(resize_area(&image(&c["input"]), expected.width, expected.height), expected, "area {i}");
    }
}

/// `warp_cubic` is not OpenCV's, but between its pixels an image must come out as from the perspective warp.
#[test]
fn warp_cubic_like_the_perspective_one() {
    let (w, h) = (97, 61);
    let image = Image::new(w, h, 1, (0..w * h).map(|i| (i * i % 251) as u8).collect());
    let back = [0.9, 0.05, 3.3, -0.04, 0.8, 5.7, 0.0, 0.0, 1.0];
    let expected = warp_perspective_cubic(&image, &back, 90, 60);
    let place = |x: usize, y: usize| {
        let (x, y) = transform_point(&back, x as f64, y as f64);
        (x as f32, y as f32)
    };
    let warped = warp_cubic(&image, 90, 60, place);
    let mut compared = 0;
    for (i, (a, b)) in warped.data.iter().zip(&expected.data).enumerate() {
        let (x, y) = place(i % 90, i / 90);
        if x >= 1.0 && y >= 1.0 && x < (w - 3) as f32 && y < (h - 3) as f32 {
            assert!(a.abs_diff(*b) <= 1, "{a} instead of {b} at {x} {y}");
            compared += 1;
        }
    }
    assert!(compared > 3000, "{compared}");
    // Beyond the edges the image goes on.
    let beyond =
        warp_cubic(&Image::filled(9, 9, 1, 77), 5, 5, |x, y| (x as f32 * 50.0 - 100.0, y as f32 * 50.0 - 100.0));
    assert!(beyond.data.iter().all(|&v| v == 77));
    assert_eq!(warp_cubic(&Image::filled(9, 9, 1, 77), 5, 5, |_, _| (f32::NAN, f32::NAN)).data, [77; 25]);
    assert_eq!(warp_cubic(&Image::filled(3, 9, 1, 77), 2, 2, |_, _| (0.0, 0.0)).data, [0; 4]);
}
