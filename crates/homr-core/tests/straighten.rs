//! Compares the straightening with the same steps in Python with OpenCV (tools/straighten.py): made-up photos of a
//! sheet, some of them in a shadow, and the recorded real ones.
use homr_core::*;
use homr_testdata::{private_file, read_npz, recorded_pages, Array, Stage};
use std::collections::BTreeMap;
use std::path::Path;

fn image(a: &Array) -> Image {
    let (h, w, c) = a.image_shape();
    Image::new(w, h, c, a.u8().to_vec())
}

/// Compares one photo, of which every `step`th row was stored, and returns whether it was straightened.
///
/// OpenCV's warp can differ by one level in single pixels, and the division by a dark ground makes more of it.
fn check(name: &str, photo: &Image, all: &BTreeMap<String, Array>, step: usize) -> Result<(), NotStraightened> {
    let get = |key: &str| all.get(&format!("{name}/{key}"));
    if let Some(why) = get("why") {
        let found = find_paper(photo).unwrap_err();
        assert_eq!(found as i32, why.i32()[0], "{name}");
        assert!(straighten(photo).is_none(), "{name}");
        return Err(found);
    }
    let s = straighten(photo).unwrap_or_else(|| panic!("{name} was not straightened"));
    for (a, b) in s.corners.iter().flatten().zip(get("corners").unwrap().f64()) {
        assert!((a - b).abs() < 1e-6, "corner of {name}: {a}, expected {b}");
    }
    let size = get("size").unwrap().i32();
    assert_eq!([s.image.width as i32, s.image.height as i32], size[..], "size of {name}");

    // Both matrices, and the corners of the page back in the photo.
    let m = get("matrix").unwrap().f64();
    let (w, h) = (size[0] as f64, size[1] as f64);
    for (i, (x, y)) in [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)].into_iter().enumerate() {
        let (px, py) = s.point_in_photo(x, y);
        let z = m[6] * x + m[7] * y + m[8];
        let (ex, ey) = ((m[0] * x + m[1] * y + m[2]) / z, (m[3] * x + m[4] * y + m[5]) / z);
        assert!((px - ex).abs() < 1e-6 && (py - ey).abs() < 1e-6, "{name}: {px} {py}, expected {ex} {ey}");
        let [cx, cy] = s.corners[i];
        assert!((px - cx).abs() < 0.01 && (py - cy).abs() < 0.01, "{name}: {px} {py} is not corner {cx} {cy}");
    }

    let rows = get("rows").unwrap();
    let (n, width, _) = rows.image_shape();
    assert_eq!((n, width), (s.image.height.div_ceil(step), s.image.width));
    let (mut off, mut most) = (0usize, 0);
    for (i, row) in rows.u8().chunks_exact(width).enumerate() {
        for (p, e) in s.image.row(i * step).iter().zip(row) {
            off += (p != e) as usize;
            most = most.max(p.abs_diff(*e));
        }
    }
    println!("{name}: {off} of {} pixels differ, by {most} at most", n * width);
    assert!(off * 10_000 <= n * width && most <= 10, "{name}: {off} pixels differ, by {most} at most");
    Ok(())
}

#[test]
fn made_up_photos() {
    let all = read_npz(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/straighten.npz"));
    let mut results = Vec::new();
    while let Some(photo) = all.get(&format!("{}/photo", results.len())) {
        results.push(check(&results.len().to_string(), &image(photo), &all, 16));
    }
    let count = |r| results.iter().filter(|&&x| x == r).count();
    println!("{results:?}");
    assert!(count(Ok(())) > 5, "{results:?}");
    assert!(count(Err(NotStraightened::StaffsBeyondEdges)) >= 2, "{results:?}");
    assert!(count(Err(NotStraightened::NoPaperEdges)) >= 1, "{results:?}");
    assert!(count(Err(NotStraightened::TooSmall)) >= 1, "{results:?}");
}

#[test]
#[ignore = "needs recordings of private photos"]
fn recorded_photos() {
    let all = read_npz(&private_file("straighten.npz"));
    let mut count = 0;
    // Few at a time, as each needs some hundred megabytes.
    for pages in recorded_pages().chunks(3) {
        std::thread::scope(|scope| {
            for page in pages {
                let name = page.parent().unwrap().parent().unwrap().file_name().unwrap().to_str().unwrap();
                if all.contains_key(&format!("{name}/size")) || all.contains_key(&format!("{name}/why")) {
                    count += 1;
                    let all = &all;
                    scope.spawn(move || check(name, &image(Stage::load(page, "prepare").array("input")), all, 64));
                }
            }
        });
    }
    assert!(count >= 10, "only {count} photos");
}

/// Pictures without a sheet, of any shape, must neither be straightened nor panic.
#[test]
fn odd_pictures() {
    for (w, h) in [(1, 1), (1, 5000), (800, 1), (801, 2), (5000, 3), (900, 40), (1000, 1000)] {
        for value in [0, 128, 255] {
            assert!(straighten(&Image::filled(w, h, 3, value)).is_none(), "{w}x{h}");
        }
        let mut seed = 1u32;
        let noise = (0..w * h * 3)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (seed >> 16) as u8
            })
            .collect();
        assert!(straighten(&Image::new(w, h, 3, noise)).is_none(), "noise {w}x{h}");
    }
    assert!(straighten(&Image::filled(0, 0, 3, 0)).is_none());
}
