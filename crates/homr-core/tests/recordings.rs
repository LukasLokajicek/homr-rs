//! Compares the preparation of a page with recordings of native homr on whole photos.
use homr_core::*;
use homr_testdata::{recorded_pages, Array, Stage};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

fn image(a: &Array) -> Image {
    let (h, w, c) = a.image_shape();
    Image::new(w, h, c, a.u8().to_vec())
}

fn assert_same(actual: &Image, expected: &Image, what: &str) {
    assert_eq!(
        (actual.width, actual.height, actual.channels),
        (expected.width, expected.height, expected.channels),
        "{what}"
    );
    let off = actual.data.iter().zip(&expected.data).filter(|(a, b)| a != b).count();
    assert_eq!(off, 0, "{what}: {off} of {} values differ", expected.data.len());
}

/// Reads one recorded page and compares every step. Returns whether it was cropped.
fn check(page: &Path) -> bool {
    let name = page.display();
    let r = Stage::load(page, "prepare");
    let input = image(r.array("input"));
    let top_left: Vec<i32> = r.json["topLeft"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
    let expected = image(r.array("autocrop"));
    let (crop, at) = autocrop(&input).unwrap_or_else(|| (input.clone(), Point::default()));
    assert_eq!([at.x, at.y], top_left[..], "{name}");
    assert_same(&crop, &expected, &format!("{name} autocrop"));

    let whole = prepare(&input).unwrap();
    assert_same(&whole.image, &image(r.array("resized")), &format!("{name} resized"));
    assert_eq!(whole.cropped_size, (expected.width, expected.height));
    assert_eq!(whole.top_left, at);
    // OpenCV's native build may round the interpolation of CLAHE with fused multiply-adds.
    let clahe = image(r.array("clahe"));
    assert_eq!(whole.preprocessed.data.len(), clahe.data.len());
    let mut off = 0;
    for (a, b) in whole.preprocessed.data.iter().zip(&clahe.data) {
        assert!(a.abs_diff(*b) <= 1, "{name} clahe: {a}, expected {b}");
        off += (a != b) as usize;
    }
    println!("{name}: {off} of {} pixels off by one after CLAHE", clahe.data.len());
    assert!(off * 100_000 <= clahe.data.len(), "{name}: {off} pixels off");
    crop.data.len() != input.data.len()
}

#[test]
#[ignore = "needs recordings of private photos"]
fn prepares_pages_like_homr() {
    let pages = recorded_pages();
    let next = AtomicUsize::new(0);
    let cropped = AtomicUsize::new(0);
    // Reading the recordings takes most of the time: a few pages at once, as each needs about 200 MB.
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while let Some(page) = pages.get(next.fetch_add(1, Ordering::Relaxed)) {
                    cropped.fetch_add(check(page) as usize, Ordering::Relaxed);
                }
            });
        }
    });
    println!("{} pages, {} cropped", pages.len(), cropped.into_inner());
}
