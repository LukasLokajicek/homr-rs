//! Times the preparation of recorded pages, step by step: cargo run --release --example time_prepare [page name part]
use homr_core::*;
use homr_testdata::{recorded_pages, Stage};
use std::time::Instant;

fn best<T>(mut run: impl FnMut() -> T) -> (f64, T) {
    let mut result = None;
    let mut time = f64::MAX;
    for _ in 0..5 {
        let started = Instant::now();
        result = Some(run());
        time = time.min(started.elapsed().as_secs_f64() * 1000.0);
    }
    (time, result.unwrap())
}

fn main() {
    let part = std::env::args().nth(1).unwrap_or_default();
    for page in recorded_pages().iter().filter(|p| p.to_string_lossy().contains(&part)) {
        let r = Stage::load(page, "prepare");
        let a = r.array("input");
        let (h, w, c) = a.image_shape();
        let input = Image::new(w, h, c, a.u8().to_vec());
        let (crop_ms, crop) = best(|| autocrop(&input));
        let crop = crop.map_or(input, |c| c.0);
        let (resize_ms, small) = best(|| resize_image(&crop));
        let (clahe_ms, _) = best(|| apply_clahe(&small));
        println!(
            "{w}x{h}: autocrop {crop_ms:.0} ms, resize {resize_ms:.0} ms, CLAHE {clahe_ms:.0} ms  {}",
            page.display()
        );
    }
}
