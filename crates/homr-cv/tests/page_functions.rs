//! Compares the functions homr calls after preparing the page with what OpenCV answered to the same inputs
//! (tools/make_cv_page_cases.py), and with corner cases chosen by an independent tester (corner_cases.npz).
use homr_cv::*;
use homr_testdata::{read_npz, Array};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

type Case = BTreeMap<String, Array>;

/// The cases of a kind, at least `expected` of them.
fn cases(kind: &str, expected: usize) -> &'static [Case] {
    static ALL: OnceLock<BTreeMap<String, Vec<Case>>> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
        let paths = match std::env::var_os("HOMR_CV_PAGE_CASES") {
            Some(path) => vec![path.into()],
            None => vec![data.join("page_cases.npz"), data.join("corner_cases.npz")],
        };
        let mut kinds: BTreeMap<String, BTreeMap<usize, Case>> = BTreeMap::new();
        for (name, array) in paths.iter().flat_map(|path| read_npz(path)) {
            let parts: Vec<&str> = name.split('/').collect();
            let cases = kinds.entry(parts[0].into()).or_default();
            cases.entry(parts[1].parse().unwrap()).or_default().insert(parts[2].into(), array);
        }
        kinds.into_iter().map(|(kind, cases)| (kind, cases.into_values().collect())).collect()
    });
    let cases = &all[kind];
    assert!(cases.len() >= expected, "{kind}: {}", cases.len());
    cases
}

fn image(a: &Array) -> Image {
    let (h, w, c) = a.image_shape();
    Image::new(w, h, c, a.u8().to_vec())
}

fn as_floats(image: &Image) -> FloatImage {
    let mut floats = FloatImage::from(image);
    floats.data.iter_mut().for_each(|v| *v /= 255.0);
    floats
}

fn f32s(a: &Array) -> Vec<f32> {
    assert_eq!(a.dtype, "<f4");
    a.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn pairs(a: &Array) -> Vec<(f32, f32)> {
    f32s(a).chunks_exact(2).map(|p| (p[0], p[1])).collect()
}

fn points(a: &Array) -> Vec<Point> {
    a.i32().chunks_exact(2).map(|p| Point { x: p[0], y: p[1] }).collect()
}

/// Counts pixels that differ, by one level at most.
#[derive(Default)]
struct Levels {
    off: usize,
    total: usize,
}

impl Levels {
    fn compare(&mut self, name: &str, actual: &[u8], expected: &[u8]) {
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!(a.abs_diff(*b) <= 1, "{name}: {a} at {i}, expected {b}");
            self.off += (a != b) as usize;
        }
        self.total += actual.len();
    }

    /// At most one in `rarely` differs.
    fn check(&self, name: &str, rarely: usize) {
        println!("{name}: {} of {} pixels differ by one level", self.off, self.total);
        assert!(self.off * rarely <= self.total, "{name}: {} of {}", self.off, self.total);
    }
}

fn assert_close(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance, "{name}: {a} at {i}, expected {b}");
    }
}

#[test]
fn structuring_elements() {
    for (i, c) in cases("element", 100).iter().enumerate() {
        let make = [Kernel::rect, Kernel::cross, Kernel::ellipse];
        for (k, make) in make.iter().enumerate() {
            let expected = image(&c[&k.to_string()]);
            let actual: Vec<u8> = make(expected.width, expected.height).ones.iter().map(|&o| o as u8).collect();
            assert_eq!(actual, expected.data, "element {i}, shape {k}");
        }
    }
}

#[test]
fn morphology_with_any_kernel() {
    for (i, c) in cases("morph", 36).iter().enumerate() {
        let img = image(&c["input"]);
        let k = image(&c["kernel"]);
        let kernel = Kernel::new(k.width, k.height, k.data.iter().map(|&v| v != 0).collect());
        assert_eq!(dilate_with(&img, &kernel), image(&c["dilate"]), "dilate {i}");
        assert_eq!(erode_with(&img, &kernel), image(&c["erode"]), "erode {i}");
        assert_eq!(close_with(&img, &kernel, 1), image(&c["close"]), "close {i}");
        assert_eq!(close_with(&img, &kernel, 2), image(&c["close2"]), "close twice {i}");
        let floats = as_floats(&img);
        assert_eq!(dilate_float(&floats, &kernel).data, f32s(&c["dilate_f"]), "dilate floats {i}");
        assert_eq!(erode_float(&floats, &kernel).data, f32s(&c["erode_f"]), "erode floats {i}");
        assert_eq!(close_float(&floats, &kernel).data, f32s(&c["close_f"]), "close floats {i}");
    }
}

#[test]
fn thresholds_and_masks() {
    for (i, c) in cases("otsu", 40).iter().enumerate() {
        let img = image(&c["input"]);
        let t = otsu_threshold(&img);
        assert_eq!(t, c["t"].i32()[0], "otsu {i}");
        assert_eq!(threshold_binary_inv(&img, t, 1), image(&c["output"]), "otsu {i}");
    }
    for c in cases("threshold", 7) {
        let t = c["t"].i32()[0];
        assert_eq!(threshold_binary_inv(&image(&c["input"]), t, 255), image(&c["inverted"]), "threshold {t}");
        let floats = FloatImage::new(31, 20, 1, f32s(&c["floats"]));
        assert_eq!(threshold_binary_float(&floats, t as f32, 7.0).data, f32s(&c["output_f"]), "threshold {t}");
    }
    for (i, c) in cases("masked", 10).iter().enumerate() {
        assert_eq!(masked(&image(&c["input"]), &image(&c["mask"])), image(&c["output"]), "masked {i}");
    }
    assert_eq!(gray_to_bgr(&Image::new(2, 1, 1, vec![3, 9])), Image::new(2, 1, 3, vec![3, 3, 3, 9, 9, 9]));
}

#[test]
fn contours_in_order() {
    let mut total = 0;
    for (i, c) in cases("contours", 90).iter().enumerate() {
        for (name, retrieval) in [("tree", Retrieval::Tree), ("list", Retrieval::List)] {
            let found = find_contours(&image(&c["input"]), retrieval);
            let lengths: Vec<i32> = found.iter().map(|c| c.len() as i32).collect();
            assert_eq!(lengths, c[&format!("{name}_lengths")].i32(), "{name} {i}");
            assert_eq!(found.concat(), points(&c[&format!("{name}_points")]), "{name} {i}");
            total += found.len();
        }
    }
    assert!(total > 2000, "only {total} contours");
}

#[test]
fn convex_polygons() {
    for (i, c) in cases("convex", 150).iter().enumerate() {
        let expected = image(&c["output"]);
        let mut img = Image::filled(expected.width, expected.height, 1, 0);
        let p = points(&c["points"]);
        fill_convex_poly(&mut img, &p, 255);
        assert_eq!(img, expected, "polygon {i}: {p:?}");
    }
}

#[test]
fn filters() {
    for (i, c) in cases("filter", 30).iter().enumerate() {
        let (h, w, _) = c["kernel"].image_shape();
        let kernel: Vec<f64> = c["kernel"].i32().iter().map(|&v| v as f64).collect();
        assert_eq!(filter_2d(&image(&c["input"]), &kernel, w, h), c["output"].f64(), "filter {i}");
    }
}

#[test]
fn resizes() {
    for (i, c) in cases("resize", 72).iter().enumerate() {
        let img = image(&c["input"]);
        let expected = image(&c["linear"]);
        assert_eq!(resize_linear(&img, expected.width, expected.height), expected, "linear {i}");
        assert_eq!(resize_area(&img, expected.width, expected.height), image(&c["area"]), "area {i}");
    }
    for (i, c) in cases("resize_f", 15).iter().enumerate() {
        let img = as_floats(&image(&c["input"]));
        let (h, w, _) = c["linear"].image_shape();
        assert_close(&format!("linear {i}"), &resize_linear_float(&img, w, h).data, &f32s(&c["linear"]), 2e-7);
        assert_close(&format!("area {i}"), &resize_area_float(&img, w, h).data, &f32s(&c["area"]), 1e-6);
    }
}

fn matrix(a: &Array) -> Affine {
    a.f64().try_into().unwrap()
}

#[test]
fn affine_transforms() {
    for (i, c) in cases("affine", 80).iter().enumerate() {
        let triangle = |name: &str| -> [(f32, f32); 3] { pairs(&c[name]).try_into().unwrap() };
        let m = get_affine_transform(&triangle("src"), &triangle("dst"));
        assert_eq!(m, matrix(&c["output"]), "affine {i}");
        assert_eq!(invert_affine_transform(&m), matrix(&c["inverse"]), "inverse {i}");
        let r = bounding_rect_float(&triangle("dst"));
        assert_eq!([r.x, r.y, r.width, r.height], c["bounds"].i32()[..], "bounds {i}");
    }
}

/// Intel's IPP, which OpenCV uses here, rounds in ways that depend on the place in a vector.
#[test]
fn affine_warps() {
    let mut levels = Levels::default();
    for (i, c) in cases("warp", 81).iter().enumerate() {
        let expected = image(&c["output"]);
        let fill = c["fill"].i32()[0] as u8;
        let actual = warp_affine(&image(&c["input"]), &matrix(&c["m"]), expected.width, expected.height, fill);
        levels.compare(&format!("warp {i}"), &actual.data, &expected.data);
    }
    levels.check("warp", 50_000);
}

#[test]
fn remaps() {
    for (i, c) in cases("remap", 20).iter().enumerate() {
        let (_, width, _) = c["x"].image_shape();
        let actual = remap(&as_floats(&image(&c["input"])), &f32s(&c["x"]), &f32s(&c["y"]), width, 0.0);
        assert_close(&format!("remap {i}"), &actual.data, &f32s(&c["output"]), 2e-7);
    }
}

#[test]
fn delaunay_triangles() {
    let mut total = 0;
    for (i, c) in cases("delaunay", 30).iter().enumerate() {
        let r = c["rect"].i32();
        let mut subdivision = Subdivision::new(Rect { x: r[0], y: r[1], width: r[2], height: r[3] });
        for p in pairs(&c["points"]) {
            subdivision.insert(p).unwrap();
        }
        let triangles = subdivision.triangles();
        assert_eq!(triangles.concat(), pairs(&c["output"]), "delaunay {i}");
        assert!(subdivision.insert((r[0] as f32 - 1.0, r[1] as f32)).is_err());
        total += triangles.len();
    }
    assert!(total > 1000, "only {total} triangles");
}

/// The picture of page size that the script makes too.
fn page(width: usize, height: usize, channels: usize) -> Image {
    let mut data = Vec::with_capacity(width * height * channels);
    for y in 0..height {
        for x in 0..width {
            data.extend((0..channels).map(|c| ((x * x * 3 + y * (x >> 3) + y * y * 5 + 40 * c) >> 6) as u8));
        }
    }
    Image::new(width, height, channels, data)
}

/// One number for all values, as the script computes it.
fn digest(data: &[u8]) -> Vec<i32> {
    let sum = data.iter().enumerate().fold(0u64, |sum, (i, &v)| {
        let factor = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        sum.wrapping_add((v as u64 + 1).wrapping_mul(factor ^ (factor >> 29)))
    });
    vec![sum as u32 as i32, (sum >> 32) as u32 as i32]
}

#[test]
fn page_size_images() {
    let c = &cases("page", 1)[0];
    let (w, h) = (1920, 2715);
    assert_eq!(c["size"].i32(), [h as i32, w as i32]);
    let gray = page(w, h, 1);
    let blocks = page(w / 15, h / 15, 1);
    let mut binary = Image::filled(w, h, 1, 0);
    for y in 0..h {
        for x in 0..w {
            let dot = y % 40 == 0 && x % 7 == 0;
            binary.data[y * w + x] = ((blocks.data[y / 15 * blocks.width + x / 15] > 128) != dot) as u8;
        }
    }
    assert_eq!(otsu_threshold(&gray), c["otsu"].i32()[0]);
    let opened = dilate_with(&erode_with(&binary, &Kernel::ellipse(5, 3)), &Kernel::ellipse(9, 3));
    assert_eq!(digest(&opened.data), c["opened"].i32());
    assert_eq!(digest(&dilate_with(&binary, &Kernel::ellipse(1, 2)).data), c["thick"].i32());
    let noise = filter_2d(&gray, &[1.0, -2.0, 1.0, -2.0, 4.0, -2.0, 1.0, -2.0, 1.0], 3, 3);
    assert_eq!(noise.iter().map(|v| v.abs()).sum::<f64>(), c["noise"].f64()[0]);
    for (name, retrieval) in [("tree", Retrieval::Tree), ("list", Retrieval::List)] {
        let found = find_contours(&binary, retrieval);
        assert_eq!(found.len() as i32, c[&format!("count_{name}")].i32()[0], "{name}");
        let coordinates: Vec<u8> = found.iter().flatten().flat_map(|p| [p.x as u8, p.y as u8]).collect();
        assert_eq!(digest(&coordinates), c[&format!("points_{name}")].i32(), "{name}");
    }
    let bgr = page(w, h, 3);
    for (tw, th) in [(1279, 1808), (960, 1357), (2201, 3111), (480, 679)] {
        assert_eq!(digest(&resize_linear(&gray, tw, th).data), c[&format!("linear_{tw}")].i32(), "linear {tw}");
        assert_eq!(digest(&resize_linear(&bgr, tw, th).data), c[&format!("linear3_{tw}")].i32(), "linear, BGR {tw}");
        assert_eq!(digest(&resize_area(&gray, tw, th).data), c[&format!("area_{tw}")].i32(), "area {tw}");
    }
}

#[test]
fn page_size_warps() {
    const SAMPLE: usize = 997;
    let c = &cases("page_warp", 1)[0];
    let (w, h) = (1920, 2715);
    let gray = page(w, h, 1);
    let mut levels = Levels::default();
    for (m, output) in [("m", "warped"), ("straight", "scaled")] {
        let actual = warp_affine(&gray, &matrix(&c[m]), w, h, 255);
        let sample: Vec<u8> = actual.data.iter().copied().step_by(SAMPLE).collect();
        levels.compare(output, &sample, c[output].u8());
    }
    levels.check("page warp", 5_000);
    let map = |place: fn(f32, f32) -> f32| -> Vec<f32> {
        (0..700).flat_map(|y| (0..1000).map(move |x| place(x as f32, y as f32))).collect()
    };
    let (map_x, map_y) = (map(|x, y| x * 1.93 + y * 0.05 - 3.0), map(|x, y| y * 3.9 - x * 0.02 + 2.0));
    let actual = remap(&as_floats(&page(w, h, 3)), &map_x, &map_y, 1000, 0.0);
    let sample: Vec<f32> = actual.data.iter().copied().step_by(SAMPLE).collect();
    assert_close("page remap", &sample, &f32s(&c["remapped"]), 1e-6);
}
