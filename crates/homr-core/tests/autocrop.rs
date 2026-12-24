//! Compares autocrop with what native homr answered to small synthetic photos (tools/make_autocrop_cases.py): paper that
//! is cut on every side, kept on every side, dark, too narrow, or missing.
use homr_core::*;
use homr_testdata::{read_npz, Array};
use std::path::Path;

fn image(a: &Array) -> Image {
    let (h, w, c) = a.image_shape();
    Image::new(w, h, c, a.u8().to_vec())
}

#[test]
fn crops_like_homr() {
    let cases = read_npz(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/autocrop.npz"));
    let (mut cropped, mut unchanged) = (0, 0);
    while let Some(input) = cases.get(&format!("{}/input", cropped + unchanged)) {
        let i = cropped + unchanged;
        let expected = cases.get(&format!("{i}/crop")).map(|crop| {
            let at = cases[&format!("{i}/top_left")].i32();
            (image(crop), Point { x: at[0], y: at[1] })
        });
        let actual = autocrop(&image(input));
        assert_eq!(actual.as_ref().map(|a| a.1), expected.as_ref().map(|e| e.1), "offset of case {i}");
        assert!(actual == expected, "pixels of case {i}");
        if expected.is_some() {
            cropped += 1
        } else {
            unchanged += 1
        }
    }
    assert!(cropped >= 20 && unchanged >= 9, "{cropped} cropped, {unchanged} unchanged");
}

#[test]
fn refuses_shapes_that_cannot_be_resized() {
    assert!(prepare(&Image::filled(4000, 1, 3, 200)).is_err());
    assert!(prepare(&Image::filled(1, 900, 3, 200)).is_err());
    assert!(prepare(&Image::filled(300, 400, 3, 200)).is_ok());
}
