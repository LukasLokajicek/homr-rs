//! dilate, erode and morphologyEx with a kernel of ones, the default anchor and the default border, which never
//! wins: outside the image there is nothing to take the maximum or minimum of.
use crate::Image;

/// Few enough values for the registers of a processor, so that they are written only once.
const BLOCK: usize = 64;

/// Combines the values at the same place of all sources. For one row at a time, as `on_its_own` explains.
#[inline(never)]
fn combine(out: &mut [u8], sources: &[&[u8]], op: impl Fn(u8, u8) -> u8 + Copy) {
    let whole = out.len() / BLOCK * BLOCK;
    for start in (0..whole).step_by(BLOCK) {
        let mut best: [u8; BLOCK] = sources[0][start..][..BLOCK].try_into().unwrap();
        for source in &sources[1..] {
            let values: &[u8; BLOCK] = source[start..][..BLOCK].try_into().unwrap();
            for i in 0..BLOCK {
                best[i] = op(best[i], values[i]);
            }
        }
        out[start..start + BLOCK].copy_from_slice(&best);
    }
    for i in whole..out.len() {
        out[i] = sources[1..].iter().fold(sources[0][i], |best, source| op(best, source[i]));
    }
}

/// `never` is the value that never wins.
fn filter(image: &Image, kw: usize, kh: usize, never: u8, op: impl Fn(u8, u8) -> u8 + Copy) -> Image {
    assert_eq!(image.channels, 1);
    let (w, h) = (image.width, image.height);
    // The window covers -before..=after around each pixel.
    let (left, up) = (kw / 2, kh / 2);
    let mut rows = Image::filled(w, h, 1, 0);
    let mut padded = vec![never; w + kw - 1];
    for y in 0..h {
        padded[left..left + w].copy_from_slice(image.row(y));
        let sources: Vec<&[u8]> = (0..kw).map(|d| &padded[d..d + w]).collect();
        combine(rows.row_mut(y), &sources, op);
    }
    let mut out = Image::filled(w, h, 1, 0);
    for y in 0..h {
        let sources: Vec<&[u8]> = (y.saturating_sub(up)..(y + kh - up).min(h)).map(|y| rows.row(y)).collect();
        combine(out.row_mut(y), &sources, op);
    }
    out
}

pub fn dilate(image: &Image, kw: usize, kh: usize) -> Image {
    filter(image, kw, kh, 0, u8::max)
}

pub fn erode(image: &Image, kw: usize, kh: usize) -> Image {
    filter(image, kw, kh, 255, u8::min)
}

/// morphologyEx with MORPH_CLOSE.
pub fn close(image: &Image, kw: usize, kh: usize) -> Image {
    erode(&dilate(image, kw, kh), kw, kh)
}
