//! morphologyEx with MORPH_CLOSE and an elliptic kernel, with the default border, which never wins.
use crate::Image;

/// getStructuringElement with MORPH_ELLIPSE for an odd square size: how far the kernel reaches to each side, for each
/// distance from its middle row.
fn reach(radius: usize) -> Vec<usize> {
    let square = |v: usize| (v * v) as f64;
    let inverse = 1.0 / square(radius);
    (0..=radius)
        .map(|dy| (radius as f64 * ((square(radius) - square(dy)) * inverse).sqrt()).round_ties_even() as usize)
        .collect()
}

/// For one row at a time, and not inlined, for the reason that `on_its_own` gives.
#[inline(never)]
fn combine(out: &mut [u8], other: &[u8], op: impl Fn(u8, u8) -> u8 + Copy) {
    for (o, &v) in out.iter_mut().zip(other) {
        *o = op(*o, v);
    }
}

/// The kernel is taken apart into columns: for each distance from its middle column, how high the kernel is there. The
/// columns grow towards the middle, so each one goes on from the one before, and a pixel costs about four steps for
/// each pixel of the radius, all on whole rows.
fn filter(image: &Image, size: usize, op: impl Fn(u8, u8) -> u8 + Copy) -> Image {
    assert!(size % 2 == 1 && size > 1);
    let radius = size / 2;
    let reach = reach(radius);
    let heights: Vec<usize> = (0..=radius).map(|dx| reach.iter().rposition(|&r| r >= dx).unwrap()).collect();
    let mut out = image.clone();
    let mut column = vec![0u8; image.stride()];
    for y in 0..image.height {
        column.copy_from_slice(image.row(y));
        let target = out.row_mut(y);
        let mut height = 0;
        for dx in (0..=radius).rev() {
            while height < heights[dx] {
                height += 1;
                if height <= y {
                    combine(&mut column, image.row(y - height), op);
                }
                if y + height < image.height {
                    combine(&mut column, image.row(y + height), op);
                }
            }
            if dx < image.width {
                let shift = dx * image.channels;
                let rest = column.len() - shift;
                combine(&mut target[shift..], &column[..rest], op);
                combine(&mut target[..rest], &column[shift..], op);
            }
        }
    }
    out
}

pub fn close_ellipse(image: &Image, size: usize) -> Image {
    filter(&filter(image, size, u8::max), size, u8::min)
}
