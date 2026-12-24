//! Canny with an aperture of 3 and the sum of both gradients as their strength (modules/imgproc/src/canny.cpp).
use crate::Image;

const MAYBE: u8 = 0;
const NO: u8 = 1;
const EDGE: u8 = 2;

/// The edges as 255 on 0. Gradients above `high` start an edge, those above `low` continue it.
pub fn canny(image: &Image, low: i32, high: i32) -> Image {
    assert_eq!(image.channels, 1);
    let (w, h) = (image.width, image.height);
    let mut out = Image::filled(w, h, 1, 0);
    if w == 0 || h == 0 {
        return out;
    }
    // A border around everything, so that neighbours always exist.
    let step = w + 2;
    let mut dx = vec![0i32; step * (h + 2)];
    let mut dy = dx.clone();
    let mut strength = dx.clone();
    for y in 0..h {
        let (above, row, below) = (image.row(y.saturating_sub(1)), image.row(y), image.row((y + 1).min(h - 1)));
        for x in 0..w {
            let (l, r) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let v = |line: &[u8], x: usize| line[x] as i32;
            let i = (y + 1) * step + x + 1;
            dx[i] = v(above, r) - v(above, l) + 2 * (v(row, r) - v(row, l)) + v(below, r) - v(below, l);
            dy[i] = v(below, l) - v(above, l) + 2 * (v(below, x) - v(above, x)) + v(below, r) - v(above, r);
            strength[i] = dx[i].abs() + dy[i].abs();
        }
    }
    let mut map = vec![NO; step * (h + 2)];
    let mut found = Vec::new();
    for y in 1..=h {
        for i in y * step + 1..y * step + 1 + w {
            let m = strength[i];
            if m <= low {
                continue;
            }
            // Only the strongest pixel across the edge counts. The direction is one of four, told apart by the tangent
            // of 22.5 degrees with 15 bits.
            let (x, y) = (dx[i].abs(), dy[i].abs() << 15);
            let tg22 = x * 13573;
            let strongest = if y < tg22 {
                m > strength[i - 1] && m >= strength[i + 1]
            } else if y > tg22 + (x << 16) {
                m > strength[i - step] && m >= strength[i + step]
            } else if (dx[i] ^ dy[i]) < 0 {
                m > strength[i - step + 1] && m > strength[i + step - 1]
            } else {
                m > strength[i - step - 1] && m > strength[i + step + 1]
            };
            if strongest {
                map[i] = if m > high { EDGE } else { MAYBE };
                if m > high {
                    found.push(i);
                }
            }
        }
    }
    while let Some(i) = found.pop() {
        for n in [i - step - 1, i - step, i - step + 1, i - 1, i + 1, i + step - 1, i + step, i + step + 1] {
            if map[n] == MAYBE {
                map[n] = EDGE;
                found.push(n);
            }
        }
    }
    for y in 0..h {
        for (o, &m) in out.row_mut(y).iter_mut().zip(&map[(y + 1) * step + 1..]) {
            *o = if m == EDGE { 255 } else { 0 };
        }
    }
    out
}
