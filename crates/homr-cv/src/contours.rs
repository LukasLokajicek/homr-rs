//! findContours with RETR_EXTERNAL and CHAIN_APPROX_SIMPLE (modules/imgproc/src/contours_new.cpp).
use crate::{Image, Point};

/// The outline is followed with the outside on its right here.
pub(crate) const RIGHT: i8 = -128;
/// The pixel is on an outline that has been followed.
pub(crate) const NEW: i8 = 2;

pub(crate) const DELTAS: [(i32, i32); 8] = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)];

/// 1 for each pixel that is not zero, with a border of zeros around the image so that neighbours always exist, and the
/// width of that.
pub(crate) fn padded_marks(image: &Image) -> (Vec<i8>, usize) {
    assert_eq!(image.channels, 1);
    let step = image.width + 2;
    let mut marks = vec![0i8; step * (image.height + 2)];
    for y in 0..image.height {
        for (m, &v) in marks[(y + 1) * step + 1..].iter_mut().zip(image.row(y)) {
            *m = (v != 0) as i8;
        }
    }
    (marks, step)
}

/// Where a value other than `value` comes first. Not inlined, for the reason that `on_its_own` gives.
#[inline(never)]
pub(crate) fn next_change(marks: &[i8], value: i8) -> Option<usize> {
    // Most of a page is empty, so look at blocks first.
    let same = |block: &[i8]| block.iter().fold(0, |other, &m| other | (m ^ value)) == 0;
    let skipped = marks.chunks_exact(16).take_while(|block| same(block)).count() * 16;
    marks[skipped..].iter().position(|&m| m != value).map(|n| skipped + n)
}

/// The outer outlines of the areas that are not zero, in OpenCV's order: the last one met by a scan from the top
/// comes first.
pub fn find_external_contours(image: &Image) -> Vec<Vec<Point>> {
    let (mut marks, step) = padded_marks(image);
    let height = image.height + 2;
    let mut contours = Vec::new();
    for y in 1..height - 1 {
        // The value at the outline met last in this row: above zero when inside it.
        let mut last = y * step;
        let mut prev = 0i8;
        let row = y * step;
        let mut x = 1;
        while x < step - 1 {
            // Skip equal values.
            match next_change(&marks[row + x..row + step - 1], prev) {
                Some(n) => x += n,
                None => break,
            }
            let p = marks[row + x];
            if prev == 0 && p == 1 && marks[last] <= 0 {
                last = row + x;
                contours.push(follow(&mut marks, step, x, y, false, NEW));
                prev = marks[row + x];
            } else {
                // Where a hole starts, OpenCV looks at the pixel before it, but for external outlines it stops there.
                if p == 0 && prev >= 1 && prev != 1 {
                    last = row + x - 1;
                }
                prev = p;
                if prev & !1 != 0 {
                    last = row + x;
                }
            }
            x += 1;
        }
    }
    contours.reverse();
    contours
}

/// Follows the outline of an area or a hole that starts at (x, y), marks its pixels, and returns the points where it
/// turns.
pub(crate) fn follow(marks: &mut [i8], step: usize, x: usize, y: usize, is_hole: bool, mark: i8) -> Vec<Point> {
    let delta = |s: usize| DELTAS[s & 7].0 as isize + DELTAS[s & 7].1 as isize * step as isize;
    let next = |i: usize, s: usize| (i as isize + delta(s)) as usize;
    let i0 = y * step + x;
    let mut point = Point { x: x as i32 - 1, y: y as i32 - 1 };
    let mut points = Vec::new();

    let end = if is_hole { 0 } else { 4 };
    let mut s = end;
    let mut i1;
    loop {
        s = (s + 7) & 7;
        i1 = next(i0, s);
        if marks[i1] != 0 || s == end {
            break;
        }
    }
    if s == end {
        marks[i0] = mark | RIGHT;
        return vec![point];
    }

    let mut i3 = i0;
    let mut previous = s ^ 4;
    loop {
        let end = s;
        let mut i4;
        loop {
            s += 1;
            i4 = next(i3, s);
            if marks[i4] != 0 {
                break;
            }
        }
        s &= 7;
        if s != 0 && s - 1 < end {
            marks[i3] = mark | RIGHT;
        } else if marks[i3] == 1 {
            marks[i3] = mark;
        }
        if s != previous {
            points.push(point);
        }
        previous = s;
        point.x += DELTAS[s].0;
        point.y += DELTAS[s].1;
        if i4 == i0 && i3 == i1 {
            return points;
        }
        i3 = i4;
        s = (s + 4) & 7;
    }
}
