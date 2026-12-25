//! Flattens the photo of a bent page, such as one in a book, by its staff lines: on flat paper all of them run level.
//! For photos where the edges of the paper are not found; with them, straighten.rs does well enough. Not in homr.
use crate::numpy::median;
use crate::point_mapping::PointF;
use crate::prepare::target_size;
use homr_cv::*;

/// Staff lines of narrower photos are too close together, and those of long strips too few.
pub(crate) const NARROWEST: usize = 800;
/// Staff lines are looked for in columns this far apart.
pub(crate) const COLUMN_STEP: usize = 12;
/// How far to each side a piece of a line is followed, and in what steps.
const REACH: i32 = 24;
const REACH_STEP: usize = 4;
/// The steepest line, and the step between the slopes that are tried.
const STEEPEST: f64 = 0.6;
const SLOPE_STEP: f64 = 0.04;
/// This far above and below a staff line there is paper.
const BESIDE: usize = 4;
/// Fewer pieces of lines than this are no page of music.
pub(crate) const FEWEST_PIECES: usize = 1000;
/// The share of the pieces that must follow the shape found. The rest are beams, slurs and letters.
const LEAST_SHARE: f64 = 0.4;
/// Pages whose lines rise or fall by less than this share of the width are left alone: homr levels each staff itself.
const LEAST_RISE: f64 = 0.004;
/// So are pages whose lines are only tilted a little: other than by the tilt they must rise or fall by this share of the
/// width. Scans stay below two thirds of it.
const LEAST_BEND: f64 = 0.003;
/// The slope from which on a tilt alone is reason enough. Scans tilted by one degree were read a bit worse flattened,
/// those tilted by two a bit better. The slope found is a little less than the real one: this is about 1.7 degrees.
const LARGE_TILT: f64 = 0.022;
/// The staff lines of two pages side by side, as in an open book, leave a gap of at least this share of their width in
/// its middle half. One shape does not fit two pages.
const GUTTER: f64 = 0.03;
/// If more than this share of the pieces of lines is outside the staff lines found and their margins, these are not all.
const MOST_OUTSIDE: f64 = 0.05;
/// The height of a pixel row may shrink to this share at most.
const LEAST_STRETCH: f64 = 0.4;

/// The margin beside the staff lines, and above and below them, as shares of their width. Room for the names of the
/// instruments and for high and low notes.
const MARGINS: (f64, f64) = (0.12, 0.2);
/// Music with margins that takes less than this share of the photo's width is brought nearer.
const LARGE: f64 = 0.85;

/// The powers of x (from 1) and y (from 0) in the shape of a page.
const DEGREES: (usize, usize) = (7, 3);
const TERMS: usize = DEGREES.0 * (DEGREES.1 + 1);
type Terms = [f64; TERMS];

/// The shape is computed at points this far apart.
const GRID: usize = 16;

pub struct Unbent {
    /// The page in gray, at the width pages are read, with level staff lines.
    pub image: Image,
    /// Takes points of `image` to the photo.
    pub to_photo: Bend,
}

/// Where the points of a flattened page lie in the photo.
pub struct Bend {
    /// For each row of the flattened page, its height on the photo at every `GRID`th column of the photo.
    heights: Vec<f32>,
    /// For each column of the flattened page, that of the photo.
    columns: Vec<f32>,
    /// How much larger than the picture these are for the photo is.
    scale: (f64, f64),
    /// Where the picture starts on the photo.
    offset: (f64, f64),
}

/// A short piece of a dark line.
pub(crate) struct Piece {
    pub x: f64,
    pub y: f64,
    pub slope: f64,
    contrast: f64,
}

/// Follows a line through (x, y) with a slope. Gives the mean brightness.
fn along(gray: &Image, x: usize, y: f64, slope: f64) -> f64 {
    let mut sum = 0.0;
    let mut count = 0.0;
    for dx in (-REACH..=REACH).step_by(REACH_STEP) {
        let at = y + slope * dx as f64;
        let row = at as usize;
        let column = (x as i32 + dx) as usize;
        if at < 0.0 || row + 1 >= gray.height {
            continue;
        }
        let part = at - row as f64;
        let (a, b) = (gray.data[row * gray.width + column], gray.data[(row + 1) * gray.width + column]);
        sum += a as f64 * (1.0 - part) + b as f64 * part;
        count += 1.0;
    }
    if count > 0.0 {
        sum / count
    } else {
        255.0
    }
}

/// The pieces of lines in one column: where the picture is darker than above and below, in the direction that is
/// darkest.
fn pieces_in_column(gray: &Image, x: usize, pieces: &mut Vec<Piece>) {
    let brightness: Vec<i32> =
        (0..gray.height).map(|y| gray.row(y)[x - 1..x + 2].iter().map(|&v| v as i32).sum()).collect();
    let is_line = |paper: f64, line: f64| (paper - line) * 16.0 > paper;
    for y in BESIDE..gray.height.saturating_sub(BESIDE + 1) {
        let v = brightness[y];
        let beside = brightness[y - BESIDE].min(brightness[y + BESIDE]);
        if v >= brightness[y - 1] || v > brightness[y + 1] || !is_line(beside as f64, v as f64) {
            continue;
        }
        let count = (STEEPEST / SLOPE_STEP).round() as i32;
        let dark: Vec<f64> = (-count..=count).map(|i| along(gray, x, y as f64, i as f64 * SLOPE_STEP)).collect();
        let best = (0..dark.len()).min_by(|&a, &b| dark[a].total_cmp(&dark[b])).unwrap();
        if best == 0 || best + 1 == dark.len() {
            continue;
        }
        // The lowest point of a parabola through the best one and its neighbours.
        let (a, b, c) = (dark[best - 1], dark[best], dark[best + 1]);
        let bow = a - 2.0 * b + c;
        let part = if bow > 0.0 { 0.5 * (a - c) / bow } else { 0.0 };
        let slope = (best as f64 - count as f64 + part) * SLOPE_STEP;
        let beside = |d: f64| along(gray, x, y as f64 + d, slope);
        let paper = beside(-(BESIDE as f64)).min(beside(BESIDE as f64));
        if is_line(paper, b) {
            pieces.push(Piece { x: x as f64, y: y as f64, slope, contrast: (paper - b) / paper });
        }
    }
}

pub(crate) fn find_pieces(gray: &Image) -> Vec<Piece> {
    let mut pieces = Vec::new();
    for x in (REACH as usize..gray.width - REACH as usize).step_by(COLUMN_STEP) {
        on_its_own(|| pieces_in_column(gray, x, &mut pieces));
    }
    pieces
}

fn degrees() -> impl Iterator<Item = (i32, i32)> {
    (1..=DEGREES.0 as i32).flat_map(|i| (0..=DEGREES.1 as i32).map(move |j| (i, j)))
}

/// The shape of a page: a line that is level on the paper has the same y + shape(x, y) everywhere on the photo. In
/// units of half the width, from the middle, where the shape is 0.
struct Shape {
    factors: Terms,
}

impl Shape {
    /// The shape, and how it changes with y.
    fn at(&self, x: f64, y: f64) -> (f64, f64) {
        let mut sum = (0.0, 0.0);
        for ((i, j), f) in degrees().zip(self.factors) {
            sum.0 += f * x.powi(i) * y.powi(j);
            if j > 0 {
                sum.1 += f * x.powi(i) * j as f64 * y.powi(j - 1);
            }
        }
        sum
    }
}

/// Solves a system of equations with a symmetric, positive definite matrix, given as its lower half.
fn solve(mut a: [Terms; TERMS], mut b: Terms) -> Terms {
    for i in 0..TERMS {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| a[i][k] * a[j][k]).sum();
            a[i][j] = if i == j { (a[i][i] - sum).max(1e-12).sqrt() } else { (a[i][j] - sum) / a[j][j] };
        }
        b[i] = (b[i] - (0..i).map(|k| a[i][k] * b[k]).sum::<f64>()) / a[i][i];
    }
    for i in (0..TERMS).rev() {
        b[i] = (b[i] - (i + 1..TERMS).map(|k| a[k][i] * b[k]).sum::<f64>()) / a[i][i];
    }
    b
}

/// What a piece of a line says about the shape: the sum of `factors` times the terms should be `right`.
struct Equation {
    factors: Terms,
    right: f64,
    weight: f64,
}

impl Equation {
    fn error(&self, factors: &Terms) -> f64 {
        self.factors.iter().zip(factors).map(|(a, b)| a * b).sum::<f64>() - self.right
    }

    fn follows(&self, factors: &Terms) -> bool {
        self.error(factors).abs() < 0.03
    }
}

/// One step towards the shape most pieces agree on: those that are off by more than `tolerance` hardly count. Only
/// terms up to `limit` are used.
fn step(equations: &[&Equation], factors: &Terms, tolerance: f64, limit: (i32, i32)) -> Terms {
    let mut matrix = [[0.0; TERMS]; TERMS];
    let mut right = [0.0; TERMS];
    for part in equations.chunks(1000) {
        on_its_own(|| {
            for e in part {
                let weight = e.weight / (1.0 + (e.error(factors) / tolerance).powi(2)).powi(2);
                for (i, row) in matrix.iter_mut().enumerate() {
                    let f = weight * e.factors[i];
                    row[..=i].iter_mut().zip(&e.factors).for_each(|(sum, v)| *sum += f * v);
                    right[i] += f * e.right;
                }
            }
        });
    }
    // Smooth shapes are likelier.
    let total: f64 = equations.iter().map(|e| e.weight).sum();
    for (n, (i, j)) in degrees().enumerate() {
        matrix[n][n] += 2e-5 * total * (i * i * (1 + 4 * j)) as f64;
        if i > limit.0 || j > limit.1 {
            matrix[n] = [0.0; TERMS];
            matrix[n + 1..].iter_mut().for_each(|row| row[n] = 0.0);
            matrix[n][n] = 1.0;
            right[n] = 0.0;
        }
    }
    solve(matrix, right)
}

/// The share of the pieces that follow a shape.
fn share(equations: &[&Equation], factors: &Terms) -> f64 {
    let sum = |all: &mut dyn Iterator<Item = &&Equation>| all.map(|e| e.weight).sum::<f64>();
    sum(&mut equations.iter().filter(|e| e.follows(factors))) / sum(&mut equations.iter())
}

/// The shape most pieces of lines agree on, their share, and which ones they are.
fn fit(pieces: &[Piece], width: usize, height: usize) -> (Shape, f64, Vec<bool>) {
    let half = width as f64 / 2.0;
    let usual = median(&pieces.iter().map(|p| p.contrast).collect::<Vec<_>>());
    let equation = |p: &Piece| {
        let (x, y) = (p.x / half - 1.0, (p.y - height as f64 / 2.0) / half);
        let mut factors = [0.0; TERMS];
        for (f, (i, j)) in factors.iter_mut().zip(degrees()) {
            // y + shape stays the same along the line, so shape_x + slope * (1 + shape_y) = 0.
            let by_x = i as f64 * x.powi(i - 1) * y.powi(j);
            let by_y = if j > 0 { j as f64 * x.powi(i) * y.powi(j - 1) } else { 0.0 };
            *f = by_x + p.slope * by_y;
        }
        Equation { factors, right: -p.slope, weight: p.contrast.min(2.0 * usual) }
    };
    let equations: Vec<Equation> = pieces.iter().map(equation).collect();
    let all: Vec<&Equation> = equations.iter().collect();
    let some: Vec<&Equation> = equations.iter().step_by(4).collect();
    // From a plain shape to a finer one, and from three beginnings, as a page can be bent more than a beam is slanted.
    let mut best = ([0.0; TERMS], -1.0);
    for begin in [1, 3, 5] {
        let mut factors = [0.0; TERMS];
        for tolerance in [0.4, 0.3, 0.2, 0.15] {
            factors = step(&some, &factors, tolerance, (begin, 1));
        }
        for tolerance in [0.1, 0.07, 0.05] {
            factors = step(&some, &factors, tolerance, (5, 2));
        }
        for tolerance in [0.03, 0.02] {
            factors = step(&some, &factors, tolerance, (DEGREES.0 as i32, DEGREES.1 as i32));
        }
        let share = share(&some, &factors);
        if share > best.1 {
            best = (factors, share);
        }
    }
    let mut factors = best.0;
    for _ in 0..2 {
        factors = step(&all, &factors, 0.02, (DEGREES.0 as i32, DEGREES.1 as i32));
    }
    let follows = equations.iter().map(|e| e.follows(&factors)).collect();
    (Shape { factors }, share(&all, &factors), follows)
}

/// The value of a line through the points (xs, ys) at x; the xs grow.
fn interpolate(x: f64, xs: &[f64], ys: impl Fn(usize) -> f64) -> f64 {
    let i = xs.partition_point(|&v| v <= x).clamp(1, xs.len() - 1);
    let part = ((x - xs[i - 1]) / (xs[i] - xs[i - 1])).clamp(0.0, 1.0);
    ys(i - 1) * (1.0 - part) + ys(i) * part
}

/// Where the staff lines are in the picture: the shape is only known there.
struct Extent {
    x: (f64, f64),
    y: (f64, f64),
}

impl Bend {
    /// None if the shape would fold the page where the staff lines are.
    fn new(shape: &Shape, width: usize, height: usize, music: &Extent) -> Option<Bend> {
        let (w, h) = (width as f64, height as f64);
        let half = w / 2.0;
        let columns = width / GRID + 2;
        // Rows of the photo, and some beyond it.
        let rows: Vec<f64> = (-(height as i64) / 4..height as i64 * 5 / 4).step_by(GRID).map(|y| y as f64).collect();
        let start = rows.partition_point(|&y| y < (music.y.0 + music.y.1) / 2.0).min(rows.len() - 1);
        let mut levels = vec![vec![0.0f64; rows.len()]; columns];
        // How far up and down the photo and the staff lines reach on the flattened page.
        let (mut photo, mut lines) = ((0.0f64, h), (0.0f64, h));
        for (c, levels) in levels.iter_mut().enumerate() {
            let x = (c * GRID) as f64;
            let known = |y: f64| (music.x.0..=music.x.1).contains(&x) && (music.y.0..=music.y.1).contains(&y);
            for (level, &y) in levels.iter_mut().zip(&rows) {
                let (shape, change) = shape.at(x / half - 1.0, (y - h / 2.0) / half);
                if known(y) && change < LEAST_STRETCH - 1.0 {
                    return None;
                }
                *level = y + shape * half;
            }
            // Beyond the staff lines the shape may do anything, but the levels must grow. So they are followed from
            // the middle of the lines, as a guess must not change what is known.
            for n in start + 1..rows.len() {
                levels[n] = levels[n].max(levels[n - 1] + 1e-3);
            }
            for n in (0..start).rev() {
                levels[n] = levels[n].min(levels[n + 1] - 1e-3);
            }
            for (&level, &y) in levels.iter().zip(&rows).filter(|(_, y)| (0.0..h).contains(*y)) {
                photo = (photo.0.min(level), photo.1.max(level));
                if known(y) {
                    lines = (lines.0.min(level), lines.1.max(level));
                }
            }
        }
        // All of the photo if it does not reach far, and in any case the staff lines with some room for notes.
        let room = h / 20.0;
        let top = photo.0.max((-h / 6.0).min(lines.0 - room)).floor();
        let bottom = photo.1.min((h * 7.0 / 6.0).max(lines.1 + room));
        let count = (bottom.ceil() - top) as usize;
        let mut heights = vec![0f32; count * columns];
        for (c, levels) in levels.iter().enumerate() {
            for n in 0..count {
                heights[n * columns + c] = interpolate(top + n as f64, levels, |i| rows[i]) as f32;
            }
        }

        // Where the paper is further away it is smaller, which tells its depth, and so how much of it lies between two
        // columns. Phones see about this wide; of a cropped photo it is not known.
        let focal = 0.6 * w.hypot(h);
        let middle = columns / 2;
        let known = (rows[0] as f32, rows[rows.len() - 1] as f32);
        let size = |c: usize| {
            let row = |n: usize, c: usize| {
                let (a, b) = (heights[n * columns + c], heights[(n + 8) * columns + c]);
                (a > known.0 && b < known.1).then_some((b - a) as f64)
            };
            let ratios = (count * 3 / 20..count * 17 / 20 - 8).step_by(8);
            let ratios: Vec<f64> = ratios.filter_map(|n| Some(row(n, c)? / row(n, middle)?)).collect();
            (!ratios.is_empty()).then(|| median(&ratios)).filter(|size| (0.1..10.0).contains(size))
        };
        let music = ((music.x.0 / GRID as f64).ceil() as usize, (music.x.1 / GRID as f64) as usize);
        let mut places = Vec::with_capacity(columns);
        for c in 0..columns {
            let depth = focal / size(c.clamp(music.0, music.1.max(music.0)))?;
            places.push((((c * GRID) as f64 - half) * depth / focal, depth));
        }
        let mut lengths = vec![0.0];
        for pair in places.windows(2) {
            lengths.push(lengths.last().unwrap() + (pair[1].0 - pair[0].0).hypot(pair[1].1 - pair[0].1));
        }
        let end = ((columns - 1) * GRID) as f64;
        let scale = lengths.last().unwrap() / end;
        lengths.iter_mut().for_each(|v| *v /= scale);
        let column = |x: usize| interpolate(x as f64, &lengths, |i| (i * GRID) as f64) as f32;
        Some(Bend { heights, columns: (0..width).map(column).collect(), scale: (1.0, 1.0), offset: (0.0, 0.0) })
    }

    fn grid_columns(&self) -> usize {
        self.columns.len() / GRID + 2
    }

    fn rows(&self) -> usize {
        self.heights.len() / self.grid_columns()
    }

    /// Where a pixel of the flattened page is in the picture the shape was found in.
    #[inline]
    fn place(&self, row: &[f32], x: usize) -> (f32, f32) {
        let column = self.columns[x];
        let at = column / GRID as f32;
        let i = at as usize;
        let part = at - i as f32;
        (column, row[i] * (1.0 - part) + row[i + 1] * part)
    }

    /// Where a point of the flattened page lies in the photo.
    pub fn point_in_photo(&self, (x, y): PointF) -> PointF {
        let within = |v: f64, size: usize| {
            let v = v.clamp(0.0, size as f64 - 1.0);
            let i = (v as usize).min(size.saturating_sub(2));
            (i, v - i as f64)
        };
        let ((column, right), (row, down)) = (within(x, self.columns.len()), within(y, self.rows()));
        let n = self.grid_columns();
        let place = |c: usize, r: usize| {
            let (x, y) = self.place(&self.heights[r * n..(r + 1) * n], c);
            [x as f64, y as f64]
        };
        let mix = |a: [f64; 2], b: [f64; 2], t: f64| [0, 1].map(|i| a[i] * (1.0 - t) + b[i] * t);
        let above = mix(place(column, row), place(column + 1, row), right);
        let below = mix(place(column, row + 1), place(column + 1, row + 1), right);
        let [x, y] = mix(above, below, down);
        (x * self.scale.0 + self.offset.0, y * self.scale.1 + self.offset.1)
    }
}

/// Whether the pieces of staff lines are those of two pages side by side. `slope` is that of the lines in the middle of
/// the page, at a column.
fn has_gutter(music: &[&Piece], extent: &Extent, slope: impl Fn(f64) -> f64) -> bool {
    let (first, last) = (extent.x.0 as usize / COLUMN_STEP, extent.x.1 as usize / COLUMN_STEP);
    let mut counts = vec![0usize; last - first + 1];
    for piece in music {
        if let Some(count) = (piece.x as usize / COLUMN_STEP).checked_sub(first).and_then(|i| counts.get_mut(i)) {
            *count += 1;
        }
    }
    // Of a column of the fuller page: the other one may have far fewer staffs, and a table beside a page has none.
    let mut sorted = counts.clone();
    sorted.sort_unstable();
    let usual = sorted[sorted.len() * 4 / 5];
    let has_staffs: Vec<bool> = counts.iter().map(|&count| count * 6 > usual).collect();
    // The page: without columns beside it that have only a few pieces, such as the grain of a table.
    let (Some(from), Some(to)) = (has_staffs.iter().position(|&v| v), has_staffs.iter().rposition(|&v| v)) else {
        return false;
    };
    let size = to + 1 - from;
    let wide = ((size as f64 * GUTTER).ceil() as usize).max(2);
    let is_empty = |i: usize| {
        // A few pieces between the pages may be letters or the fold itself. But where lines are about as steep as can
        // be found, there may be some.
        counts[i] * 8 < usual && slope(((first + i) * COLUMN_STEP) as f64).abs() < STEEPEST - 0.2
    };
    let many = |columns: &[bool]| columns.iter().filter(|&&v| v).count() * 8 > size;
    (from + size / 4..(to + 1 - size / 4).saturating_sub(wide))
        .any(|i| (i..i + wide).all(is_empty) && many(&has_staffs[..i]) && many(&has_staffs[i + wide..]))
}

/// The part of a picture that has the staff lines, with a margin for all that belongs to them.
fn around_music(music: &[&Piece], width: usize, height: usize) -> Rect {
    let range = |values: &mut dyn Iterator<Item = f64>, size: usize, margin: f64| {
        let mut values: Vec<f64> = values.collect();
        values.sort_unstable_by(f64::total_cmp);
        // Without the outermost few, which may be no staff lines.
        let few = values.len() / 200;
        let (from, to) = (values[few] - margin, values[values.len() - 1 - few] + margin);
        (from.max(0.0) as i32, to.min(size as f64) as i32)
    };
    let across = range(&mut music.iter().map(|p| p.x), width, 0.0);
    let wide = (across.1 - across.0) as f64;
    let (left, right) = range(&mut music.iter().map(|p| p.x), width, MARGINS.0 * wide);
    let (top, bottom) = range(&mut music.iter().map(|p| p.y), height, MARGINS.1 * wide);
    Rect { x: left, y: top, width: right - left, height: bottom - top }
}

/// Flattens a page given in BGR. None when it is flat enough, or no staff lines are found that tell its shape.
pub fn unbend(page: &Image) -> Option<Unbent> {
    let whole = Rect { x: 0, y: 0, width: page.width as i32, height: page.height as i32 };
    match unbend_part(page, whole)? {
        Found::Flat(unbent) => Some(unbent),
        // The page is seen from further away: nearer, there is more of it to go by and to read.
        Found::Small(unbent, part) => match unbend_part(&page.crop(part), part) {
            Some(Found::Flat(nearer) | Found::Small(nearer, _)) => Some(nearer),
            None => Some(unbent),
        },
    }
}

enum Found {
    Flat(Unbent),
    /// The music takes only this part of the photo.
    Small(Unbent, Rect),
}

/// Flattens a page, which is cut out of the photo at `part`.
fn unbend_part(page: &Image, part: Rect) -> Option<Found> {
    let (width, height) = target_size(page.width, page.height);
    if page.width < NARROWEST || !(width / 4..=width * 4).contains(&height) {
        return None;
    }
    let gray = resample_bicubic(&bgr_to_gray(page), width, height);
    let pieces = find_pieces(&gray);
    if pieces.len() < FEWEST_PIECES {
        return None;
    }
    let (shape, share, follows) = fit(&pieces, width, height);
    if share < LEAST_SHARE {
        return None;
    }
    let half = width as f64 / 2.0;
    // How far each piece is from the middle, and how far the shape moves it, both as shares of the width.
    let rise = |p: &Piece| {
        let x = p.x / half - 1.0;
        (x / 2.0, shape.at(x, (p.y - height as f64 / 2.0) / half).0 / 2.0)
    };
    let music: Vec<&Piece> = pieces.iter().zip(follows).filter(|(_, follows)| *follows).map(|(p, _)| p).collect();
    // Not the furthest single piece, which may be no staff line.
    let some = |count: usize, all: usize| count * 20 >= all;
    if !some(pieces.iter().filter(|p| rise(p).1.abs() > LEAST_RISE).count(), pieces.len()) {
        return None;
    }
    let rises: Vec<(f64, f64)> = music.iter().map(|p| rise(p)).collect();
    let tilt = rises.iter().map(|(x, r)| x * r).sum::<f64>() / rises.iter().map(|(x, _)| x * x).sum::<f64>();
    let bent = rises.iter().filter(|(x, r)| (r - tilt * x).abs() > LEAST_BEND).count();
    if tilt.abs() < LARGE_TILT && !some(bent, music.len()) {
        return None;
    }
    // Up to the very ends of the lines, as a page bends most at the spine of a book.
    let range = |mut values: Vec<f64>| {
        values.sort_unstable_by(f64::total_cmp);
        let few = values.len() / 1000;
        (values[few], values[values.len() - 1 - few])
    };
    let extent =
        Extent { x: range(music.iter().map(|p| p.x).collect()), y: range(music.iter().map(|p| p.y).collect()) };
    let slope = |x: f64| {
        let at = |x: f64| shape.at(x / half - 1.0, ((extent.y.0 + extent.y.1 - height as f64) / 2.0) / half);
        let ((before, _), (after, by_y)) = (at(x - 1.0), at(x));
        (before - after) * half / (1.0 + by_y)
    };
    if has_gutter(&music, &extent, slope) {
        return None;
    }
    let mut bend = Bend::new(&shape, width, height, &extent)?;
    let n = bend.grid_columns();
    let image = warp_cubic(&gray, width, bend.rows(), |x, y| bend.place(&bend.heights[y * n..(y + 1) * n], x));
    let scale = (page.width as f64 / width as f64, page.height as f64 / height as f64);
    (bend.scale, bend.offset) = (scale, (part.x as f64, part.y as f64));
    let unbent = Unbent { image, to_photo: bend };
    let around = around_music(&music, width, height);
    // Where lines are about as steep as can be found, they may go on unseen, and would be cut off.
    let steep = music.iter().filter(|p| p.slope.abs() > STEEPEST - 0.1).count();
    let is_outside = |p: &&Piece| {
        let (x, y) = (p.x as i32 - around.x, p.y as i32 - around.y);
        !(0..around.width).contains(&x) || !(0..around.height).contains(&y)
    };
    let outside = pieces.iter().filter(is_outside).count() as f64;
    let loses_lines = steep * 200 > music.len() || outside > MOST_OUTSIDE * pieces.len() as f64;
    if around.width as f64 > LARGE * width as f64 || loses_lines {
        return Some(Found::Flat(unbent));
    }
    let on_photo = |v: i32, scale: f64| (v as f64 * scale) as i32;
    let (width, height) = (on_photo(around.width, scale.0), on_photo(around.height, scale.1));
    let around = Rect { x: on_photo(around.x, scale.0), y: on_photo(around.y, scale.1), width, height };
    Some(Found::Small(unbent, around))
}
