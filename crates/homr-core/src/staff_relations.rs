//! homr/staff_relations.py, and group_staffs of homr/main.py. Two small networks look at the page: one at the left
//! margin of two staffs, one above the other, where braces, brackets and the bar line at the start of a system are,
//! and decides whether they are separate systems, the same system or a grand staff. The other one looks at two staffs
//! in a row and decides whether they are pieces of one staff. Their crops follow the staff lines, so that page curl
//! and perspective change them only little.
use crate::model::{InputPredictions, MultiStaff, Staff, StaffPoint};
use crate::numpy::{interp, linspace, median, polyfit_line, softmax};
use crate::{Error, Network, Networks, Tensor};
use homr_cv::{bgr_to_gray, remap, resize_area, FloatImage, Image};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

// The classes of the first network.
const SEPARATE: usize = 0;
const GRAND_STAFF: usize = 2;
const CLASSES: usize = 3;
/// The class of the second network, which has two.
const SAME_STAFF: usize = 1;
/// Probability above which the network is sure that two staffs are in the same system.
const CERTAIN_PROBABILITY: f64 = 0.9;

/// Resolution of the crops in pixels per unit size.
const PIXELS_PER_UNIT: usize = 4;
/// Units left of the staffs and from the start of the staffs on.
const MARGIN_UNITS: usize = 10;
const START_UNITS: usize = 14;
/// Rows of the crops: 3 units above, a staff, for two staffs the gap and the other staff, 3 units below.
const STAFF_ROWS: usize = 16;
const OUTER_ROWS: usize = 12;
const GAP_ROWS: usize = 40;
const PAIR_ROWS: [usize; 5] = [OUTER_ROWS, STAFF_ROWS, GAP_ROWS, STAFF_ROWS, OUTER_ROWS];
const PAIR_HEIGHT: usize = 2 * (OUTER_ROWS + STAFF_ROWS) + GAP_ROWS;
const PAIR_WIDTH: usize = (MARGIN_UNITS + START_UNITS) * PIXELS_PER_UNIT;
const CHANNELS: usize = 5;

/// Columns of the end of the left staff, of the gap and of the start of the right staff.
const END_UNITS: usize = 16;
const END_WIDTH: usize = END_UNITS * PIXELS_PER_UNIT;
const GAP_WIDTH: usize = 64;
const PIECES_ROWS: [usize; 3] = [OUTER_ROWS, STAFF_ROWS, OUTER_ROWS];
const PIECES_HEIGHT: usize = 2 * OUTER_ROWS + STAFF_ROWS;
const PIECES_WIDTH: usize = 2 * END_WIDTH + GAP_WIDTH;
const FEATURES: usize = 5;

/// Two staffs by their index: upper and lower, or left and right.
pub type Pair = (usize, usize);

/// The systems of a page: joins the pieces of staffs, then groups the staffs.
pub async fn relate_staffs(
    networks: &impl Networks,
    predictions: &InputPredictions,
    staffs: Vec<Staff>,
) -> Result<Vec<MultiStaff>, Error> {
    let staffs = join_pieces_with_model(networks, predictions, staffs).await?;
    let (pairs, crops) = page_inputs(predictions, &staffs);
    let probabilities =
        predict(networks, Network::StaffRelations, vec![("crop", crops)], &[pairs.len(), CLASSES]).await?;
    group_staffs(staffs, &pairs, &probabilities)
}

/// Runs one of the networks. `dims` is the shape of its answer: pairs and classes.
async fn predict(
    networks: &impl Networks,
    network: Network,
    inputs: Vec<(&'static str, Tensor)>,
    dims: &[usize],
) -> Result<Vec<Vec<f32>>, Error> {
    if dims[0] == 0 {
        return Ok(Vec::new());
    }
    let outputs = networks.run(network, inputs).await?;
    softmax_rows(outputs.first(), dims)
}

/// The softmax of each row of a network's output, which must have the shape `dims`.
pub(crate) fn softmax_rows(output: Option<&Tensor>, dims: &[usize]) -> Result<Vec<Vec<f32>>, Error> {
    match output {
        Some(t) if t.dims == dims && t.data.len() == dims.iter().product() => {
            Ok(t.data.chunks_exact(dims[dims.len() - 1]).map(softmax).collect())
        }
        other => {
            let found = other.map(|t| &t.dims);
            Err(Error::Network(format!("the output must have the shape {dims:?}, not {found:?}")))
        }
    }
}

/// The page and its segmentation as channels in 0..=1, scaled down to `PIXELS_PER_UNIT`.
struct PageChannels {
    image: FloatImage,
    scale: f64,
}

fn page_channels(predictions: &InputPredictions, staffs: &[Staff]) -> PageChannels {
    let unit_sizes: Vec<f64> = staffs.iter().map(|s| s.average_unit_size).collect();
    let scale = (PIXELS_PER_UNIT as f64 / median(&unit_sizes)).min(1.0);
    let page = &predictions.preprocessed;
    let gray = if page.channels == 3 { &bgr_to_gray(page) } else { page };
    let size = |v: usize| ((v as f64 * scale).round_ties_even() as usize).max(1);
    let (width, height) = (size(gray.width), size(gray.height));
    let mut image = FloatImage::filled(width, height, CHANNELS, 0.0);
    let mut add = |channel: usize, layer: &Image, value: fn(u8) -> u8| {
        let data = layer.data.iter().map(|&v| value(v)).collect();
        let scaled = resize_area(&Image::new(layer.width, layer.height, 1, data), width, height);
        for (pixel, v) in image.data.chunks_exact_mut(CHANNELS).zip(scaled.data) {
            pixel[channel] = v as f32 / 255.0;
        }
    };
    add(0, gray, |v| 255 - v);
    let masks = [&predictions.staff, &predictions.symbols, &predictions.stems_rest, &predictions.clefs_keys];
    for (i, mask) in masks.into_iter().enumerate() {
        add(i + 1, mask, |v| v.wrapping_mul(255));
    }
    PageChannels { image, scale }
}

/// The y of the staff lines that `line` picks at each x, constant beyond the ends of the staff.
fn line_at(staff: &Staff, x: &[f64], line: impl Fn(&StaffPoint) -> f64) -> Vec<f64> {
    let xs: Vec<f64> = staff.grid.iter().map(|p| p.x).collect();
    let ys: Vec<f64> = staff.grid.iter().map(line).collect();
    x.iter().map(|&x| interp(x, &xs, &ys)).collect()
}

fn top_line(point: &StaffPoint) -> f64 {
    point.y[0]
}

fn bottom_line(point: &StaffPoint) -> f64 {
    point.y[point.y.len() - 1]
}

fn moved(line: &[f64], by: f64) -> Vec<f64> {
    line.iter().map(|y| y + by).collect()
}

/// Mean unit size of two staffs.
fn unit_of(a: &Staff, b: &Staff) -> f64 {
    (a.average_unit_size + b.average_unit_size) / 2.0
}

/// The part of the page with the given x for each column, channel after channel. Between `lines[i]` and `lines[i + 1]`
/// are `rows[i]` rows.
fn crop(page: &PageChannels, x: &[f64], rows: &[usize], lines: &[Vec<f64>]) -> Vec<f32> {
    let (mut map_x, mut map_y) = (Vec::new(), Vec::new());
    for (&count, line) in rows.iter().zip(lines.windows(2)) {
        for row in 0..count {
            let share = row as f64 / count as f64;
            map_x.extend(x.iter().map(|x| (x * page.scale) as f32));
            let ys = line[0].iter().zip(&line[1]).map(|(from, to)| from + share * (to - from));
            map_y.extend(ys.map(|y| (y * page.scale) as f32));
        }
    }
    let part = remap(&page.image, &map_x, &map_y, x.len(), 0.0);
    (0..CHANNELS).flat_map(|c| part.data.iter().skip(c).step_by(CHANNELS).copied()).collect()
}

/// The left margin and the start of two staffs, one above the other.
fn pair_crop(page: &PageChannels, upper: &Staff, lower: &Staff) -> Vec<f32> {
    let unit = unit_of(upper, lower);
    let left = upper.min_x.min(lower.min_x);
    let x: Vec<f64> =
        (0..PAIR_WIDTH).map(|i| left + (i as f64 / PIXELS_PER_UNIT as f64 - MARGIN_UNITS as f64) * unit).collect();
    let (upper_top, upper_bottom) = (line_at(upper, &x, top_line), line_at(upper, &x, bottom_line));
    let (lower_top, lower_bottom) = (line_at(lower, &x, top_line), line_at(lower, &x, bottom_line));
    let (above, below) = (moved(&upper_top, -3.0 * unit), moved(&lower_bottom, 3.0 * unit));
    crop(page, &x, &PAIR_ROWS, &[above, upper_top, upper_bottom, lower_top, lower_bottom, below])
}

fn overlaps_horizontally(upper: &Staff, lower: &Staff) -> bool {
    let overlap = upper.max_x.min(lower.max_x) - upper.min_x.max(lower.min_x);
    overlap > 0.3 * (upper.max_x - upper.min_x).min(lower.max_x - lower.min_x)
}

/// The staffs by a key; equal ones keep their order.
fn sorted_by(staffs: &[Staff], key: fn(&Staff) -> f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..staffs.len()).collect();
    order.sort_by(|&a, &b| key(&staffs[a]).total_cmp(&key(&staffs[b])));
    order
}

/// The staff with the smallest key, the first of equal ones.
fn smallest(staffs: &[Staff], among: impl Iterator<Item = usize>, key: fn(&Staff) -> f64) -> Option<usize> {
    among.reduce(|best, j| if key(&staffs[j]) < key(&staffs[best]) { j } else { best })
}

/// Each staff with the next staff below it, among those which overlap horizontally.
pub fn vertical_pairs(staffs: &[Staff]) -> Vec<Pair> {
    let order = sorted_by(staffs, |s| s.min_y);
    let below = |(position, &i): (usize, &usize)| {
        let candidates = order[position + 1..]
            .iter()
            .copied()
            .filter(|&j| overlaps_horizontally(&staffs[i], &staffs[j]) && staffs[j].min_y > staffs[i].min_y);
        Some((i, smallest(staffs, candidates, |s| s.min_y)?))
    };
    order.iter().enumerate().filter_map(below).collect()
}

fn stack(crops: Vec<Vec<f32>>, height: usize, width: usize) -> Tensor {
    Tensor { dims: vec![crops.len(), CHANNELS, height, width], data: crops.concat() }
}

/// The vertical pairs of a page with their crops.
pub fn page_inputs(predictions: &InputPredictions, staffs: &[Staff]) -> (Vec<Pair>, Tensor) {
    let pairs = vertical_pairs(staffs);
    if pairs.is_empty() {
        return (pairs, stack(Vec::new(), PAIR_HEIGHT, PAIR_WIDTH));
    }
    let page = page_channels(predictions, staffs);
    let crops = pairs.iter().map(|&(i, j)| pair_crop(&page, &staffs[i], &staffs[j])).collect();
    (pairs, stack(crops, PAIR_HEIGHT, PAIR_WIDTH))
}

/// The pairs which form grand staffs, each staff is in at most one.
fn select_grand_staffs(pairs: &[Pair], probabilities: &[Vec<f32>]) -> Vec<Pair> {
    let mut candidates: Vec<(&Pair, &Vec<f32>)> = pairs
        .iter()
        .zip(probabilities)
        .filter(|(_, p)| p.iter().all(|&other| other <= p[GRAND_STAFF]) && p[SEPARATE] < 0.5)
        .collect();
    candidates.sort_by(|(_, a), (_, b)| b[GRAND_STAFF].total_cmp(&a[GRAND_STAFF]));
    let mut used = BTreeSet::new();
    let mut selected = Vec::new();
    for (&(upper, lower), _) in candidates {
        if !used.contains(&upper) && !used.contains(&lower) {
            used.extend([upper, lower]);
            selected.push((upper, lower));
        }
    }
    selected
}

/// `Staff::merge` keeps the x positions which both grids have. If they have none, the lower staff is resampled to the
/// grid of the upper one.
fn merge_grand_staff(upper: &Arc<Staff>, lower: &Staff) -> Result<Arc<Staff>, Error> {
    let positions = |s: &Staff| -> BTreeSet<i64> { s.grid.iter().map(|p| p.x.round_ties_even() as i64).collect() };
    if positions(upper).intersection(&positions(lower)).count() >= 2 {
        return Ok(Arc::new(upper.merge(lower)?));
    }
    let points: Vec<StaffPoint> =
        upper.grid.iter().filter(|p| lower.min_x <= p.x && p.x <= lower.max_x).cloned().collect();
    if points.is_empty() {
        return Ok(upper.clone());
    }
    let count = lower.grid[0].y.len();
    if lower.grid.iter().any(|p| p.y.len() < count) {
        return Err(Error::Unreadable("A staff has points with fewer lines".into()));
    }
    let x: Vec<f64> = points.iter().map(|p| p.x).collect();
    let lines: Vec<Vec<f64>> = (0..count).map(|line| line_at(lower, &x, |p| p.y[line])).collect();
    let resampled = points
        .iter()
        .enumerate()
        .map(|(k, p)| StaffPoint::new(p.x, lines.iter().map(|line| line[k]).collect(), p.angle))
        .collect::<Result<_, _>>()?;
    let mut resampled = Staff::new(resampled)?;
    resampled.symbols = lower.symbols.clone();
    let mut cut = Staff::new(points)?;
    cut.symbols = upper.symbols.clone();
    Ok(Arc::new(cut.merge(&resampled)?))
}

/// Joins the staffs of a pair into one system if the network doesn't see them as separate, and merges the pairs which
/// it sees as grand staffs. A system of several staffs is certain if the network is sure that all its pairs belong
/// together. `probabilities` has the three classes for each pair.
pub fn group_staffs(staffs: Vec<Staff>, pairs: &[Pair], probabilities: &[Vec<f32>]) -> Result<Vec<MultiStaff>, Error> {
    fn find(system_of: &[usize], mut i: usize) -> usize {
        while system_of[i] != i {
            i = system_of[i];
        }
        i
    }
    let mut system_of: Vec<usize> = (0..staffs.len()).collect();
    for (&(i, j), p) in pairs.iter().zip(probabilities) {
        if p[SEPARATE] < 0.5 {
            let (upper, lower) = (find(&system_of, i), find(&system_of, j));
            system_of[lower] = upper;
        }
    }
    let grand_staffs: BTreeMap<usize, usize> = select_grand_staffs(pairs, probabilities).into_iter().collect();
    let lower_staffs: BTreeSet<usize> = grand_staffs.values().copied().collect();
    let staffs: Vec<Arc<Staff>> = staffs.into_iter().map(Arc::new).collect();
    // In the order in which their first staff comes.
    let mut systems: Vec<(usize, Vec<Arc<Staff>>)> = Vec::new();
    for (i, staff) in staffs.iter().enumerate().filter(|(i, _)| !lower_staffs.contains(i)) {
        let staff = match grand_staffs.get(&i) {
            Some(&lower) => merge_grand_staff(staff, &staffs[lower])?,
            None => staff.clone(),
        };
        let root = find(&system_of, i);
        match systems.iter_mut().find(|(known, _)| *known == root) {
            Some((_, system)) => system.push(staff),
            None => systems.push((root, vec![staff])),
        }
    }
    let uncertain: BTreeSet<usize> = pairs
        .iter()
        .zip(probabilities)
        .filter(|(&(i, j), p)| {
            // NumPy compares in single precision here.
            find(&system_of, i) == find(&system_of, j) && p[SEPARATE] > (1.0 - CERTAIN_PROBABILITY) as f32
        })
        .map(|(&(i, _), _)| find(&system_of, i))
        .collect();
    let mut result: Vec<MultiStaff> = systems
        .into_iter()
        .map(|(root, system)| {
            let certain = system.len() > 1 && !uncertain.contains(&root);
            MultiStaff::new(system, Vec::new(), certain)
        })
        .collect();
    result.sort_by(|a, b| a.staffs[0].min_y.total_cmp(&b.staffs[0].min_y));
    Ok(result)
}

/// Joins staffs which the second network sees as pieces of one staff.
pub async fn join_pieces_with_model(
    networks: &impl Networks,
    predictions: &InputPredictions,
    staffs: Vec<Staff>,
) -> Result<Vec<Staff>, Error> {
    let pairs = horizontal_pairs(&staffs);
    if pairs.is_empty() {
        return Ok(staffs);
    }
    let (crops, features) = horizontal_inputs(predictions, &staffs, &pairs);
    let inputs = vec![("crop", crops), ("features", features)];
    let probabilities = predict(networks, Network::StaffPieces, inputs, &[pairs.len(), 2]).await?;
    join_staff_pieces(&staffs, &pairs, &probabilities)
}

/// The y of the center line at x, extrapolated beyond the ends of the staff along the slope of its last 20 units.
fn center_at(staff: &Staff, x: f64) -> f64 {
    let xs: Vec<f64> = staff.grid.iter().map(|p| p.x).collect();
    let ys: Vec<f64> = staff.grid.iter().map(|p| (top_line(p) + bottom_line(p)) / 2.0).collect();
    let (first, last) = (xs[0], xs[xs.len() - 1]);
    if (first <= x && x <= last) || xs.len() < 2 {
        return interp(x, &xs, &ys);
    }
    let reach = 20.0 * staff.average_unit_size;
    let near = if x > last {
        let from = xs.partition_point(|&v| v < last - reach);
        from.min(xs.len() - 2)..xs.len()
    } else {
        0..xs.partition_point(|&v| v <= first + reach).max(2)
    };
    let (slope, intercept) = polyfit_line(&xs[near.clone()], &ys[near]);
    slope * x + intercept
}

/// Vertical offset of the right staff, both extrapolated to the middle of the gap.
fn offset(left: &Staff, right: &Staff) -> f64 {
    let middle = (left.max_x + right.min_x) / 2.0;
    center_at(right, middle) - center_at(left, middle)
}

/// The right staff starts right of the start of the left one, at about the same height.
fn is_same_row(left: &Staff, right: &Staff) -> bool {
    right.min_x > left.min_x && right.max_x > left.max_x && offset(left, right).abs() < 4.0 * unit_of(left, right)
}

/// Each staff with the closest staff right of it in the same row.
pub fn horizontal_pairs(staffs: &[Staff]) -> Vec<Pair> {
    let right_of = |i: usize| {
        let candidates = (0..staffs.len()).filter(|&j| j != i && is_same_row(&staffs[i], &staffs[j]));
        Some((i, smallest(staffs, candidates, |s| s.min_x)?))
    };
    (0..staffs.len()).filter_map(right_of).collect()
}

/// The end of the left staff, the gap and the start of the right staff. The rows follow the lines of the left staff,
/// then of the right staff and blend between them in the gap.
fn horizontal_crop(page: &PageChannels, left: &Staff, right: &Staff) -> Vec<f32> {
    let unit = unit_of(left, right);
    let share = |i: usize| i as f64 / END_WIDTH as f64;
    let end = |i: usize| left.max_x + (share(i) - 1.0) * END_UNITS as f64 * unit;
    let start = |i: usize| right.min_x + share(i) * END_UNITS as f64 * unit;
    let mut x: Vec<f64> = (0..END_WIDTH).map(end).collect();
    x.extend(linspace(left.max_x, right.min_x, GAP_WIDTH));
    x.extend((0..END_WIDTH).map(start));
    let blend = [vec![0.0; END_WIDTH], linspace(0.0, 1.0, GAP_WIDTH), vec![1.0; END_WIDTH]].concat();
    let blended = |line: fn(&StaffPoint) -> f64| -> Vec<f64> {
        let (left, right) = (line_at(left, &x, line), line_at(right, &x, line));
        blend.iter().zip(left.iter().zip(&right)).map(|(b, (l, r))| (1.0 - b) * l + b * r).collect()
    };
    let (tops, bottoms) = (blended(top_line), blended(bottom_line));
    let (above, below) = (moved(&tops, -3.0 * unit), moved(&bottoms, 3.0 * unit));
    crop(page, &x, &PIECES_ROWS, &[above, tops, bottoms, below])
}

fn horizontal_pair_features(left: &Staff, right: &Staff) -> [f32; FEATURES] {
    let unit = unit_of(left, right);
    [
        offset(left, right) / unit,
        (right.min_x - left.max_x) / unit / 10.0,
        (left.average_unit_size / right.average_unit_size).ln(),
        (left.max_x - left.min_x) / unit / 100.0,
        (right.max_x - right.min_x) / unit / 100.0,
    ]
    .map(|v| v as f32)
}

/// The crops and the features of horizontal pairs.
pub fn horizontal_inputs(predictions: &InputPredictions, staffs: &[Staff], pairs: &[Pair]) -> (Tensor, Tensor) {
    let page = page_channels(predictions, staffs);
    let crops = pairs.iter().map(|&(i, j)| horizontal_crop(&page, &staffs[i], &staffs[j])).collect();
    let features = pairs.iter().flat_map(|&(i, j)| horizontal_pair_features(&staffs[i], &staffs[j])).collect();
    (stack(crops, PIECES_HEIGHT, PIECES_WIDTH), Tensor { dims: vec![pairs.len(), FEATURES], data: features })
}

/// One staff from two pieces in a row, where they overlap the left one is used.
fn join_pieces(left: &Staff, right: &Staff) -> Result<Staff, Error> {
    let grid = left.grid.iter().chain(right.grid.iter().filter(|p| p.x > left.max_x)).cloned().collect();
    let mut joined = Staff::new(grid)?;
    joined.symbols = [&left.symbols[..], &right.symbols].concat();
    Ok(joined)
}

/// Joins the pairs which the network sees as pieces of the same staff. `probabilities` has the two classes for each
/// pair.
pub fn join_staff_pieces(staffs: &[Staff], pairs: &[Pair], probabilities: &[Vec<f32>]) -> Result<Vec<Staff>, Error> {
    let same = pairs.iter().zip(probabilities).filter(|(_, p)| p[SAME_STAFF] > 0.5);
    let right_of: BTreeMap<usize, usize> = same.map(|(&pair, _)| pair).collect();
    let mut used = BTreeSet::new();
    let mut result = Vec::new();
    for i in sorted_by(staffs, |s| s.min_x) {
        if !used.insert(i) {
            continue;
        }
        let mut staff = staffs[i].clone();
        let mut last = i;
        while let Some(&next) = right_of.get(&last).filter(|next| !used.contains(next)) {
            used.insert(next);
            staff = join_pieces(&staff, &staffs[next])?;
            last = next;
        }
        result.push(staff);
    }
    result.sort_by(|a, b| a.min_y.total_cmp(&b.min_y));
    Ok(result)
}
