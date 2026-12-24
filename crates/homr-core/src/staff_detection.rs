//! homr/staff_detection.py. Left out: drawing for debugging, and prepare_staff_image and
//! StaffLineSegment.is_overlapping, which homr never calls.
use crate::bounding_boxes::{create_rotated_bounding_box, touch_candidates, AngledBoundingBox, RotatedBoundingBox};
use crate::constants;
use crate::constants::NUMBER_OF_LINES_ON_A_STAFF;
use crate::find_peaks::{find_peaks, PeakOptions};
use crate::model::{Staff, StaffPoint};
use crate::numpy::{floor_div, mean, median, std};
use crate::Error;
use homr_cv::{dilate_with, min_area_rect, threshold_binary, Image, Kernel, Point, RotatedRect};
use std::cmp::Ordering;
use std::ops::Range;
use std::rc::Rc;

/// The order Python sorts numbers in: the two zeros are equal.
pub(crate) fn compare(a: f64, b: f64) -> Ordering {
    (a + 0.0).total_cmp(&(b + 0.0))
}

fn smallest(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(f64::INFINITY, f64::min)
}

fn largest(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(f64::NEG_INFINITY, f64::max)
}

/// Thickens the lines of a mask by a small ellipse of this width and height.
pub fn make_lines_stronger(image: &Image, kernel_size: (usize, usize)) -> Image {
    let kernel = Kernel::ellipse(kernel_size.0, kernel_size.1);
    threshold_binary(&dilate_with(image, &kernel), 0, 1)
}

/// A staff line, as far as its pieces continue each other.
#[derive(Clone, Debug)]
struct StaffLineSegment {
    /// From left to right, never empty.
    fragments: Vec<RotatedBoundingBox>,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl StaffLineSegment {
    fn new(mut fragments: Vec<RotatedBoundingBox>) -> Self {
        fragments.sort_by(|a, b| compare(a.center().0, b.center().0));
        StaffLineSegment {
            min_x: smallest(fragments.iter().map(|f| f.center().0 - f.size().0 / 2.0)),
            max_x: largest(fragments.iter().map(|f| f.center().0 + f.size().0 / 2.0)),
            min_y: smallest(fragments.iter().map(|f| f.center().1 - f.size().1 / 2.0)),
            max_y: largest(fragments.iter().map(|f| f.center().1 + f.size().1 / 2.0)),
            fragments,
        }
    }

    fn merge(&self, other: &StaffLineSegment) -> StaffLineSegment {
        let mut fragments = self.fragments.clone();
        for fragment in &other.fragments {
            if !fragments.contains(fragment) {
                fragments.push(fragment.clone());
            }
        }
        StaffLineSegment::new(fragments)
    }

    fn get_at(&self, x: f64) -> Option<&RotatedBoundingBox> {
        let tolerance = constants::STAFF_LINE_SEGMENT_X_TOLERANCE;
        self.fragments.iter().find(|f| {
            let (center, half) = (f.center().0, f.size().0 / 2.0);
            x >= center - half - tolerance && x <= center + half + tolerance
        })
    }

    fn y_at(&self, x: f64) -> f64 {
        self.get_at(x).unwrap_or(&self.fragments[0]).get_center_extrapolated(x)
    }

    fn contains_all_of(&self, other: &StaffLineSegment) -> bool {
        other.fragments.iter().all(|f| self.fragments.contains(f))
    }
}

/// Five parallel lines at a symbol that is always on a staff, such as a clef: a reliable place to start building a
/// staff from.
#[derive(Debug)]
struct StaffAnchor {
    lines: Vec<StaffLineSegment>,
    average_unit_size: f64,
    symbol: RotatedBoundingBox,
    /// The top and the bottom of the place where the pieces of this staff can be.
    zone: (i32, i32),
}

impl StaffAnchor {
    fn new(lines: Vec<StaffLineSegment>, symbol: RotatedBoundingBox) -> Self {
        let x = symbol.center().0;
        let mut ys: Vec<f64> = lines.iter().map(|l| l.fragments[0].get_center_extrapolated(x)).collect();
        ys.sort_by(|a, b| compare(*a, *b));
        let distances: Vec<f64> = ys.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let average_unit_size = mean(&distances);
        let ledger_lines = 5.0 * average_unit_size;
        let zone = (
            (smallest(lines.iter().map(|l| l.min_y)) - ledger_lines) as i32,
            (largest(lines.iter().map(|l| l.max_y)) + ledger_lines) as i32,
        );
        StaffAnchor { lines, average_unit_size, symbol, zone }
    }

    fn x(&self) -> f64 {
        self.symbol.center().0
    }
}

fn mean_unit_size<'a>(anchors: impl IntoIterator<Item = &'a Rc<StaffAnchor>>) -> f64 {
    mean(&anchors.into_iter().map(|a| a.average_unit_size).collect::<Vec<_>>())
}

/// The five lines of a staff and the anchors they go through.
struct StaffDraft {
    lines: Vec<StaffLineSegment>,
    anchors: Vec<Rc<StaffAnchor>>,
}

impl StaffDraft {
    fn merge(&self, other: &StaffDraft) -> StaffDraft {
        StaffDraft {
            lines: self.lines.iter().zip(&other.lines).map(|(line, other)| other.merge(line)).collect(),
            anchors: [&self.anchors[..], &other.anchors].concat(),
        }
    }
}

/// A staff made of the pieces found on the page: it has gaps, and its lines start and end at different places.
struct RawStaff {
    bounds: RotatedBoundingBox,
    draft: StaffDraft,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl RawStaff {
    fn new(draft: StaffDraft) -> Self {
        let fragments = draft.lines.iter().flat_map(|l| &l.fragments);
        let contour: Vec<Point> = fragments.flat_map(|f| f.contours.iter().copied()).collect();
        let bounds = RotatedBoundingBox::new(min_area_rect(&contour), contour.into(), 0);
        let ((x, y), (width, height)) = (bounds.center(), bounds.size());
        RawStaff {
            min_x: x - width / 2.0,
            max_x: x + width / 2.0,
            min_y: y - height / 2.0,
            max_y: y + height / 2.0,
            bounds,
            draft,
        }
    }

    fn is_overlapping(&self, other: &RawStaff) -> bool {
        self.bounds.is_overlapping(&other.bounds)
    }
}

fn find_staff_for_anchor(anchor: &StaffAnchor, staffs: &[StaffDraft]) -> Option<usize> {
    let shares_a_line = |staff: &StaffDraft| {
        anchor.lines.iter().zip(&staff.lines).any(|(anchor_line, line)| line.contains_all_of(anchor_line))
    };
    staffs.iter().position(shares_a_line)
}

/// Joins fragments to lines, and builds staffs from the lines that go through the anchors.
fn find_raw_staffs_by_connecting_line_fragments(
    anchors: &[Rc<StaffAnchor>],
    staff_fragments: &[RotatedBoundingBox],
) -> Vec<RawStaff> {
    let mut staffs: Vec<StaffDraft> = Vec::new();
    for anchor in anchors {
        let existing = find_staff_for_anchor(anchor, &staffs);
        let (top, bottom) = (anchor.zone.0 as f64, anchor.zone.1 as f64);
        let in_zone = staff_fragments.iter().filter(|f| f.center().1 >= top && f.center().1 <= bottom);
        let connected = connect_staff_lines(in_zone.collect(), anchor.average_unit_size);
        let whole_line = |anchor_line: &StaffLineSegment| {
            let mut matching = connected.iter().filter(|line| line.contains_all_of(anchor_line));
            match (matching.next(), matching.next()) {
                (Some(line), None) => line.clone(),
                _ => anchor_line.clone(),
            }
        };
        let draft = StaffDraft { lines: anchor.lines.iter().map(whole_line).collect(), anchors: vec![anchor.clone()] };
        let draft = match existing {
            Some(i) => staffs.remove(i).merge(&draft),
            None => draft,
        };
        staffs.push(draft);
    }
    staffs.into_iter().map(RawStaff::new).collect()
}

/// Sometimes the same staff is found twice, but its parts are not connected. Keeps one of them.
fn remove_duplicate_staffs(staffs: Vec<RawStaff>) -> Vec<RawStaff> {
    let mut result: Vec<RawStaff> = Vec::new();
    for staff in staffs {
        let overlapping: Vec<&RawStaff> = result.iter().filter(|other| staff.is_overlapping(other)).collect();
        match overlapping[..] {
            [] => result.push(staff),
            // The one with the most anchors is the most reliable.
            [other] if other.draft.anchors.len() < staff.draft.anchors.len() => {
                let duplicate = other.bounds.clone();
                result.retain(|s| s.bounds != duplicate);
                result.push(staff);
            }
            _ => {}
        }
    }
    result
}

/// Whether most columns between two staffs have ink: their lines, or symbols on them. The gutter between the pages of
/// a book is empty, even if the staffs of both pages line up.
fn gap_has_ink(left: &RawStaff, right: &RawStaff, ink: &[&Image; 2]) -> bool {
    let (x0, x1) = ((left.max_x as i32).max(0) as usize, (right.min_x as i32).max(0) as usize);
    if x1 <= x0 {
        return true;
    }
    let y0 = (left.min_y.min(right.min_y) as i32).max(0) as usize;
    let y1 = (left.max_y.max(right.max_y) as i32).max(0) as usize;
    let columns = x0..x1.min(ink[0].width);
    let rows = y0..y1.min(ink[0].height);
    let has_ink = |x: usize| rows.clone().any(|y| ink.iter().any(|image| image.row(y)[x] > 0));
    let with_ink = columns.clone().filter(|&x| has_ink(x)).count();
    !columns.is_empty() && with_ink as f64 / columns.len() as f64 >= 0.5
}

/// Whether `right` continues `left` in the same row: the gap is short and the lines line up. One line may be off, as
/// following the lines sometimes jumps to a neighboring one.
fn continues(left: &RawStaff, right: &RawStaff) -> bool {
    let unit_size = mean_unit_size(left.draft.anchors.iter().chain(&right.draft.anchors));
    let gap = right.min_x - left.max_x;
    if unit_size <= 0.0 || gap < 0.0 || gap > 15.0 * unit_size {
        return false;
    }
    let lines_up = |(left, right): &(&StaffLineSegment, &StaffLineSegment)| {
        let left_y = left.fragments[left.fragments.len() - 1].get_center_extrapolated(left.max_x);
        let right_y = right.fragments[0].get_center_extrapolated(right.min_x);
        (left_y - right_y).abs() <= unit_size / 2.0
    };
    left.draft.lines.iter().zip(&right.draft.lines).filter(lines_up).count() >= NUMBER_OF_LINES_ON_A_STAFF - 1
}

/// Following the lines breaks a staff in two if symbols cover them over a long distance, such as at a change of clef.
/// This joins the two parts again if there is ink between them.
fn merge_staffs_in_same_row(mut staffs: Vec<RawStaff>, ink: &[&Image; 2]) -> Vec<RawStaff> {
    staffs.sort_by(|a, b| compare(a.min_x, b.min_x));
    let mut i = 0;
    while i < staffs.len() {
        let left = &staffs[i];
        let right = staffs[i + 1..].iter().find(|other| continues(left, other) && gap_has_ink(left, other, ink));
        let Some(right) = right else {
            i += 1;
            continue;
        };
        let merged = RawStaff::new(left.draft.merge(&right.draft));
        // As Python's list.remove: the first staff with the same rectangle.
        let same = staffs.iter().position(|s| s.bounds == right.bounds).expect("it is in the list");
        staffs.remove(same);
        staffs[i] = merged;
    }
    staffs
}

/// Joins fragments that continue each other, across gaps too, to lines from the top down.
fn connect_staff_lines(mut fragments: Vec<&RotatedBoundingBox>, unit_size: f64) -> Vec<StaffLineSegment> {
    let max_gap = constants::max_line_gap_size(unit_size);
    // Read from its end, so from left to right.
    fragments.sort_by(|a, b| compare(b.bottom_left().0, a.bottom_left().0));
    let mut lines: Vec<Vec<&RotatedBoundingBox>> = Vec::new();
    // The indices of the lines that may go on.
    let mut active: Vec<usize> = Vec::new();
    let mut last_cleanup_at = 0.0;
    for current in fragments.into_iter().rev() {
        let x = current.bottom_left().0;
        if x - last_cleanup_at > max_gap {
            active.retain(|&i| x - lines[i][lines[i].len() - 1].bottom_right().0 < max_gap);
            last_cleanup_at = x;
        }
        if current.size().0 < constants::is_short_line(unit_size) {
            continue;
        }
        let mut connected = false;
        for &i in &active {
            if lines[i][lines[i].len() - 1].is_overlapping_extrapolated(current, unit_size) {
                lines[i].push(current);
                connected = true;
            }
        }
        if !connected {
            active.push(lines.len());
            lines.push(vec![current]);
        }
    }
    lines.sort_by(|a, b| compare(a[0].center().1, b[0].center().1));
    lines.into_iter().map(|line| StaffLineSegment::new(line.into_iter().cloned().collect())).collect()
}

/// Whether the vertical order of two lines flips somewhere across the width they share. Looking for polygons that
/// overlap would be too strict, as the corners of a wide, slightly turned fragment can touch the next line.
fn are_lines_crossing(lines: &[StaffLineSegment]) -> bool {
    let are_crossing = |a: &StaffLineSegment, b: &StaffLineSegment| {
        let (start, stop) = (a.min_x.max(b.min_x), a.max_x.min(b.max_x));
        if start >= stop {
            return false;
        }
        let (at_start, at_stop) = (a.y_at(start) - b.y_at(start), a.y_at(stop) - b.y_at(stop));
        at_start == 0.0 || at_stop == 0.0 || (at_start > 0.0) != (at_stop > 0.0)
    };
    lines.iter().enumerate().any(|(i, a)| lines[i + 1..].iter().any(|b| are_crossing(a, b)))
}

fn are_lines_parallel(lines: &[StaffLineSegment], unit_size: f64) -> bool {
    let fragments = || lines.iter().flat_map(|l| &l.fragments);
    let average_angle = mean(&fragments().map(|f| f.angle()).collect::<Vec<_>>());
    fragments().all(|f| {
        (f.angle() - average_angle).abs() <= constants::MAX_ANGLE_FOR_LINES_TO_BE_PARALLEL
            || f.size().0 <= constants::is_short_connected_line(unit_size)
    })
}

fn begins_or_ends_on_one_staff_line(line: &RotatedBoundingBox, staff: &[StaffLineSegment], unit_size: f64) -> bool {
    let (x, y) = line.center();
    let mut fragments = staff.iter().filter_map(|staff_line| staff_line.get_at(x));
    fragments.any(|f| (f.get_center_extrapolated(x) - y).abs() < unit_size)
}

/// Looks for five parallel lines that go over symbols which are always on a staff, or are interrupted by them.
fn find_staff_anchors(
    staff_fragments: &[RotatedBoundingBox],
    symbols: &[RotatedBoundingBox],
    are_clefs: bool,
) -> Vec<Rc<StaffAnchor>> {
    // A symbol interrupts the lines, so they are hardest to find at its center and are looked for beside it too.
    let distances: &[i32] = if are_clefs { &[-10, 0, 10, 30, 60, 80] } else { &[-10, -5, 0, 5, 10] };
    let mut result = Vec::new();
    for symbol in symbols.iter().flat_map(|s| distances.iter().map(|&d| s.move_to_x_horizontal_by(d))) {
        let unit_size = (symbol.size().1 / (NUMBER_OF_LINES_ON_A_STAFF - 1) as f64).round_ties_even();
        let taller = symbol.make_box_taller(unit_size as i32);
        let candidates = touch_candidates(staff_fragments, &taller, 0).map(|i| &staff_fragments[i]);
        let mut lines = connect_staff_lines(candidates.filter(|f| f.is_intersecting(&taller)).collect(), unit_size);
        if lines.len() > NUMBER_OF_LINES_ON_A_STAFF {
            lines.retain(|l| l.max_x - l.min_x > constants::is_short_connected_line(unit_size));
        }
        if lines.len() == NUMBER_OF_LINES_ON_A_STAFF
            && are_lines_parallel(&lines, unit_size)
            && !are_lines_crossing(&lines)
            && (are_clefs || begins_or_ends_on_one_staff_line(&symbol, &lines, unit_size))
        {
            result.push(Rc::new(StaffAnchor::new(lines, symbol)));
        }
    }
    result
}

/// The staff at each x, starting at the anchor. An x where the lines can't be told is left out.
fn resample_staff_segment(
    anchor: &StaffAnchor,
    staff: &RawStaff,
    xs: impl Iterator<Item = i32>,
) -> Result<Vec<StaffPoint>, Error> {
    let unit_size = anchor.average_unit_size;
    let mut previous: Vec<f64> =
        anchor.lines.iter().map(|l| l.fragments[0].get_center_extrapolated(anchor.x())).collect();
    let mut result = Vec::new();
    for x in xs.map(|x| x as f64) {
        let fragments: Vec<Option<&RotatedBoundingBox>> = staff.draft.lines.iter().map(|l| l.get_at(x)).collect();
        let mut ys: Vec<Option<f64>> = fragments.iter().map(|f| f.map(|f| f.get_center_extrapolated(x))).collect();
        let known: Vec<f64> = ys.iter().flatten().copied().collect();
        if known.is_empty() {
            continue;
        }
        // As in homr, places among the known lines are taken for places among all lines, although some may be missing.
        for (i, pair) in known.windows(2).enumerate() {
            if pair[1] - pair[0] < 0.5 * unit_size {
                ys[i] = None;
                ys[i + 1] = None;
            }
        }
        for (y, previous) in ys.iter_mut().zip(&previous) {
            *y = y.filter(|y| (y - previous).abs() <= 0.5 * unit_size);
        }
        // Lines that are missing are placed from the one above, or else from the one below.
        let mut last_known = None;
        for i in (0..ys.len()).chain((0..ys.len()).rev()) {
            match (ys[i], last_known) {
                (Some(y), _) => last_known = Some((i, y)),
                (None, Some((from, y))) => ys[i] = Some(y + unit_size * (i as f64 - from as f64)),
                (None, None) => {}
            }
        }
        let Some(ys) = ys.into_iter().collect::<Option<Vec<f64>>>() else { continue };
        let angles: Vec<f64> = fragments.iter().flatten().map(|f| f.angle()).collect();
        previous.clone_from(&ys);
        result.push(StaffPoint::new(x, ys, mean(&angles))?);
    }
    Ok(result)
}

/// Works out the lines of a staff at every tenth pixel, which makes it easier to use from here on. Fails if there is
/// no such place.
fn resample_staff(staff: &RawStaff) -> Result<Staff, Error> {
    const DENSITY: i32 = 10;
    let density = DENSITY as f64;
    let round_to_density = |x: f64| (x / density).round_ties_even() as i32 * DENSITY;
    let mut anchors = staff.draft.anchors.clone();
    anchors.sort_by(|a, b| compare(a.x(), b.x()));
    let mut start = round_to_density(floor_div(staff.min_x, density) * density);
    let stop = round_to_density((floor_div(staff.max_x, density) + 1.0) * density);
    let mut grid = Vec::new();
    for (i, anchor) in anchors.iter().enumerate() {
        let to_left = (start..round_to_density(anchor.x())).step_by(DENSITY as usize);
        let to_right = match anchors.get(i + 1) {
            Some(next) => anchor.x() as i32..((anchor.x() + next.x()) / 2.0) as i32,
            None => round_to_density(anchor.x())..stop,
        };
        start = round_to_density(to_right.end as f64);
        let left_part = resample_staff_segment(anchor, staff, to_left.rev())?;
        grid.extend(left_part.into_iter().rev());
        grid.extend(resample_staff_segment(anchor, staff, to_right.step_by(DENSITY as usize))?);
    }
    Staff::new(grid)
}

/// Removes staffs that reach beyond the page, and short ones at its left or right edge.
fn filter_edge_of_vision(mut staffs: Vec<Staff>, page: &Image) -> Vec<Staff> {
    let (width, height) = (page.width as f64, page.height as f64);
    let usual_width = mean(&staffs.iter().map(|s| s.max_x - s.min_x).collect::<Vec<_>>());
    staffs.retain(|staff| {
        let is_short = staff.max_x - staff.min_x < usual_width / 2.0;
        let is_at_edge = staff.min_x < 0.01 * width || staff.max_x > 0.99 * width;
        staff.max_y < height && staff.min_y >= 0.0 && !(is_at_edge && is_short)
    });
    staffs
}

/// The left and right end of the long staffs on the page: the median, as a staff can be joined to one of a neighbor
/// page. `extents` must not be empty.
fn main_column(extents: &[(f64, f64)]) -> (f64, f64) {
    let longest = largest(extents.iter().map(|(left, right)| right - left));
    let long = extents.iter().filter(|(left, right)| right - left >= 0.75 * longest);
    let (left, right): (Vec<f64>, Vec<f64>) = long.copied().unzip();
    (median(&left), median(&right))
}

fn share_in_column(left: f64, right: f64, column: (f64, f64)) -> f64 {
    if right > left {
        (right.min(column.1) - left.max(column.0)) / (right - left)
    } else {
        0.0
    }
}

/// Where the staffs of the left page end, if the photo shows two pages side by side: two columns of at least two
/// staffs each, with an empty gutter between them and of similar width.
fn end_of_left_page(staffs: &[Staff]) -> Option<f64> {
    let median_of =
        |staffs: &[&Staff], of: fn(&Staff) -> f64| median(&staffs.iter().map(|s| of(s)).collect::<Vec<_>>());
    let unit_size = median_of(&staffs.iter().collect::<Vec<_>>(), |s| s.average_unit_size);
    let mut ends: Vec<f64> = staffs.iter().map(|s| s.max_x).collect();
    ends.sort_by(|a, b| compare(*a, *b));
    ends.into_iter().find(|&end| {
        let (left, right): (Vec<&Staff>, Vec<&Staff>) = staffs.iter().partition(|s| s.max_x <= end);
        let width = |s: &Staff| s.max_x - s.min_x;
        left.len() >= 2
            && right.len() >= 2
            && smallest(right.iter().map(|s| s.min_x)) - end >= 2.0 * unit_size
            && median_of(&left, width) >= median_of(&right, width) / 2.0
    })
}

/// Removes staffs of a neighbor page, as in the photo of a book. If two pages are fully visible, the left one stays.
/// Staffs of a partly visible page are much shorter than those of the page, and mostly beside them.
fn filter_neighbor_page(mut staffs: Vec<Staff>) -> Vec<Staff> {
    if staffs.is_empty() {
        return staffs;
    }
    if let Some(end) = end_of_left_page(&staffs) {
        staffs.retain(|s| s.max_x <= end);
    }
    let column = main_column(&staffs.iter().map(|s| (s.min_x, s.max_x)).collect::<Vec<_>>());
    let min_width = (column.1 - column.0) / 2.0;
    staffs.retain(|s| s.max_x - s.min_x >= min_width || share_in_column(s.min_x, s.max_x, column) >= 0.5);
    staffs
}

fn filter_unusual_anchors(mut anchors: Vec<Rc<StaffAnchor>>) -> Vec<Rc<StaffAnchor>> {
    let unit_sizes: Vec<f64> = anchors.iter().map(|a| a.average_unit_size).collect();
    let (average, deviation) = (mean(&unit_sizes), std(&unit_sizes));
    anchors.retain(|a| (a.average_unit_size - average).abs() <= 3.0 * deviation);
    anchors
}

/// The columns where the clefs are, and a little to their right, where staff lines are expected.
fn init_zones(clef_anchors: &[Rc<StaffAnchor>], page_width: usize) -> Vec<Range<i32>> {
    const MARGIN_RIGHT: f64 = 10.0;
    let zone = |anchor: &Rc<StaffAnchor>| {
        let (start, stop) = (anchor.symbol.bottom_left().0, anchor.symbol.top_right().0 + MARGIN_RIGHT);
        (start as i32).max(0)..(stop as i32).min(page_width as i32)
    };
    let mut zones: Vec<Range<i32>> = clef_anchors.iter().map(zone).collect();
    zones.sort_by_key(|z| z.start);
    let mut result: Vec<Range<i32>> = Vec::new();
    for zone in zones {
        match result.last_mut() {
            Some(last) if zone.start < last.end => last.end = zone.end,
            _ => result.push(zone),
        }
    }
    result
}

/// homr's filter_line_peaks, of which it uses only the groups: splits rows of lines where the distance is larger than
/// between the lines of a staff. Needs two rows.
fn group_rows(rows: &[usize]) -> Vec<&[usize]> {
    let mut gaps: Vec<f64> = rows.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    gaps.sort_by(f64::total_cmp);
    let count = ((rows.len() as f64 * 0.2).round_ties_even() as usize).max(5);
    let max_gap = mean(&gaps[..count.min(gaps.len())]) * 1.5;
    rows.chunk_by(|a, b| (b - a) as f64 <= max_gap).collect()
}

/// The rows of the lines of each staff in some columns of the staff mask.
fn find_horizontal_lines(image: &Image, columns: &Range<i32>, unit_size: f64) -> Vec<Vec<usize>> {
    let columns = columns.start as usize..columns.end.max(columns.start) as usize;
    let mut counts = vec![0.0];
    counts.extend((0..image.height).map(|y| {
        let count = image.row(y).get(columns.clone()).map_or(0, |row| row.iter().filter(|&&v| v > 0).count());
        count as u16 as f64
    }));
    counts.push(0.0);
    let (average, deviation) = (mean(&counts), std(&counts));
    if deviation == 0.0 {
        return Vec::new();
    }
    let norm: Vec<f64> = counts.iter().map(|c| (c - average) / deviation).collect();
    // The distance joins the peaks within one line, with some room, as two lines can be a little closer than usual.
    let options = PeakOptions { height: Some(0.0), distance: Some(0.7 * unit_size), prominence: Some(1.0) };
    let rows: Vec<usize> = find_peaks(&norm, options).into_iter().map(|peak| peak - 1).collect();
    if rows.len() < NUMBER_OF_LINES_ON_A_STAFF {
        return Vec::new();
    }
    let groups = group_rows(&rows).into_iter().filter(|group| group.len() == NUMBER_OF_LINES_ON_A_STAFF);
    groups.map(<[usize]>::to_vec).collect()
}

/// A box over the five lines of each staff in some columns of the page.
fn find_five_line_groups(image: &Image, zones: &[Range<i32>], unit_size: f64) -> Vec<RotatedBoundingBox> {
    let mut result = Vec::new();
    for zone in zones {
        for group in find_horizontal_lines(image, zone, unit_size) {
            let (top, bottom) = (group[0], group[group.len() - 1]);
            // Python cuts both to whole pixels.
            let center = (zone.start + (zone.end - zone.start) / 2, (top + bottom) / 2);
            let rect = RotatedRect {
                center: (center.0 as f64, center.1 as f64),
                size: ((zone.end - zone.start) as f64, (bottom - top) as f64),
                angle: 0.0,
            };
            result.push(RotatedBoundingBox::new(rect, Vec::new().into(), 0));
        }
    }
    result
}

/// Looks for more staffs above and below the clefs that were found.
fn predict_other_anchors_from_clefs(clef_anchors: &[Rc<StaffAnchor>], image: &Image) -> Vec<RotatedBoundingBox> {
    if clef_anchors.is_empty() {
        return Vec::new();
    }
    let zones = init_zones(clef_anchors, image.width);
    let mut result = find_five_line_groups(image, &zones, mean_unit_size(clef_anchors));
    result.retain(|r| !r.is_overlapping_with_any(clef_anchors.iter().map(|a| &*a.symbol)));
    result
}

/// Finds staffs whose clef and bar lines were missed, as in a blurry photo, by their lines alone. Keeps only those in
/// the column of the other staffs and where there is no staff yet, as lines that shine through the paper can look
/// like a shifted copy.
fn find_staffs_without_clef(
    raw_staffs: &[RawStaff],
    clef_anchors: &[Rc<StaffAnchor>],
    staff_fragments: &[RotatedBoundingBox],
    image: &Image,
) -> Vec<RawStaff> {
    /// Where to search, as a share of the width of the page.
    const SLICES_ACROSS_PAGE: [f64; 5] = [0.2, 0.35, 0.5, 0.65, 0.8];
    if raw_staffs.is_empty() || clef_anchors.is_empty() {
        return Vec::new();
    }
    let unit_size = mean_unit_size(clef_anchors);
    let slice_width = ((2.0 * unit_size) as i32).max(10);
    let zones = SLICES_ACROSS_PAGE.map(|share| {
        let start = (share * image.width as f64) as i32;
        start..(start + slice_width).min(image.width as i32)
    });
    let mut boxes = find_five_line_groups(image, &zones, unit_size);
    let staff_bounds = || raw_staffs.iter().map(|s| -> &AngledBoundingBox { &s.bounds });
    boxes.retain(|b| !b.is_overlapping_with_any(staff_bounds()));
    let anchors = filter_unusual_anchors(find_staff_anchors(staff_fragments, &boxes, true));
    let mut candidates =
        remove_duplicate_staffs(find_raw_staffs_by_connecting_line_fragments(&anchors, staff_fragments));
    let column = main_column(&raw_staffs.iter().map(|s| (s.min_x, s.max_x)).collect::<Vec<_>>());
    let min_width = (column.1 - column.0) / 2.0;
    candidates.retain(|c| {
        c.max_x - c.min_x >= min_width
            && share_in_column(c.min_x, c.max_x, column) >= 0.9
            && !raw_staffs.iter().any(|s| c.is_overlapping(s))
    });
    candidates
}

/// Splits fragments wider than 100 pixels. They are often curved, and later steps would drop them; the parts follow
/// the curve better.
pub fn break_wide_fragments(fragments: Vec<RotatedBoundingBox>) -> Vec<RotatedBoundingBox> {
    const LIMIT: i32 = 100;
    let mut result = Vec::new();
    for mut remaining in fragments {
        while remaining.size().0 > LIMIT as f64 {
            let Some(min_x) = remaining.contours.iter().map(|p| p.x).min() else { break };
            let (mut left, mut right): (Vec<Point>, Vec<Point>) =
                remaining.contours.iter().partition(|p| p.x < min_x + LIMIT);
            left.sort_by_key(|p| p.x);
            right.sort_by_key(|p| p.x);
            let Some(&first_of_right) = right.first() else { break };
            // The parts should stay connected, so homr gives each one the nearest point of the other. But the right
            // part gets its own first point again, as the left part ends with it by then.
            left.push(first_of_right);
            right.push(first_of_right);
            result.push(create_rotated_bounding_box(left, remaining.debug_id));
            remaining = create_rotated_bounding_box(right, remaining.debug_id);
        }
        result.push(remaining);
    }
    result
}

/// The distance of the staff lines around the clefs, for pages without noteheads.
pub fn estimate_unit_size_from_clefs(
    staff_fragments: &[RotatedBoundingBox],
    clefs_keys: &[RotatedBoundingBox],
) -> Option<f64> {
    let anchors = find_staff_anchors(staff_fragments, clefs_keys, true);
    (!anchors.is_empty()).then(|| median(&anchors.iter().map(|a| a.average_unit_size).collect::<Vec<_>>()))
}

/// The staffs of a page, from the top down, without symbols. They can be warped, have gaps and be interrupted by
/// symbols. `image` and `symbols` are masks of the segmentation.
pub fn detect_staff(
    image: &Image,
    staff_fragments: &[RotatedBoundingBox],
    clefs_keys: &[RotatedBoundingBox],
    likely_bar_or_rest_lines: &[RotatedBoundingBox],
    symbols: &Image,
) -> Result<Vec<Staff>, Error> {
    let clef_anchors = find_staff_anchors(staff_fragments, clefs_keys, true);
    let possible_other_clefs = predict_other_anchors_from_clefs(&clef_anchors, image);
    let mut anchors = clef_anchors.clone();
    anchors.extend(find_staff_anchors(staff_fragments, &possible_other_clefs, true));
    anchors.extend(find_staff_anchors(staff_fragments, likely_bar_or_rest_lines, false));
    let anchors = filter_unusual_anchors(anchors);

    let raw_staffs = remove_duplicate_staffs(find_raw_staffs_by_connecting_line_fragments(&anchors, staff_fragments));
    let mut raw_staffs = merge_staffs_in_same_row(raw_staffs, &[image, symbols]);
    raw_staffs.extend(find_staffs_without_clef(&raw_staffs, &clef_anchors, staff_fragments, image));

    let staffs = raw_staffs.iter().map(resample_staff).collect::<Result<Vec<_>, _>>()?;
    let mut staffs = filter_neighbor_page(filter_edge_of_vision(staffs, image));
    staffs.sort_by(|a, b| compare(a.min_y, b.min_y));
    Ok(staffs)
}

/// homr's tests/test_staff_detection.py. tests/homr_tests.rs has the one for clefs.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StaffPoint;

    fn bounds(center: (f64, f64), size: (f64, f64)) -> RotatedBoundingBox {
        let ((x, y), (half_width, half_height)) = (center, (size.0 / 2.0, size.1 / 2.0));
        let corners = [(-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (1.0, 1.0)];
        let contour: Vec<Point> = corners
            .iter()
            .map(|(dx, dy)| Point { x: (x + dx * half_width) as i32, y: (y + dy * half_height) as i32 })
            .collect();
        RotatedBoundingBox::new(homr_cv::RotatedRect { center, size, angle: 0.0 }, contour.into(), 0)
    }

    /// A staff with lines 10 pixels apart and one piece for each line.
    fn raw_staff(left: f64, right: f64, top: f64) -> RawStaff {
        let line = |i| bounds(((left + right) / 2.0, top + 10.0 * i as f64), (right - left, 2.0));
        let lines: Vec<_> = (0..5).map(|i| StaffLineSegment::new(vec![line(i)])).collect();
        let anchor = StaffAnchor::new(lines.clone(), bounds((left + 10.0, top + 20.0), (20.0, 40.0)));
        RawStaff::new(StaffDraft { lines, anchors: vec![Rc::new(anchor)] })
    }

    fn ink(size: (usize, usize), places: &[Range<usize>]) -> Image {
        let mut ink = Image::filled(size.0, size.1, 1, 0);
        for y in 100..141 {
            places.iter().for_each(|x| ink.data[y * size.0 + x.start..y * size.0 + x.end].fill(1));
        }
        ink
    }

    #[test]
    fn staffs_in_a_row_with_ink_between_them_are_one() {
        let staffs = vec![
            raw_staff(100.0, 500.0, 100.0),
            raw_staff(600.0, 1500.0, 100.0),
            raw_staff(100.0, 500.0, 300.0),
            raw_staff(600.0, 1500.0, 310.0),  // moved by a line
            raw_staff(1800.0, 2500.0, 100.0), // of the next page
        ];
        // A clef covers the gap of the first row, that of the second is empty.
        let (ink, none) = (ink((2600, 400), &[490..610]), Image::filled(2600, 400, 1, 0));
        let merged = merge_staffs_in_same_row(staffs, &[&ink, &none]);
        assert_eq!(merged.len(), 4);
        let first = merged.iter().find(|s| s.min_y < 200.0 && s.max_x < 1600.0).unwrap();
        assert!((first.min_x - 100.0).abs() <= 2.0 && (first.max_x - 1500.0).abs() <= 2.0);
    }

    #[test]
    fn staffs_of_two_pages_stay_apart() {
        let (ink, none) = (ink((1600, 200), &[100..501, 600..1501]), Image::filled(1600, 200, 1, 0));
        let staffs = vec![raw_staff(100.0, 500.0, 100.0), raw_staff(600.0, 1500.0, 100.0)];
        assert_eq!(merge_staffs_in_same_row(staffs, &[&ink, &none]).len(), 2);
    }

    /// Staffs by their left and right end and their top line, after those of the next page are gone.
    fn without_neighbors(staffs: &[(f64, f64, f64)]) -> Vec<(f64, f64, f64)> {
        let staff = |&(left, right, top): &(f64, f64, f64)| {
            let lines: Vec<f64> = (0..5).map(|i| top + 10.0 * i as f64).collect();
            Staff::new([left, right].map(|x| StaffPoint::new(x, lines.clone(), 0.0).unwrap()).to_vec()).unwrap()
        };
        filter_neighbor_page(staffs.iter().map(staff).collect()).iter().map(|s| (s.min_x, s.max_x, s.min_y)).collect()
    }

    #[test]
    fn short_staffs_beside_the_page_are_left_out() {
        let page = [(500.0, 1500.0, 100.0), (500.0, 1500.0, 300.0), (500.0, 1500.0, 500.0), (700.0, 1500.0, 700.0)];
        assert_eq!(without_neighbors(&[&page[..], &[(100.0, 350.0, 300.0)]].concat()), page);
    }

    #[test]
    fn of_two_pages_the_left_one_stays() {
        let left = [100.0, 300.0, 500.0].map(|top| (100.0, 900.0, top));
        let right = [150.0, 350.0, 550.0].map(|top| (1000.0, 1800.0, top));
        assert_eq!(without_neighbors(&[left, right].concat()), left);
    }

    #[test]
    fn pieces_of_a_line_are_joined_from_left_to_right() {
        let pieces = [100.0, 50.0, 150.0].map(|x| bounds((x, 100.0), (40.0, 2.0)));
        let lines = connect_staff_lines(pieces.iter().collect(), 5.0);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].fragments.iter().map(|f| f.center().0).collect::<Vec<_>>(), [50.0, 100.0, 150.0]);
    }

    #[test]
    fn an_empty_mask_has_no_lines() {
        assert!(find_horizontal_lines(&Image::filled(20, 200, 1, 0), &(0..20), 10.0).is_empty());
    }
}
