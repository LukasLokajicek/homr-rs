//! homr/system_repair.py: repairs the grouping of staffs into systems before the transcription.
use crate::constants::NUMBER_OF_LINES_ON_A_STAFF;
use crate::model::{MultiStaff, Staff};
use crate::numpy::median;
use crate::Error;
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// Whether each staff of a system is a grand staff.
pub type Layout = Vec<bool>;

/// How a system is built.
pub fn layout(row: &MultiStaff) -> Layout {
    row.staffs.iter().map(|staff| staff.is_grandstaff).collect()
}

/// Tells staffs apart, as Python's id(). Two staffs with the same numbers are still two.
type StaffId = *const Staff;
type StaffPairs = HashSet<(StaffId, StaffId)>;

fn flatten_staffs(staffs: &[MultiStaff]) -> Vec<Arc<Staff>> {
    staffs.iter().flat_map(|row| row.staffs.iter().cloned()).collect()
}

/// A system of which nothing is known but its staffs.
fn system(staffs: &[Arc<Staff>]) -> MultiStaff {
    MultiStaff::new(staffs.to_vec(), Vec::new(), false)
}

fn is_uniform(staffs: &[MultiStaff]) -> bool {
    staffs.iter().map(layout).collect::<BTreeSet<_>>().len() == 1
}

/// How often each layout occurs.
#[derive(Default)]
struct Counter(HashMap<Layout, usize>);

impl Counter {
    fn add(&mut self, layout: Layout) {
        *self.0.entry(layout).or_default() += 1;
    }

    fn count(&self, layout: &Layout) -> usize {
        self.0.get(layout).copied().unwrap_or(0)
    }

    /// None if there is none or several are equally common.
    fn most_common(&self) -> Option<Layout> {
        let highest = self.0.values().max()?;
        let mut common = self.0.iter().filter(|(_, count)| *count == highest);
        let (layout, _) = common.next()?;
        common.next().is_none().then(|| layout.clone())
    }
}

/// The gap between two staffs where both have points, None if there is no such x.
fn vertical_gap(upper: &Staff, lower: &Staff) -> Option<f64> {
    let x = |x: f64| x.round_ties_even() as i64;
    let upper_points: HashMap<i64, &[f64]> = upper.grid.iter().map(|p| (x(p.x), &p.y[..])).collect();
    let gap = |point: &crate::model::StaffPoint| Some(point.y[0] - upper_points.get(&x(point.x))?.last()?);
    let gaps: Vec<f64> = lower.grid.iter().filter_map(gap).collect();
    (!gaps.is_empty()).then(|| median(&gaps))
}

/// Pairs of neighboring single staffs which can form a grand staff: they overlap and, in unit sizes, are not further
/// apart than the grand staffs on the page. If strict, staffs of different systems must also be closer to each other
/// than to single staffs right above and below, else the pairing is a guess. Without `guess_lone_staffs`, this also
/// applies to two staffs which are systems of their own, as evenly spaced single staffs don't show which belong
/// together.
fn possible_grandstaffs(staffs: &[MultiStaff], strict: bool, guess_lone_staffs: bool) -> StaffPairs {
    const LINES: usize = NUMBER_OF_LINES_ON_A_STAFF;
    let flat_staffs = flatten_staffs(staffs);
    let system_of: HashMap<StaffId, usize> =
        staffs.iter().enumerate().flat_map(|(i, row)| row.staffs.iter().map(move |s| (Arc::as_ptr(s), i))).collect();
    let grandstaff_gaps: Vec<f64> = flat_staffs
        .iter()
        .filter(|staff| staff.is_grandstaff)
        .flat_map(|staff| &staff.grid)
        .filter(|point| point.y.len() == 2 * LINES)
        .map(|p| (p.y[LINES] - p.y[LINES - 1]) * (LINES - 1) as f64 / (p.y[LINES - 1] - p.y[0]))
        .collect();
    let max_gap = if grandstaff_gaps.is_empty() { f64::INFINITY } else { 1.5 * median(&grandstaff_gaps) };
    let pairs: Vec<(&Arc<Staff>, &Arc<Staff>)> = flat_staffs.iter().zip(flat_staffs.iter().skip(1)).collect();
    let measured: Vec<Option<f64>> = pairs.iter().map(|(upper, lower)| vertical_gap(upper, lower)).collect();
    // Without overlap, the distance of the bounding boxes is good enough for a comparison.
    let gaps: Vec<f64> =
        measured.iter().zip(&pairs).map(|(gap, (upper, lower))| gap.unwrap_or(lower.min_y - upper.max_y)).collect();
    let single = |(upper, lower): (&Arc<Staff>, &Arc<Staff>)| !upper.is_grandstaff && !lower.is_grandstaff;
    let mut result = StaffPairs::new();
    for (i, &(upper, lower)) in pairs.iter().enumerate() {
        let unit_size = upper.average_unit_size.min(lower.average_unit_size);
        let Some(gap) = measured[i] else { continue };
        if !single(pairs[i]) || gap > max_gap * unit_size {
            continue;
        }
        let neighbors = [i.wrapping_sub(1), i + 1];
        let closest =
            neighbors.iter().filter(|&&j| pairs.get(j).is_some_and(|&p| single(p))).all(|&j| gap < 0.8 * gaps[j]);
        let (upper, lower) = (Arc::as_ptr(upper), Arc::as_ptr(lower));
        let connected = system_of[&upper] == system_of[&lower];
        let lone = [upper, lower].iter().all(|s| staffs[system_of[s]].staffs.len() == 1);
        let guess = !strict && (guess_lone_staffs || !lone);
        if guess || connected || closest {
            result.insert((upper, lower));
        }
    }
    result
}

/// Fits the staffs to the layout. Two single staffs in `grandstaffs` can form a grand staff, if its brace was missed.
/// None if the staffs don't fit.
fn fit_to_layout(
    staffs: &[Arc<Staff>],
    layout: &Layout,
    grandstaffs: &StaffPairs,
) -> Result<Option<Vec<Arc<Staff>>>, Error> {
    let mut result = Vec::new();
    let mut rest = staffs;
    for &is_grandstaff in layout {
        rest = match rest {
            [staff, rest @ ..] if staff.is_grandstaff == is_grandstaff => {
                result.push(staff.clone());
                rest
            }
            [upper, lower, rest @ ..]
                if is_grandstaff
                    && !upper.is_grandstaff
                    && !lower.is_grandstaff
                    && grandstaffs.contains(&(Arc::as_ptr(upper), Arc::as_ptr(lower))) =>
            {
                result.push(Arc::new(upper.merge(lower)?));
                rest
            }
            _ => return Ok(None),
        };
    }
    Ok(rest.is_empty().then_some(result))
}

type Staffs = Vec<Arc<Staff>>;

/// Fits the first systems to the layout. Returns the staffs and the number of systems. Without a grand staff in the
/// layout, only systems with a connected system among them are joined, else nothing tells which single staffs belong
/// together.
fn fit_neighbors(
    staffs: &[MultiStaff],
    layout: &Layout,
    grandstaffs: &StaffPairs,
) -> Result<Option<(Staffs, usize)>, Error> {
    for count in 1..=staffs.len() {
        let group = flatten_staffs(&staffs[..count]);
        if group.len() > 2 * layout.len() {
            return Ok(None);
        }
        if !layout.contains(&true) && count > 1 && group.len() == count {
            continue;
        }
        if let Some(fitted) = fit_to_layout(&group, layout, grandstaffs)? {
            return Ok(Some((fitted, count)));
        }
    }
    Ok(None)
}

/// Splits systems which repeat the layout, unless the staff relation network is sure about them, and joins neighbor
/// systems which together have it. Other systems are kept, as the layout can change on a page, e.g. a piano intro
/// before the voice enters. Two single staffs become a grand staff only if they pair up, see `possible_grandstaffs`.
fn repair_towards(
    staffs: &[MultiStaff],
    wanted: &Layout,
    strict: bool,
    guess_lone_staffs: bool,
) -> Result<Vec<MultiStaff>, Error> {
    let grandstaffs = possible_grandstaffs(staffs, strict, guess_lone_staffs);
    let mut result = Vec::new();
    let mut rest = staffs;
    while let Some(row) = rest.first() {
        let found = layout(row);
        let repeats = found.len() > wanted.len() && found == wanted.repeat(found.len() / wanted.len().max(1));
        let mut used = 1;
        if found == *wanted {
            result.push(row.clone());
        } else if repeats && !row.certain {
            result.extend(row.staffs.chunks(wanted.len()).map(system));
        } else if let Some((fitted, count)) = fit_neighbors(rest, wanted, &grandstaffs)? {
            result.push(system(&fitted));
            used = count;
        } else {
            result.push(row.clone());
        }
        rest = &rest[used..];
    }
    Ok(result)
}

/// The staves in systems with the layout after the repair. Systems which split a detected system or merge single
/// staffs into a grand staff count half, as they contradict the detection. Joined neighbor systems count fully, as
/// connections are often missed.
fn repair_score(staffs: &[MultiStaff], wanted: &Layout) -> Result<f64, Error> {
    let system_of: HashMap<StaffId, &MultiStaff> =
        staffs.iter().flat_map(|row| row.staffs.iter().map(move |s| (Arc::as_ptr(s), row))).collect();
    let mut score = 0.0;
    for row in repair_towards(staffs, wanted, true, true)?.iter().filter(|row| layout(row) == *wanted) {
        let contained = |source: &&MultiStaff| {
            source.staffs.iter().all(|staff| row.staffs.iter().any(|other| Arc::ptr_eq(staff, other)))
        };
        let agrees = row.staffs.iter().all(|staff| system_of.get(&Arc::as_ptr(staff)).is_some_and(contained));
        let staves = row.staffs.len() + wanted.iter().filter(|&&is_grandstaff| is_grandstaff).count();
        score += staves as f64 * if agrees { 1.0 } else { 0.5 };
    }
    Ok(score)
}

/// Layouts of systems and neighbor systems which mix single and grand staffs.
fn mixed_layouts(staffs: &[MultiStaff]) -> Counter {
    let mut mixed = Counter::default();
    for found in staffs.iter().map(layout) {
        if found.contains(&true) && found.contains(&false) {
            mixed.add(found);
        }
    }
    for pair in staffs.windows(2) {
        let pair = [layout(&pair[0]), layout(&pair[1])].concat();
        if pair == [false, true] || pair == [true, false] {
            mixed.add(pair);
        }
    }
    mixed
}

/// The layout which systems that mix single and grand staffs show, if it occurs at least twice.
fn shown_by_mixed_systems(mixed: &Counter) -> Option<Layout> {
    mixed.most_common().filter(|layout| mixed.count(layout) > 1)
}

/// The layout most systems share. Systems and neighbor systems which mix single and grand staffs decide, if a layout
/// of them occurs at least twice, as they show how a system is built. Otherwise the layout which repairs the most
/// staves decides, e.g. two single staffs as close as a grand staff whose brace was missed. Layouts of several grand
/// staffs need to be detected twice, as a crease can connect them.
fn common_layout(staffs: &[MultiStaff], mixed: &Counter) -> Result<Option<Layout>, Error> {
    let shown = shown_by_mixed_systems(mixed);
    if shown.is_some() {
        return Ok(shown);
    }
    let mut counts = Counter::default();
    staffs.iter().for_each(|row| counts.add(layout(row)));
    let candidates: BTreeSet<&Layout> = counts.0.keys().chain(mixed.0.keys()).collect();
    let mut best: Option<((f64, usize), &Layout)> = None;
    for candidate in candidates {
        let count = counts.count(candidate);
        if candidate.len() > 1 && !candidate.contains(&false) && count < 2 {
            continue;
        }
        let score = (repair_score(staffs, candidate)?, count);
        if best.is_none_or(|(highest, _)| score.partial_cmp(&highest) == Some(Ordering::Greater)) {
            best = Some((score, candidate));
        }
    }
    Ok(best.map(|(_, layout)| layout.clone()))
}

/// On a page of grand staffs, a single staff below the last system is most likely a falsely detected staff. Drops it
/// if it is the only single staff.
fn drop_single_staff_at_end(mut staffs: Vec<MultiStaff>, wanted: &Layout) -> Vec<MultiStaff> {
    let is_single = |row: &MultiStaff| layout(row) == [false];
    let singles = staffs.iter().filter(|row| is_single(row)).count();
    if !wanted.contains(&false) && singles == 1 && staffs.last().is_some_and(is_single) && staffs.len() >= 3 {
        staffs.pop();
    }
    staffs
}

/// Finds the shortest repeating layout of single and grand staffs, e.g. a voice and a piano. Up to one period of other
/// staffs is allowed at each edge of the page. Returns (period, front trim, back trim) with the least trim, then the
/// shortest period, or None if the layout doesn't repeat at least twice.
fn find_periodic_core(layout: &[bool]) -> Option<(usize, usize, usize)> {
    let count = layout.len();
    let mut best: Option<(usize, usize, usize)> = None;
    for period in 1..=count / 2 {
        for front_trim in 0..=period {
            for back_trim in 0..=period {
                let core = layout.get(front_trim..count - back_trim).unwrap_or_default();
                let mut rows = core.chunks(period);
                if core.len() < 2 * period || core.len() % period != 0 || !rows.all(|row| *row == core[..period]) {
                    continue;
                }
                if best.is_none_or(|(p, front, back)| (front_trim + back_trim, period) < (front + back, p)) {
                    best = Some((period, front_trim, back_trim));
                }
            }
        }
    }
    best
}

/// Groups the staffs by a repeating pattern of single and grand staffs. Staffs at the edges which break the pattern
/// stay systems of their own, but only if nothing was grouped before. None if there is no such pattern.
fn regroup_by_pattern(staffs: &[MultiStaff]) -> Option<Vec<MultiStaff>> {
    let flat_staffs = flatten_staffs(staffs);
    let flat_layout: Layout = flat_staffs.iter().map(|s| s.is_grandstaff).collect();
    let (period, front_trim, back_trim) = find_periodic_core(&flat_layout)?;
    let end = flat_staffs.len() - back_trim;
    let pattern = &flat_layout[front_trim..front_trim + period];
    let mixes_single_and_grandstaffs = pattern.contains(&true) && pattern.contains(&false);
    let trimmed = front_trim > 0 || back_trim > 0;
    let nothing_grouped = staffs.iter().all(|row| row.staffs.len() == 1);
    if !mixes_single_and_grandstaffs || (trimmed && !nothing_grouped) {
        return None;
    }
    let edge = |staffs: &[Arc<Staff>]| staffs.chunks(1).map(system).collect::<Vec<_>>();
    let mut result = edge(&flat_staffs[..front_trim]);
    result.extend(flat_staffs[front_trim..end].chunks(period).map(system));
    result.extend(edge(&flat_staffs[end..]));
    Some(result)
}

/// Merges or splits grand staffs so that the row has the layout. None if a grand staff can't be split or two staffs
/// can't be merged.
fn convert_to_layout(row: &MultiStaff, wanted: &Layout) -> Result<Option<MultiStaff>, Error> {
    if layout(row) == *wanted {
        return Ok(Some(row.clone()));
    }
    let mut single_staffs = Vec::new();
    for staff in &row.staffs {
        if !staff.is_grandstaff {
            single_staffs.push(staff.clone());
        } else if let Some((upper, lower)) = staff.split() {
            single_staffs.extend([Arc::new(upper), Arc::new(lower)]);
        } else {
            return Ok(None);
        }
    }
    let mut remaining = single_staffs.into_iter();
    let mut staffs = Vec::new();
    for &is_grandstaff in wanted {
        let Some(mut staff) = remaining.next() else { return Ok(None) };
        if is_grandstaff {
            let Some(lower) = remaining.next() else { return Ok(None) };
            if vertical_gap(&staff, &lower).is_none() {
                return Ok(None);
            }
            staff = Arc::new(staff.merge(&lower)?);
        }
        staffs.push(staff);
    }
    Ok(Some(MultiStaff::new(staffs, row.connections.clone(), row.certain)))
}

/// If every system has the same number of staffs, but in some systems a brace was missed or wrongly found, converts
/// them to the most common layout.
fn unify_grand_staffs(staffs: Vec<MultiStaff>) -> Result<Vec<MultiStaff>, Error> {
    let staves = |row: &MultiStaff| row.staffs.iter().map(|s| 1 + s.is_grandstaff as usize).sum::<usize>();
    if staffs.windows(2).any(|pair| staves(&pair[0]) != staves(&pair[1])) {
        return Ok(staffs);
    }
    let mut layouts = Counter::default();
    staffs.iter().for_each(|row| layouts.add(layout(row)));
    let Some(wanted) = layouts.most_common() else { return Ok(staffs) };
    let converted: Option<Vec<MultiStaff>> =
        staffs.iter().map(|row| convert_to_layout(row, &wanted)).collect::<Result<_, _>>()?;
    Ok(converted.unwrap_or(staffs))
}

/// Repairs the grouping of staffs into systems towards the layout most systems share. Systems with another layout are
/// kept, as the layout can change on a page.
pub fn repair_systems(staffs: Vec<MultiStaff>) -> Result<Vec<MultiStaff>, Error> {
    let staffs = unify_grand_staffs(staffs)?;
    if is_uniform(&staffs) && staffs[0].staffs.len() > 1 {
        return Ok(staffs);
    }
    let mixed = mixed_layouts(&staffs);
    let wanted = common_layout(&staffs, &mixed)?;
    let repaired = match &wanted {
        None => staffs.clone(),
        // Single staffs only pair up by a guess if systems show how the page is built.
        Some(wanted) => {
            let guess_lone_staffs = shown_by_mixed_systems(&mixed).as_ref() == Some(wanted);
            repair_towards(&staffs, wanted, false, guess_lone_staffs)?
        }
    };
    if !is_uniform(&repaired) && !staffs.iter().any(|row| row.certain) {
        // Nothing grouped, or e.g. a crease connected staffs of different systems.
        if let Some(regrouped) = regroup_by_pattern(&staffs) {
            return Ok(regrouped);
        }
    }
    Ok(match wanted {
        None => repaired,
        Some(wanted) => drop_single_staff_at_end(repaired, &wanted),
    })
}

/// Those tests of homr's tests/test_staff_parsing.py which look at a single step. tests/homr_tests.rs has the others.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StaffPoint;

    fn staff_at(x: f64, number: usize) -> Staff {
        let lines = (0..5).map(|line| (100 * number + 10 * line) as f64).collect();
        Staff::new(vec![StaffPoint::new(x, lines, 0.0).unwrap()]).unwrap()
    }

    fn staff(number: usize, is_grandstaff: bool) -> Staff {
        Staff { is_grandstaff, ..staff_at(0.0, number) }
    }

    fn system(staffs: impl IntoIterator<Item = Staff>) -> MultiStaff {
        MultiStaff::new(staffs.into_iter().map(Arc::new).collect(), Vec::new(), false)
    }

    fn assert_stays(page: Vec<MultiStaff>) {
        let after = unify_grand_staffs(page.clone()).unwrap();
        assert_eq!(after.len(), page.len());
        for (a, b) in after.iter().zip(&page) {
            assert!(a.staffs.len() == b.staffs.len() && a.staffs.iter().zip(&b.staffs).all(|(a, b)| Arc::ptr_eq(a, b)));
        }
    }

    #[test]
    fn staffs_that_do_not_overlap_are_no_grand_staff() {
        let voice_and_piano = || system([staff(0, false), staff(1, true)]);
        let odd = system([staff(4, false), staff(5, false), staff_at(500.0, 6)]);
        assert_stays(vec![voice_and_piano(), voice_and_piano(), odd]);
    }

    #[test]
    fn a_page_without_a_most_common_layout_stays() {
        let grand = staff(0, false).merge(&staff(1, false)).unwrap();
        assert_stays(vec![system([grand]), system([staff(2, false), staff(3, false)])]);
    }

    #[test]
    fn a_grand_staff_without_the_lines_of_two_is_not_split() {
        let mut page: Vec<_> = (0..3).map(|i| system([staff(2 * i, false), staff(2 * i + 1, false)])).collect();
        page.push(system([staff(6, true)]));
        assert_stays(page);
    }

    #[test]
    fn a_mix_of_single_and_grand_staffs_is_preferred() {
        let grand = [false, true, false, true, false, false, false, true];
        let page: Vec<_> = grand.into_iter().enumerate().map(|(i, is_grand)| system([staff(i, is_grand)])).collect();
        assert_eq!(common_layout(&page, &mixed_layouts(&page)).unwrap(), Some(vec![false, true]));
    }
}
