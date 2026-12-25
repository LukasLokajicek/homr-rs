//! homr/staff_parsing.py and homr/staff_parsing_tromr.py: cuts each staff out of the page, straightens it, reads it with
//! the transformer and joins the readings into voices. Left out: pictures for debugging and the choice of one system.
use crate::constants::black_spot_removal_threshold;
use crate::image_utils::{crop_image_and_return_new_top, crop_rect};
use crate::model::{MultiStaff, Staff};
use crate::number_recognition::read_numbers;
use crate::point_mapping::{chain, undo_crop, undo_resize, PointF, PointMapping};
use crate::staff_dewarping::dewarp_staff_image;
use crate::staff_regions::StaffRegions;
use crate::system_repair::layout;
use crate::transformer::configs::{MAX_HEIGHT, MAX_WIDTH};
use crate::transformer::staff2score::predict;
use crate::transformer::vocabulary::{is_upper_or_has_no_position, remove_duplicated_symbols, EncodedSymbol, Token};
use crate::triplet_restoration::restore_unmarked_triplets;
use crate::{Error, Networks};
use homr_cv::{
    bounding_rect, find_contours, resize_linear, resize_linear_part, threshold_binary_inv, Image, Retrieval,
};
use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;

/// The largest width and height for the transformer that keep the proportions of an image, which must not be empty.
fn canvas_size(width: i64, height: i64) -> (usize, usize) {
    let (width, height) = (width as f64, height as f64);
    if height / width > MAX_HEIGHT as f64 / MAX_WIDTH as f64 {
        ((width / height * MAX_HEIGHT as f64) as usize, MAX_HEIGHT)
    } else {
        (MAX_WIDTH, (height / width * MAX_WIDTH as f64) as usize)
    }
}

fn canvas_y_offset(resized_height: usize) -> usize {
    (MAX_HEIGHT - resized_height) / 2
}

/// Resizes an image and puts it on the left of the transformer's white canvas, halfway down.
fn center_image_on_canvas(image: &Image, (width, height): (usize, usize)) -> Image {
    let resized = resize_linear(image, width, height);
    let mut canvas = Image::filled(MAX_WIDTH, MAX_HEIGHT, 1, 255);
    for y in 0..height {
        canvas.row_mut(canvas_y_offset(height) + y)[..width].copy_from_slice(resized.row(y));
    }
    canvas
}

/// Paints large dark areas at the edges white, such as the shadow in the fold of a book.
fn remove_black_contours_at_edges_of_image(gray: &mut Image, unit_size: f64) {
    let dark = threshold_binary_inv(gray, 97, 255);
    let threshold = black_spot_removal_threshold(unit_size);
    for contour in find_contours(&dark, Retrieval::Tree) {
        let r = bounding_rect(&contour);
        if (r.width as f64) < threshold || (r.height as f64) < threshold {
            continue;
        }
        let (right, bottom) = (r.x + r.width, r.y + r.height);
        if r.x != 0 && r.y != 0 && right != gray.width as i32 && bottom != gray.height as i32 {
            continue;
        }
        let area = dark.crop(r).data;
        let mean = area.iter().map(|&v| v as f64).sum::<f64>() / area.len() as f64;
        if mean < 127.0 {
            continue;
        }
        for y in r.y..bottom {
            gray.row_mut(y as usize)[r.x as usize..right as usize].fill(255);
        }
    }
}

/// The left, top, right and bottom of what the transformer sees of the page: the staff with its ledger lines, up to
/// the next staffs.
fn calculate_region(staff: &Staff, regions: &StaffRegions) -> [i64; 4] {
    let unit_size = staff.average_unit_size;
    let top = (staff.min_y - 4.0 * unit_size).max(regions.start_of_closest_staff_above(staff));
    let bottom = (staff.max_y + 4.0 * unit_size).min(regions.start_of_closest_staff_below(staff));
    [staff.min_x - 2.0 * unit_size, top, staff.max_x + 2.0 * unit_size, bottom].map(|v| v as i64)
}

/// A staff ready to be read.
pub struct StaffImage {
    /// The input of the transformer, gray.
    pub image: Image,
    /// The staff in the coordinates of that image.
    pub staff: Staff,
    /// From the coordinates of that image to those of the page.
    pub to_page: PointMapping<'static>,
}

/// Cuts a staff out of the gray page and straightens it. Fails when no pixels are left of it, as homr does.
pub fn prepare_staff_image(staff: &Staff, page: &Image, regions: &StaffRegions) -> Result<StaffImage, Error> {
    let empty = || Error::Unreadable("A staff has no area on the page".into());
    let region = calculate_region(staff, regions);
    let (region_width, region_height) = (region[2] - region[0], region[3] - region[1]);
    if region_width <= 0 || region_height <= 0 {
        return Err(empty());
    }
    let canvas = canvas_size(region_width, region_height);
    let scaling = canvas.1 as f64 / region_height as f64;
    let page_size = (page.width, page.height);
    let scaled_size = ((page.width as f64 * scaling) as usize, (page.height as f64 * scaling) as usize);
    if [canvas.0, canvas.1, scaled_size.0, scaled_size.1].contains(&0) {
        return Err(empty());
    }

    // homr resizes the whole page and then takes the part around the staff.
    let [left, top, right, bottom] = region.map(|v| (v as f64 * scaling).round_ties_even());
    let around = crop_rect(scaled_size, left - 10.0, top - 50.0, right + 10.0, bottom + 50.0);
    let image = resize_linear_part(page, scaled_size.0, scaled_size.1, around);
    let (x, y) = (around.x as f64, around.y as f64);
    let page_top_left = (x / scaling, y / scaling);
    let staff = staff.transform_coordinates(|p| ((p.0 - page_top_left.0) * scaling, (p.1 - page_top_left.1) * scaling));

    let dewarping = Rc::new(dewarp_staff_image(&image, &staff));
    let image = dewarping.dewarp(image);
    let (mut image, top_left) = crop_image_and_return_new_top(&image, left - x, top - y, right - x, bottom - y);
    if image.data.is_empty() {
        return Err(empty());
    }
    let top_left = (top_left.x as f64, top_left.y as f64);
    remove_black_contours_at_edges_of_image(&mut image, staff.average_unit_size);
    let size = (image.width, image.height);
    let image = center_image_on_canvas(&image, canvas);

    let y_offset = canvas_y_offset(canvas.1) as f64;
    let scale = (canvas.0 as f64 / size.0 as f64, canvas.1 as f64 / size.1 as f64);
    let staff = staff.transform_coordinates(|p| {
        let (x, y) = dewarping.dewarp_point(p);
        ((x - top_left.0) * scale.0, (y - top_left.1) * scale.1 + y_offset)
    });
    let to_page = chain(vec![
        Box::new(undo_crop(0.0, -y_offset)),
        Box::new(undo_resize(size, canvas)),
        Box::new(undo_crop(top_left.0, top_left.1)),
        Box::new(move |p| dewarping.undewarp_point(p)),
        Box::new(undo_crop(x, y)),
        Box::new(undo_resize(page_size, scaled_size)),
    ]);
    Ok(StaffImage { image, staff, to_page })
}

/// Where a symbol is on the transformer's input, if that is known.
fn symbol_center(symbol: &EncodedSymbol) -> Option<PointF> {
    let center = symbol.coordinates.filter(|_| !symbol.rhythm.starts_with("chord"))?.point();
    (!center.0.is_nan() && !center.1.is_nan()).then_some(center)
}

async fn parse_staff_image(
    staff: &Staff,
    page: &Image,
    regions: &StaffRegions,
    networks: &impl Networks,
    page_to_input_image: &impl Fn(PointF) -> PointF,
) -> Result<Vec<EncodedSymbol>, Error> {
    let prepared = prepare_staff_image(staff, page, regions)?;
    let mut symbols = predict(&prepared.image, networks).await?;
    if !staff.is_grandstaff {
        symbols.retain(|s| is_upper_or_has_no_position(&s.position));
    }
    let mut symbols = read_numbers(networks, &prepared.image, symbols, &prepared.staff).await?;
    for symbol in &mut symbols {
        if let Some(center) = symbol_center(symbol) {
            symbol.image_coordinates = Some(page_to_input_image((prepared.to_page)(center)));
        }
    }
    Ok(symbols)
}

/// Which staffs of a layout the staffs of a system are. None if that isn't unique, such as when a system shows only
/// the piano as the voice is hidden.
fn slots_in_layout(row: &[bool], layout: &[bool]) -> Option<Vec<usize>> {
    // There is one way to choose them if choosing each as early as possible is the same as choosing it as late as
    // possible.
    let mut slots = 0..layout.len();
    let first: Option<Vec<usize>> = row.iter().map(|kind| slots.find(|&slot| layout[slot] == *kind)).collect();
    let mut slots = (0..layout.len()).rev();
    let last: Option<Vec<usize>> = row.iter().rev().map(|kind| slots.find(|&slot| layout[slot] == *kind)).collect();
    first.filter(|first| last.is_some_and(|last| first.iter().eq(last.iter().rev())))
}

/// For every system the parts which its staffs belong to; the parts are the staffs of the largest system. None if a
/// system doesn't fit into it unambiguously.
fn assign_parts(staffs: &[MultiStaff]) -> Option<Vec<Vec<usize>>> {
    let layouts: Vec<Vec<bool>> = staffs.iter().map(layout).collect();
    let largest = layouts.iter().max_by_key(|l| l.len())?;
    if layouts.iter().any(|l| l.len() == largest.len() && l != largest) {
        return None;
    }
    layouts.iter().map(|row| slots_in_layout(row, largest)).collect()
}

/// The systems as they are read, and for each the parts of the piece that its staffs are. A system with fewer staffs
/// than others hides some. Where it's unclear which, every staff is read on its own.
pub fn assign_voices(staffs: &[MultiStaff]) -> (Vec<MultiStaff>, Vec<Vec<usize>>) {
    let sizes: HashSet<usize> = staffs.iter().map(|row| row.staffs.len()).collect();
    if sizes.len() <= 1 {
        return (staffs.to_vec(), staffs.iter().map(|row| (0..row.staffs.len()).collect()).collect());
    }
    match assign_parts(staffs) {
        Some(parts) => (staffs.to_vec(), parts),
        None => {
            let single: Vec<MultiStaff> = staffs.iter().flat_map(MultiStaff::break_apart).collect();
            let parts = vec![vec![0]; single.len()];
            (single, parts)
        }
    }
}

fn starts_with_any(rhythm: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| rhythm.starts_with(p))
}

/// The clefs, keys or time signatures (by prefix) before the first note or rest, with the chord tokens which join them.
fn leading_signs(symbols: &[EncodedSymbol], prefixes: &[&str]) -> Vec<EncodedSymbol> {
    let mut result: Vec<EncodedSymbol> = Vec::new();
    for symbol in symbols {
        if starts_with_any(&symbol.rhythm, &["note", "rest", "measureRest"]) || symbol.rhythm.contains("barline") {
            break;
        }
        if !starts_with_any(&symbol.rhythm, prefixes) {
            continue;
        }
        if result.last().is_some_and(|last| [last, symbol].iter().any(|s| s.rhythm.starts_with("clef"))) {
            result.push(EncodedSymbol::new("chord"));
        }
        result.push(symbol.clone());
    }
    result
}

/// Rests for a staff which is hidden in a system: one per measure of the symbols another staff of the system has, with
/// the same bar lines. It starts with the clefs of the hidden staff and the key and time signature of the shown one,
/// so the hidden part has them from its first measure on.
fn measure_rests_like(symbols: &[EncodedSymbol], is_grandstaff: bool, clefs: Vec<EncodedSymbol>) -> Vec<EncodedSymbol> {
    let positions: &[&'static str] = if is_grandstaff { &["upper", "lower"] } else { &["upper"] };
    let mut result = clefs;
    result.extend(leading_signs(symbols, &["keySignature", "timeSignature"]));
    let mut in_measure = false;
    for symbol in symbols {
        if starts_with_any(&symbol.rhythm, &["note", "rest"]) && !in_measure {
            for (i, &position) in positions.iter().enumerate() {
                if i > 0 {
                    result.push(EncodedSymbol::new("chord"));
                }
                let position = Token::Borrowed(position);
                result.push(EncodedSymbol { position, ..EncodedSymbol::new("measureRest") });
            }
            in_measure = true;
        } else if symbol.rhythm.contains("barline") || symbol.rhythm.contains("repeat") {
            result.push(EncodedSymbol::new(symbol.rhythm.clone()));
            in_measure = false;
        }
    }
    result
}

/// What was read, by system and part. Empty readings are left out.
pub type Readings = BTreeMap<(usize, usize), Vec<EncodedSymbol>>;

/// Joins the readings of each part over all systems. `layout` tells which parts are grand staffs.
pub fn join_voices(readings: &Readings, parts: &[Vec<usize>], layout: &[bool]) -> Vec<Vec<EncodedSymbol>> {
    let voice_of = |(voice, &is_grandstaff): (usize, &bool)| {
        let mut result = Vec::new();
        for (system, slots) in parts.iter().enumerate() {
            let shown = slots.iter().find_map(|&slot| readings.get(&(system, slot)));
            let symbols = match shown {
                Some(shown) if !slots.contains(&voice) => {
                    let first = readings.iter().find(|((_, part), _)| *part == voice);
                    let clefs = first.map(|(_, symbols)| leading_signs(symbols, &["clef"]));
                    measure_rests_like(shown, is_grandstaff, clefs.unwrap_or_default())
                }
                _ => match readings.get(&(system, voice)) {
                    Some(symbols) => symbols.clone(),
                    None => continue,
                },
            };
            result.extend(symbols);
            result.push(EncodedSymbol::new("newline"));
        }
        restore_unmarked_triplets(&remove_duplicated_symbols(&result, true))
    };
    layout.iter().enumerate().map(voice_of).collect()
}

/// The voice, system and place in the system of each staff, one voice after the other.
fn reading_order(parts: &[Vec<usize>], voices: usize) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    let place_of = |voice, system: usize| parts[system].iter().position(|&part| part == voice);
    (0..voices).flat_map(move |voice| {
        (0..parts.len()).filter_map(move |system| Some((voice, system, place_of(voice, system)?)))
    })
}

/// The staffs in the order `parse_staffs` reads them in.
pub(crate) fn staffs_in_reading_order(staffs: &[MultiStaff]) -> Vec<Staff> {
    let (staffs, parts) = assign_voices(staffs);
    let voices = staffs.iter().map(|row| row.staffs.len()).max().unwrap_or(0);
    reading_order(&parts, voices).map(|(_, system, place)| (*staffs[system].staffs[place]).clone()).collect()
}

/// Reads all staffs of a gray page: the symbols of each voice, where a grand staff is one voice.
///
/// `page_to_input_image` takes the coordinates of the page back to the picture as given, for `image_coordinates`.
pub async fn parse_staffs(
    staffs: &[MultiStaff],
    page: &Image,
    networks: &impl Networks,
    page_to_input_image: impl Fn(PointF) -> PointF,
) -> Result<Vec<Vec<EncodedSymbol>>, Error> {
    let (staffs, parts) = assign_voices(staffs);
    let number_of_voices = staffs.iter().map(|row| row.staffs.len()).max().ok_or(Error::NoStaffs)?;
    let largest = staffs.iter().find(|row| row.staffs.len() == number_of_voices).ok_or(Error::NoStaffs)?;
    let regions = StaffRegions::new(&staffs);
    let mut readings = Readings::new();
    for (voice, system, place) in reading_order(&parts, number_of_voices) {
        let staff = &staffs[system].staffs[place];
        let symbols = parse_staff_image(staff, page, &regions, networks, &page_to_input_image).await?;
        if !symbols.is_empty() {
            readings.insert((system, voice), symbols);
        }
    }
    Ok(join_voices(&readings, &parts, &layout(largest)))
}

/// homr's tests/test_staff_parsing.py.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StaffPoint;

    fn system(grand_staffs: &[bool]) -> MultiStaff {
        let staff = |(i, &is_grandstaff): (usize, &bool)| {
            let lines = (0..5).map(|line| (100 * i + 10 * line) as f64).collect();
            let mut staff = Staff::new(vec![StaffPoint::new(0.0, lines, 0.0).unwrap()]).unwrap();
            staff.is_grandstaff = is_grandstaff;
            staff.into()
        };
        MultiStaff::new(grand_staffs.iter().enumerate().map(staff).collect(), Vec::new(), false)
    }

    #[test]
    fn the_piano_alone_is_the_second_part() {
        let parts = assign_parts(&[system(&[false, true]), system(&[true])]);
        assert_eq!(parts, Some(vec![vec![0, 1], vec![1]]));
    }

    #[test]
    fn one_of_two_voices_could_be_either() {
        assert_eq!(assign_parts(&[system(&[false, false]), system(&[false])]), None);
    }

    fn rhythms(symbols: &[EncodedSymbol]) -> Vec<&str> {
        symbols.iter().map(|s| &*s.rhythm).collect()
    }

    #[test]
    fn a_hidden_staff_rests_in_every_measure() {
        let shown = ["clef_G2", "note_8", "note_8", "barline", "note_4", "repeatEnd"].map(EncodedSymbol::new);
        let hidden = measure_rests_like(&shown, true, Vec::new());
        let expected =
            ["measureRest", "chord", "measureRest", "barline", "measureRest", "chord", "measureRest", "repeatEnd"];
        assert_eq!(rhythms(&hidden), expected);
        assert_eq!(hidden[2].position, "lower");
    }

    #[test]
    fn a_hidden_staff_has_its_own_clef_and_the_key_and_time_of_the_shown_one() {
        let shown = ["clef_G2", "chord", "clef_F4", "keySignature_-1", "timeSignature/2", "note_4", "barline"];
        let hidden = measure_rests_like(&shown.map(EncodedSymbol::new), false, vec![EncodedSymbol::new("clef_G2")]);
        assert_eq!(rhythms(&hidden), ["clef_G2", "keySignature_-1", "timeSignature/2", "measureRest", "barline"]);
    }
}
