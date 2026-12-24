//! homr/number_recognition.py: reads the numbers of time signatures and of multi-measure rests. The transformer reads
//! only the beat type of a time signature and can't count the measures of a multi-measure rest. A small network reads
//! a crop of the staff around the symbol: the numerator and the denominator of a time signature, and the number above
//! a multi-measure rest.
use crate::constants::NUMBER_OF_LINES_ON_A_STAFF;
use crate::fraction::Fraction;
use crate::model::{Staff, SymbolOnStaff};
use crate::numpy::{mean, median};
use crate::staff_relations::softmax_rows;
use crate::transformer::vocabulary::{EncodedSymbol, Token, NONOTE};
use crate::{Error, Network, Networks, Tensor};
use homr_cv::{bgr_to_gray, close_with, otsu_threshold, threshold_binary_inv, warp_affine, Image, Kernel};
use std::collections::BTreeSet;

/// The crop in staff units: CROP_HALF_WIDTH left and right of the symbol, CROP_ABOVE above the top line and CROP_BELOW
/// below the bottom line, at CROP_PX pixels per unit.
const CROP_PX: usize = 8;
const CROP_HALF_WIDTH: usize = 3;
const CROP_ABOVE: usize = 5;
const CROP_BELOW: usize = 1;
const CROP_WIDTH: usize = 2 * CROP_HALF_WIDTH * CROP_PX;
const CROP_HEIGHT: usize = (CROP_ABOVE + 4 + CROP_BELOW) * CROP_PX;

/// The network's answers: numbers as digit slots, right aligned, class 0 is an empty slot.
const NUMERATOR_DIGITS: usize = 2;
const COUNT_DIGITS: usize = 3;
const DIGIT_CLASSES: usize = 11;
/// 0: no time signature.
const DENOMINATORS: [u32; 7] = [0, 1, 2, 4, 8, 16, 32];
const READ_DENOMINATORS: [u32; 4] = [2, 4, 8, 16];
/// Probability from which on a reading is used.
const MIN_PROBABILITY: f64 = 0.6;

/// From left to right.
type Range = (f64, f64);

struct StaffLines {
    top: f64,
    unit: f64,
}

/// The five lines of the staff closest to the vertical center of the staff image.
fn staff_lines(staff: &Staff, height: usize) -> Result<StaffLines, Error> {
    // The most common number of lines; of 5 and 10 Python's set gives 10 first, which then wins a tie.
    let count_of = |length: usize| staff.grid.iter().filter(|p| p.y.len() == length).count();
    let length = staff.grid.iter().map(|p| p.y.len()).max_by_key(|&length| (count_of(length), length)).unwrap_or(0);
    let ys: Vec<f64> = (0..length)
        .map(|line| {
            let line: Vec<f64> = staff.grid.iter().filter(|p| p.y.len() == length).map(|p| p.y[line]).collect();
            median(&line)
        })
        .collect();
    let distance = |lines: &[f64]| (mean(lines) - height as f64 / 2.0).abs();
    let closest = ys
        .chunks_exact(NUMBER_OF_LINES_ON_A_STAFF)
        .reduce(|best, lines| if distance(lines) < distance(best) { lines } else { best })
        .ok_or_else(|| Error::Unreadable("A staff has no lines".into()))?;
    let distances: Vec<f64> = closest.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let unit = median(&distances);
    if unit == 0.0 {
        return Err(Error::Unreadable("The lines of a staff lie on each other".into()));
    }
    Ok(StaffLines { top: closest[0], unit })
}

/// The network's input around x, white outside of the image.
fn crop_at(gray: &Image, x: f64, lines: &StaffLines) -> Image {
    let scale = CROP_PX as f64 / lines.unit;
    let left = CROP_WIDTH as f64 / 2.0 - x * scale;
    let top = (CROP_ABOVE * CROP_PX) as f64 - lines.top * scale;
    let matrix = [scale, 0.0, left, 0.0, scale, top].map(|v| v as f32 as f64);
    warp_affine(gray, &matrix, CROP_WIDTH, CROP_HEIGHT, 255)
}

/// The class with the highest probability, the first of equal ones, and the probability.
fn best_class(probabilities: &[f32]) -> (usize, f32) {
    let better = |best: (usize, f32), new: (usize, f32)| if new.1 > best.1 { new } else { best };
    probabilities.iter().copied().enumerate().reduce(better).unwrap_or((0, 0.0))
}

/// The number of right aligned digit slots and its probability. None if there is no number or the slots don't form
/// one.
fn decode_digits(slots: &[Vec<f32>]) -> (Option<u32>, f64) {
    let best: Vec<(usize, f32)> = slots.iter().map(|slot| best_class(slot)).collect();
    let probability = best.iter().map(|(_, p)| p).product::<f32>() as f64;
    let digits: Vec<usize> = best.iter().map(|(class, _)| *class).skip_while(|&class| class == 0).collect();
    // Digits must follow each other without empty slots and the first must not be a 0.
    if digits.is_empty() || digits.contains(&0) || digits[0] == 1 {
        return (None, probability);
    }
    (Some(digits.iter().fold(0, |number, &class| 10 * number + class as u32 - 1)), probability)
}

struct Reading {
    numerator: Option<u32>,
    denominator: u32,
    count: Option<u32>,
    probability_time_signature: f64,
    probability_count: f64,
}

/// Runs the network on the crops.
async fn read(networks: &impl Networks, crops: Vec<Image>) -> Result<Vec<Reading>, Error> {
    if crops.is_empty() {
        return Ok(Vec::new());
    }
    let count = crops.len();
    let data = crops.iter().flat_map(|crop| crop.data.iter().map(|&v| v as f32 / 255.0)).collect();
    let batch = Tensor { dims: vec![count, 1, CROP_HEIGHT, CROP_WIDTH], data };
    let outputs = networks.run(Network::Numbers, vec![("crops", batch)]).await?;
    let numerators = softmax_rows(outputs.first(), &[count, NUMERATOR_DIGITS, DIGIT_CLASSES])?;
    let denominators = softmax_rows(outputs.get(1), &[count, DENOMINATORS.len()])?;
    let counts = softmax_rows(outputs.get(2), &[count, COUNT_DIGITS, DIGIT_CLASSES])?;
    type Row = Vec<f32>;
    let slots = numerators.chunks_exact(NUMERATOR_DIGITS).zip(&denominators).zip(counts.chunks_exact(COUNT_DIGITS));
    let reading = |((numerator, denominator), count): ((&[Row], &Row), &[Row])| {
        let (numerator, p_numerator) = decode_digits(numerator);
        let (denominator, p_denominator) = best_class(denominator);
        let (count, probability_count) = decode_digits(count);
        Reading {
            numerator,
            denominator: DENOMINATORS[denominator],
            count,
            probability_time_signature: p_numerator * p_denominator as f64,
            probability_count,
        }
    };
    Ok(slots.map(reading).collect())
}

fn is_barline(symbol: &EncodedSymbol) -> bool {
    matches!(
        &*symbol.rhythm,
        "barline" | "doublebarline" | "bolddoublebarline" | "repeatStart" | "repeatEnd" | "repeatEndStart"
    )
}

/// Notes and rests except grace notes.
fn is_timed(symbol: &EncodedSymbol) -> bool {
    let rhythm = &symbol.rhythm;
    (rhythm.starts_with("note") || rhythm.starts_with("rest")) && !rhythm.contains('G')
}

/// Indices of the symbols per measure, symbols before the first note or rest excluded.
fn measures_of(symbols: &[EncodedSymbol]) -> Vec<Vec<usize>> {
    let has_timed = |measure: &Vec<usize>| measure.iter().any(|&i| is_timed(&symbols[i]));
    let mut measures = Vec::new();
    let mut current = Vec::new();
    for (i, symbol) in symbols.iter().enumerate() {
        if !is_barline(symbol) {
            current.push(i);
        } else if has_timed(&current) {
            measures.push(std::mem::take(&mut current));
        }
    }
    measures.push(current);
    measures.retain(has_timed);
    measures
}

fn symbol_x(symbol: &EncodedSymbol) -> Option<f64> {
    symbol.coordinates.map(|c| c.point().0).filter(|x| !x.is_nan())
}

/// The first and last x at which most staff lines have ink.
fn staff_extent(gray: &Image, lines: &StaffLines) -> Result<Range, Error> {
    let ink = threshold_binary_inv(gray, otsu_threshold(gray), 1);
    let mut inked = vec![0u8; gray.width];
    for i in 0..5 {
        let y = (lines.top + i as f64 * lines.unit).round_ties_even();
        // As in Python, rows above the image count from its end.
        let y = if y < 0.0 { y + gray.height as f64 } else { y };
        if !(0.0..gray.height as f64).contains(&y) {
            return Err(Error::Unreadable("A staff lies outside of its image".into()));
        }
        inked.iter_mut().zip(ink.row(y as usize)).for_each(|(count, v)| *count += v);
    }
    let has_lines = inked.iter().map(|&count| (count >= 3) as u8).collect();
    // Ignore short gaps, e.g. where a symbol makes the image lighter.
    let kernel = Kernel::rect(lines.unit.round_ties_even().max(1.0) as usize, 1);
    let has_lines = close_with(&Image::new(gray.width, 1, 1, has_lines), &kernel, 1).data;
    let first = has_lines.iter().position(|&v| v != 0);
    let last = has_lines.iter().rposition(|&v| v != 0);
    Ok(match (first, last) {
        (Some(first), Some(last)) => (first as f64, last as f64),
        _ => (0.0, gray.width as f64),
    })
}

/// The x ranges between bar lines.
fn intervals_between(bar_lines: &[f64], lines: &StaffLines, (start, end): Range) -> Vec<Range> {
    // The first bar line may be the line at the start of the system.
    let inside = |&b: &f64| start + 4.0 * lines.unit < b && b < end - 2.0 * lines.unit;
    let mut bounds = vec![start];
    bounds.extend(bar_lines.iter().copied().filter(inside));
    bounds.push(end);
    bounds.windows(2).map(|w| (w[0], w[1])).filter(|(a, b)| b - a > 2.0 * lines.unit).collect()
}

/// The x range of a measure, by its number or else by the position of its rest.
fn measure_bounds(number: usize, x: Option<f64>, intervals: &[Range], matches_measures: bool) -> Option<Range> {
    if matches_measures {
        return Some(intervals[number]);
    }
    let x = x?;
    intervals.iter().copied().find(|&(a, b)| a <= x && x <= b)
}

fn is_multirest(symbol: &EncodedSymbol) -> bool {
    symbol.rhythm.starts_with("rest_") && symbol.rhythm.ends_with('m')
}

/// The length of a note or rest, which the symbol keeps even when it becomes a multi-measure rest.
fn length_of(symbol: &mut EncodedSymbol) -> Fraction {
    symbol.remember_duration();
    symbol.duration().fraction
}

/// The index of the longest rest if the measure has only rests and that rest fills it. The transformer often reads
/// the bar of a multirest as several rests.
fn full_measure_rest(
    symbols: &mut [EncodedSymbol],
    measure: &[usize],
    typical_length: Option<Fraction>,
) -> Option<usize> {
    let timed: Vec<usize> = measure.iter().copied().filter(|&i| is_timed(&symbols[i])).collect();
    if !timed.iter().all(|&i| symbols[i].rhythm.starts_with("rest")) {
        return None;
    }
    if let Some(multirest) = timed.iter().copied().find(|&i| is_multirest(&symbols[i])) {
        return Some(multirest);
    }
    let lengths = timed.into_iter().map(|i| (i, length_of(&mut symbols[i])));
    let (longest, length) = lengths.reduce(|best, new| if new.1 > best.1 { new } else { best })?;
    // Excludes e.g. a short rest before a repeat sign which splits a measure.
    (length >= Fraction::new(1, 2) || typical_length.is_some_and(|typical| length >= typical)).then_some(longest)
}

/// The start of a measure after its clef, key and time signature.
fn content_start(symbols: &[EncodedSymbol], measure: &[usize], start: f64, lines: &StaffLines) -> f64 {
    let is_heading = |rhythm: &str| ["clef", "keySignature", "timeSignature"].iter().any(|h| rhythm.starts_with(h));
    let headings = measure.iter().filter(|&&i| is_heading(&symbols[i].rhythm)).filter_map(|&i| symbol_x(&symbols[i]));
    headings.filter(|&x| x > start).reduce(f64::max).map_or(start, |x| x + 1.5 * lines.unit)
}

fn starts_with_barline(symbols: &[EncodedSymbol]) -> bool {
    symbols.iter().find(|s| is_timed(s) || is_barline(s)).is_some_and(is_barline)
}

/// A rest which fills its measure.
struct Rest {
    index: usize,
    /// The other rests and chord signs of the measure.
    others: Vec<usize>,
    bounds: Option<Range>,
}

/// Adds the numerator to time signatures, e.g. timeSignature/4 becomes timeSignature3/4, and turns a rest with a number
/// above it into a multi-measure rest, e.g. rest_14m. The staff and its bar lines must be in the coordinates of the
/// staff image. Rests of a grand staff aren't read, the time signature is the same in both staffs.
pub async fn read_numbers(
    networks: &impl Networks,
    image: &Image,
    mut symbols: Vec<EncodedSymbol>,
    staff: &Staff,
) -> Result<Vec<EncodedSymbol>, Error> {
    let gray = if image.channels == 3 { &bgr_to_gray(image) } else { image };
    let lines = staff_lines(staff, gray.height)?;
    let has_beat_type = |symbol: &EncodedSymbol| symbol.rhythm.starts_with("timeSignature/");
    let time_signatures: Vec<(usize, f64)> = symbols
        .iter()
        .enumerate()
        .filter_map(|(i, symbol)| Some((i, symbol_x(symbol).filter(|_| has_beat_type(symbol))?)))
        .collect();
    let crops = time_signatures.iter().map(|&(_, x)| crop_at(gray, x, &lines)).collect();
    for ((i, _), reading) in time_signatures.iter().zip(read(networks, crops).await?) {
        // Both numbers must be read, they win over the transformer's beat type.
        let Some(numerator) = reading.numerator else { continue };
        let denominator = reading.denominator;
        if READ_DENOMINATORS.contains(&denominator) && reading.probability_time_signature >= MIN_PROBABILITY {
            symbols[*i].rhythm = format!("timeSignature{numerator}/{denominator}").into();
        }
    }
    if staff.is_grandstaff {
        return Ok(symbols);
    }

    let measures = measures_of(&symbols);
    let mut bar_lines: Vec<f64> = staff
        .symbols
        .iter()
        .filter_map(|symbol| match symbol {
            SymbolOnStaff::BarLine(bar_line) => Some(bar_line.center.0),
            _ => None,
        })
        .collect();
    bar_lines.sort_by(f64::total_cmp);
    let mut intervals = intervals_between(&bar_lines, &lines, staff_extent(gray, &lines)?);
    if starts_with_barline(&symbols) && !intervals.is_empty() {
        // The range before a bar line after the clef, e.g. a repeat, holds no measure.
        intervals.remove(0);
    }
    let matches_measures = intervals.len() == measures.len();

    let mut lengths = Vec::new();
    for measure in &measures {
        let timed: Vec<usize> = measure.iter().copied().filter(|&i| is_timed(&symbols[i])).collect();
        if timed.len() > 1 {
            lengths.push(timed.into_iter().map(|i| length_of(&mut symbols[i])).sum::<Fraction>());
        }
    }
    lengths.sort();
    let typical_length = lengths.get(lengths.len() / 2).copied();

    let mut rests = Vec::new();
    for (number, measure) in measures.iter().enumerate() {
        let Some(index) = full_measure_rest(&mut symbols, measure, typical_length) else { continue };
        let bounds = measure_bounds(number, symbol_x(&symbols[index]), &intervals, matches_measures)
            .map(|(start, end)| (content_start(&symbols, measure, start, &lines), end));
        let is_part =
            |&i: &usize| i != index && ["rest", "chord"].iter().any(|kind| symbols[i].rhythm.starts_with(kind));
        rests.push(Rest { index, others: measure.iter().copied().filter(is_part).collect(), bounds });
    }
    // The attention of rests in a row is imprecise. If two point to the same measure neither is reliable, else both
    // would get its number.
    let is_readable = |rest: &Rest| {
        let same = rests.iter().filter(|other| other.bounds == rest.bounds).count();
        rest.bounds.filter(|_| matches_measures || same == 1)
    };
    let readable: Vec<Option<Range>> = rests.iter().map(is_readable).collect();
    // The number of a multirest is centered over the measure.
    let crops = readable.iter().flatten().map(|(start, end)| crop_at(gray, (start + end) / 2.0, &lines)).collect();
    let mut readings = read(networks, crops).await?.into_iter();
    let mut dropped: BTreeSet<usize> = BTreeSet::new();
    for (rest, readable) in rests.iter().zip(readable) {
        let reading = readable.and_then(|_| readings.next());
        let number = reading.filter(|r| r.probability_count >= MIN_PROBABILITY).and_then(|r| r.count);
        let symbol = &mut symbols[rest.index];
        let number = match number {
            Some(number) => number,
            // The transformer only tells that it's a multirest, not for how many measures.
            None if is_multirest(symbol) => 1,
            None => continue,
        };
        // The other rests of the measure were misread parts of the multirest.
        dropped.extend(&rest.others);
        if number == 1 {
            symbol.rhythm = "measureRest".into();
            for token in [&mut symbol.pitch, &mut symbol.lift, &mut symbol.articulation, &mut symbol.slur] {
                *token = Token::Borrowed(NONOTE);
            }
        } else {
            symbol.rhythm = format!("rest_{number}m").into();
        }
    }
    let kept = symbols.into_iter().enumerate().filter(|(i, _)| !dropped.contains(i));
    Ok(kept.map(|(_, symbol)| symbol).collect())
}

/// homr's tests/test_number_recognition.py. tests/homr_tests.rs has those which read a whole staff.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StaffPoint;

    /// A staff with lines 12 pixels apart, or two below each other, by their top lines.
    fn staff(tops: &[usize]) -> Staff {
        let lines: Vec<f64> = tops.iter().flat_map(|top| (0..5).map(move |i| (top + 12 * i) as f64)).collect();
        let points = (40..961).step_by(10).map(|x| StaffPoint::new(x as f64, lines.clone(), 0.0).unwrap());
        Staff::new(points.collect()).unwrap()
    }

    fn picture() -> Image {
        let mut picture = Image::filled(1000, 256, 1, 255);
        (0..5).for_each(|i| picture.data[(100 + 12 * i) * 1000 + 40..][..921].fill(0));
        picture
    }

    fn symbols(rhythms: &'static str) -> Vec<EncodedSymbol> {
        rhythms.split(' ').map(EncodedSymbol::new).collect()
    }

    #[test]
    fn the_staff_in_the_middle_counts() {
        for tops in [&[100][..], &[20, 100]] {
            let lines = staff_lines(&staff(tops), 256).unwrap();
            assert_eq!((lines.top, lines.unit), (100.0, 12.0));
        }
    }

    #[test]
    fn measures_are_between_bar_lines() {
        let lines = staff_lines(&staff(&[100]), 256).unwrap();
        let extent = staff_extent(&picture(), &lines).unwrap();
        let intervals = intervals_between(&[300.0, 600.0, 959.0], &lines, extent);
        let starts: Vec<f64> = intervals.iter().map(|(start, _)| (start / 10.0).round()).collect();
        assert_eq!(starts, [4.0, 30.0, 60.0]);
    }

    #[test]
    fn a_bar_line_before_the_first_note_starts_no_measure() {
        let symbols = symbols("clef_G2 repeatStart rest_2 barline note_4 note_4 barline rest_2");
        assert_eq!(measures_of(&symbols), [vec![0, 2], vec![4, 5], vec![7]]);
    }

    fn full_rests(rhythms: &'static str) -> Vec<Option<usize>> {
        let mut symbols = symbols(rhythms);
        let measures = measures_of(&symbols);
        measures.iter().map(|measure| full_measure_rest(&mut symbols, measure, None)).collect()
    }

    #[test]
    fn a_long_rest_alone_fills_its_measure() {
        assert_eq!(full_rests("rest_2 barline rest_8 barline note_4 chord note_4"), [Some(0), None, None]);
        // The bar of a rest of several measures is often read as several rests.
        assert_eq!(full_rests("rest_8 chord rest_2 barline rest_2 note_4"), [Some(2), None]);
    }

    #[test]
    fn digits_are_right_aligned_without_gaps() {
        let number = |classes: &[usize]| {
            let slot = |&class: &usize| (0..DIGIT_CLASSES).map(|i| (i == class) as u8 as f32).collect();
            decode_digits(&classes.iter().map(slot).collect::<Vec<_>>()).0
        };
        assert_eq!(number(&[0, 4]), Some(3));
        assert_eq!(number(&[2, 3]), Some(12));
        assert_eq!(number(&[0, 2, 1]), Some(10));
        assert_eq!(number(&[0, 0]), None);
        assert_eq!(number(&[2, 0, 3]), None, "a gap");
        assert_eq!(number(&[1, 4]), None, "a zero at the start");
    }

    #[test]
    fn the_staff_is_always_at_the_same_place_of_a_crop() {
        let lines = staff_lines(&staff(&[100]), 256).unwrap();
        let crop = crop_at(&picture(), 500.0, &lines);
        assert_eq!((crop.width, crop.height), (CROP_WIDTH, CROP_HEIGHT));
        let is_line = |y: &usize| crop.row(*y).iter().filter(|&&v| v < 128).count() * 10 > 9 * CROP_WIDTH;
        let rows: Vec<usize> = (0..CROP_HEIGHT).filter(is_line).collect();
        assert_eq!((rows[0], rows[rows.len() - 1]), (40, 72));
    }
}
