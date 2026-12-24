//! homr's own tests (tests/ in its repository, commit a48efea). First those whose input and answers
//! tools/make_homr_test_cases.py wrote down: the same answer meets whatever they expect. Then the others for public
//! functions, written in Rust. Those for inner functions are beside these, in `mod tests`.
mod common;
mod replay;
use common::image;
use homr_core::autocrop;
use homr_core::bounding_boxes::{AngledBoundingBox, BoundingEllipse, RotatedBoundingBox};
use homr_core::circle_of_fifths::strip_naturals;
use homr_core::model::{BarLine, InputPredictions, MultiStaff, Staff, StaffPoint, SymbolOnStaff};
use homr_core::music_xml_generator::{generate_xml, TimeSignature, XmlGeneratorArguments};
use homr_core::number_recognition::read_numbers;
use homr_core::point_mapping::{chain, undo_crop, undo_resize};
use homr_core::relieur::process_concat;
use homr_core::staff_detection::estimate_unit_size_from_clefs;
use homr_core::staff_regions::StaffRegions;
use homr_core::staff_relations::*;
use homr_core::system_repair::{layout, repair_systems};
use homr_core::transformer::vocabulary::{remove_duplicated_symbols, Coordinates, EncodedSymbol, Token};
use homr_core::triplet_restoration::restore_unmarked_triplets;
use homr_core::xml::parse;
use homr_core::{Image, Network, Tensor};
use homr_cv::RotatedRect;
use homr_testdata::{Record, Stage};
use replay::{ready, Replay};
use std::sync::{Arc, OnceLock};

/// Runs a check on what homr's tests gave a function. Each case has the name of the test, the input, and homr's
/// answer, which is missing where homr raises an error.
fn check(function: &str, count: usize, check: impl Fn(&str, Record, Record)) {
    static DATA: OnceLock<Stage> = OnceLock::new();
    let data = DATA.get_or_init(|| Stage::from_json(include_str!("data/homr_tests.json")));
    let cases = data.record(function).items();
    assert_eq!(cases.len(), count, "calls of {function}");
    for case in cases {
        let [name, given, answer] = case.items()[..] else { panic!("not a case") };
        check(name.str(), given, answer);
    }
}

fn symbol(r: Record) -> EncodedSymbol {
    let [tokens, place] = r.items()[..] else { panic!("not a symbol") };
    let [rhythm, pitch, lift, articulation, slur, position]: [Token; 6] =
        tokens.str().split(' ').map(|t| t.to_string().into()).collect::<Vec<_>>().try_into().unwrap();
    let image_coordinates = place.some().map(|p| p.pair());
    EncodedSymbol { pitch, lift, articulation, slur, position, image_coordinates, ..EncodedSymbol::new(rhythm) }
}

fn tokens(symbols: &[EncodedSymbol]) -> Vec<String> {
    symbols.iter().map(|s| s.to_string()).collect()
}

fn assert_tokens(actual: &[EncodedSymbol], expected: Record, test: &str) {
    assert_eq!(tokens(actual), tokens(&expected.list(symbol)), "{test}");
}

/// accidentals, beams, music_xml_generator, music_xml_parser, music_xml_round_trip and octave_shifts.
#[test]
fn music_xml() {
    check("generate_xml", 72, |test, given, answer| {
        let [args, voices, title, inherited] = given.items()[..] else { panic!("not the arguments") };
        let [large_page, metronome, tempo] = args.items()[..] else { panic!("not the arguments") };
        let number = |r: Record| r.some().map(|v| v.i32() as i64);
        let args =
            XmlGeneratorArguments { large_page: large_page.bool(), metronome: number(metronome), tempo: number(tempo) };
        let time = |t: Record| -> Option<TimeSignature> {
            t.some().map(|t| (t.items()[0].str().to_string(), t.items()[1].str().to_string()))
        };
        let inherited = inherited.some().map_or(Vec::new(), |r| r.list(time));
        let voices: Vec<Vec<EncodedSymbol>> = voices.list(|voice| voice.list(symbol));
        let xml = generate_xml(&args, &voices, title.str(), &inherited);
        match answer.some() {
            Some(expected) => assert_eq!(xml.unwrap().serialize(false), expected.str(), "{test}"),
            None => assert!(xml.is_err(), "{test}"),
        }
    });
}

#[test]
fn relieur() {
    check("process_concat", 3, |test, pages, answer| {
        let pages: Vec<_> = pages.list(|page| parse(page.str()).unwrap());
        assert_eq!(process_concat(&pages).unwrap().serialize(false), answer.str(), "{test}");
    });
}

/// triplet_restoration, and the ends of voices in staff_parsing.
#[test]
fn triplets() {
    check("restore_unmarked_triplets", 12, |test, given, answer| {
        assert_tokens(&restore_unmarked_triplets(&given.list(symbol)), answer, test);
    });
}

#[test]
fn vocabulary() {
    check("remove_duplicated_symbols", 7, |test, given, answer| {
        let [symbols, cleanup_tuplets] = given.items()[..] else { panic!("not the arguments") };
        assert_tokens(&remove_duplicated_symbols(&symbols.list(symbol), cleanup_tuplets.bool()), answer, test);
    });
    check("strip_naturals", 2, |test, given, answer| assert_tokens(&strip_naturals(&given.list(symbol)), answer, test));
}

/// The names of homr's tests say what each page shows.
#[test]
fn system_repair() {
    let system = |r: Record| {
        let [certain, staffs] = r.items()[..] else { panic!("not a system") };
        let staff = |r: Record| {
            let [grid, is_grandstaff] = r.items()[..] else { panic!("not a staff") };
            let point = |p: Record| StaffPoint::new(p.items()[0].f64(), p.items()[1].list(|y| y.f64()), 0.0).unwrap();
            let mut staff = Staff::new(grid.list(point)).unwrap();
            staff.is_grandstaff = is_grandstaff.bool();
            Arc::new(staff)
        };
        MultiStaff::new(staffs.list(staff), Vec::new(), certain.bool())
    };
    check("ensure_same_number_of_staffs", 25, |test, given, answer| {
        let actual = repair_systems(given.list(system)).unwrap();
        let expected = answer.list(system);
        assert_eq!(
            actual.iter().map(layout).collect::<Vec<_>>(),
            expected.iter().map(layout).collect::<Vec<_>>(),
            "{test}"
        );
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.certain, b.certain, "{test}");
            for (a, b) in a.staffs.iter().zip(&b.staffs) {
                common::assert_staff(a, b, 0.0, test);
            }
        }
    });
}

// autocrop

/// A page with lines like those of staffs, and what is around it. In BGR, as homr's.
fn paint(picture: &mut Image, (x, y, width, height): (usize, usize, usize, usize), color: impl Fn(usize) -> u8) {
    let row = picture.width * 3;
    for line in picture.data.chunks_exact_mut(row).skip(y).take(height) {
        line[x * 3..(x + width) * 3].iter_mut().enumerate().for_each(|(i, v)| *v = color(i % 3));
    }
}

fn page() -> Image {
    let mut page = Image::filled(400, 600, 3, 245);
    (100..500).step_by(20).for_each(|y| paint(&mut page, (50, y, 300, 1), |_| 0));
    page
}

const DESK: [u8; 3] = [50, 90, 140];

fn put(picture: &mut Image, page: &Image, (x, y): (usize, usize)) {
    for (i, line) in page.data.chunks_exact(page.width * 3).enumerate() {
        let start = ((y + i) * picture.width + x) * 3;
        picture.data[start..start + line.len()].copy_from_slice(line);
    }
}

#[test]
fn autocrop_crops_a_page_on_a_desk() {
    let mut desk = Image::filled(500, 700, 3, 0);
    paint(&mut desk, (0, 0, 500, 700), |c| DESK[c]);
    put(&mut desk, &page(), (50, 50));
    let (cropped, at) = autocrop(&desk).unwrap();
    assert!((cropped.width * cropped.height) < 700 * 500 * 8 / 10);
    assert!((at.x - 50).abs() + (at.y - 50).abs() < 30, "{at:?}");
}

#[test]
fn autocrop_keeps_paper_in_shadow() {
    let mut page = page();
    page.data[..200 * 400 * 3].iter_mut().for_each(|v| *v /= 2);
    if let Some((cropped, at)) = autocrop(&page) {
        assert_eq!((cropped.width, cropped.height, at.x, at.y), (400, 600, 0, 0));
    }
}

#[test]
fn autocrop_crops_the_desk_but_keeps_paper_in_shadow() {
    let mut photo = Image::filled(500, 700, 3, 0);
    paint(&mut photo, (0, 0, 500, 700), |c| DESK[c]);
    let mut page = page();
    page.data[450 * 400 * 3..].iter_mut().for_each(|v| *v /= 2);
    put(&mut photo, &page, (0, 50));
    paint(&mut photo, (0, 650, 400, 50), |_| 120); // The page goes on in the shadow
    let (cropped, at) = autocrop(&photo).unwrap();
    assert_eq!(at.y as usize + cropped.height, 700, "the bottom is kept");
    assert!(cropped.width < 450, "the desk on the right is removed");
}

/// homr's picture has NumPy's random noise, so it is in the data.
#[test]
fn autocrop_keeps_ink_in_shadow_beside_a_desk() {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let data = homr_testdata::read_npz(&folder.join("homr_tests_shadow.npz"));
    let (cropped, at) = autocrop(&image(&data["photo"])).unwrap();
    assert_eq!([at.x as i64, at.y as i64], data["at"].i64()[..]);
    assert_eq!([cropped.width as i64, cropped.height as i64], data["size"].i64()[..]);
    assert_eq!(at.y as usize + cropped.height, 700, "the bottom is kept");
    // The line of the staff in the shadow is still dark from end to end.
    let row = (600 - at.y as usize) * cropped.width;
    let (from, to) = (40 - at.x as usize, 380 - at.x as usize);
    for pixel in cropped.data[(row + from) * 3..(row + to) * 3].chunks_exact(3) {
        assert!(pixel.iter().map(|&v| v as u32).sum::<u32>() < 3 * 80);
    }
}

// bounding_boxes

fn rect(center: (f64, f64), size: (f64, f64), angle: f64) -> RotatedRect {
    RotatedRect { center, size, angle }
}

fn bounds(center: (f64, f64), size: (f64, f64), angle: f64) -> RotatedBoundingBox {
    RotatedBoundingBox::new(rect(center, size, angle), Arc::new([]), 0)
}

#[test]
fn boxes_that_go_on_in_a_line_overlap() {
    let ten = (10.0, 10.0);
    let level = bounds((100.0, 200.0), ten, 0.0);
    let overlaps = |a: &RotatedBoundingBox, b: RotatedBoundingBox| a.is_overlapping_extrapolated(&b, 3.0);
    assert!(overlaps(&level, bounds((110.0, 200.0), ten, 0.0)));
    assert!(overlaps(&level, bounds((140.0, 200.0), ten, 0.0)));
    assert!(!overlaps(&level, bounds((220.0, 300.0), ten, 0.0)));

    let turned = bounds((100.0, 200.0), ten, 45.0);
    assert!(overlaps(&turned, bounds((110.0, 200.0), (10.0, 20.0), 50.0)));
    assert!(!overlaps(&turned, bounds((110.0, 200.0), ten, 45.0)));
    assert!(overlaps(&turned, bounds((140.0, 220.0), ten, 0.0)));
}

#[test]
fn boxes_overlap_boxes_and_ellipses() {
    let ten = (10.0, 10.0);
    let level = bounds((100.0, 200.0), ten, 0.0);
    let overlaps = |other: &AngledBoundingBox| level.is_overlapping(other);
    let places = [((110.0, 200.0), true), ((105.0, 200.0), true), ((200.0, 200.0), false)];
    for (center, expected) in places {
        assert_eq!(overlaps(&bounds(center, ten, 0.0)), expected, "box at {center:?}");
        let ellipse = BoundingEllipse::new(rect(center, ten, 0.0), Arc::new([]), 0);
        assert_eq!(overlaps(&ellipse), expected, "ellipse at {center:?}");
    }
    assert!(overlaps(&bounds((105.0, 205.0), ten, 90.0)));

    let stem = bounds((570.1167602539062, 506.98968505859375), (2.0, 60.0), -5.042449951171875);
    let head = rect((536.93896484375, 470.5845947265625), (13.0, 17.0), 5.0);
    assert!(!stem.is_overlapping(&BoundingEllipse::new(head, Arc::new([]), 0)));
}

// model, staff_regions, staff_detection

fn lines(top: f64, distance: f64) -> Vec<f64> {
    (0..5).map(|i| top + i as f64 * distance).collect()
}

fn staff(xs: impl IntoIterator<Item = f64>, top: f64, distance: f64) -> Staff {
    Staff::new(xs.into_iter().map(|x| StaffPoint::new(x, lines(top, distance), 0.0).unwrap()).collect()).unwrap()
}

#[test]
fn systems_which_share_a_staff_merge() {
    let staffs: Vec<_> = (1..=3).map(|i| Arc::new(staff([0.0], 100.0 * i as f64, 10.0))).collect();
    let connections: Vec<_> = (1..=3)
        .map(|i| i as f64)
        .map(|v| RotatedBoundingBox::new(rect((v, v), (v, v), v), Arc::new([]), v as usize))
        .collect();
    let upper = MultiStaff::new(staffs[..2].to_vec(), connections[..2].to_vec(), false);
    let lower = MultiStaff::new(staffs[1..].to_vec(), connections[1..].to_vec(), false);
    let orders = [(upper.merge(&lower), [1, 2, 3]), (lower.merge(&upper), [2, 3, 1])];
    for (merged, order) in orders {
        assert_eq!(merged.staffs.len(), 3);
        assert!(merged.staffs.iter().zip(&staffs).all(|(a, b)| Arc::ptr_eq(a, b)));
        assert_eq!(merged.connections.iter().map(|c| c.debug_id).collect::<Vec<_>>(), order);
    }
}

#[test]
fn regions_end_at_the_next_staff() {
    let staff = |top: f64, bottom: f64| staff([0.0, 100.0], top, (bottom - top) / 4.0);
    let system =
        |tops: [f64; 2]| MultiStaff::new(tops.map(|t| Arc::new(staff(t, t + 100.0))).to_vec(), Vec::new(), false);
    let regions = StaffRegions::new(&[system([100.0, 300.0]), system([500.0, 700.0])]);
    for (top, expected) in [(100.0, 0.0), (201.0, 200.0), (500.0, 400.0), (633.0, 600.0), (1000.0, 800.0)] {
        assert_eq!(regions.start_of_closest_staff_above(&staff(top, top + 40.0)), expected, "above {top}");
    }
    for (top, expected) in [(-40.0, 100.0), (59.0, 100.0), (560.0, 700.0), (760.0, 1e12)] {
        assert_eq!(regions.start_of_closest_staff_below(&staff(top, top + 40.0)), expected, "below {top}");
    }
}

#[test]
fn clefs_tell_the_distance_of_the_lines() {
    let lines: Vec<_> = (0..5).map(|i| bounds((300.0, 100.0 + 10.0 * i as f64), (400.0, 2.0), 0.0)).collect();
    let clef = bounds((150.0, 120.0), (20.0, 40.0), 0.0);
    let size = estimate_unit_size_from_clefs(&lines, &[clef]).unwrap();
    assert!((size - 10.0).abs() < 0.5, "{size}");
    assert_eq!(estimate_unit_size_from_clefs(&lines, &[]), None);
}

// staff_relations

fn staff_between(left: usize, right: usize, top: f64) -> Staff {
    staff((left..=right).step_by(10).map(|x| x as f64), top, 10.0)
}

const SEPARATE: [f32; 3] = [0.9, 0.05, 0.05];
const SAME_SYSTEM: [f32; 3] = [0.1, 0.8, 0.1];
const GRAND_STAFF: [f32; 3] = [0.1, 0.2, 0.7];

fn grouped(probabilities: &[[f32; 3]]) -> Vec<Vec<bool>> {
    let staffs = (0..=probabilities.len()).map(|i| staff_between(0, 600, 100.0 * i as f64)).collect();
    let pairs: Vec<Pair> = (0..probabilities.len()).map(|i| (i, i + 1)).collect();
    let probabilities: Vec<Vec<f32>> = probabilities.iter().map(|p| p.to_vec()).collect();
    group_staffs(staffs, &pairs, &probabilities).unwrap().iter().map(|system| layout(system).to_vec()).collect()
}

#[test]
fn staffs_in_the_same_row_are_no_vertical_pair() {
    let staffs = [staff_between(0, 400, 0.0), staff_between(500, 600, 0.0), staff_between(0, 600, 100.0)];
    assert_eq!(vertical_pairs(&staffs), [(0, 2), (1, 2)]);
}

#[test]
fn staffs_are_grouped_by_their_probabilities() {
    let systems = grouped(&[SAME_SYSTEM, GRAND_STAFF, SEPARATE, SAME_SYSTEM, GRAND_STAFF]);
    assert_eq!(systems, [[false, true], [false, true]]);
    // A staff is in at most one grand staff.
    assert_eq!(grouped(&[[0.1, 0.3, 0.6], GRAND_STAFF]), [[false, true]]);
}

#[test]
fn pieces_of_a_staff_are_joined() {
    let staffs = [staff_between(0, 300, 0.0), staff_between(350, 600, 2.0), staff_between(0, 600, 100.0)];
    let pairs = horizontal_pairs(&staffs);
    assert_eq!(pairs, [(0, 1)]);
    let joined = join_staff_pieces(&staffs, &pairs, &[vec![0.1, 0.9]]).unwrap();
    assert_eq!(joined.iter().map(|s| (s.min_x, s.max_x)).collect::<Vec<_>>(), [(0.0, 600.0), (0.0, 600.0)]);
    assert_eq!(join_staff_pieces(&staffs, &pairs, &[vec![0.9, 0.1]]).unwrap().len(), 3);
}

#[test]
fn each_pair_of_staffs_is_one_crop() {
    let mask = Image::filled(1000, 500, 1, 0);
    let page = Image::filled(1000, 500, 1, 255);
    let predictions = InputPredictions {
        original: page.clone(),
        preprocessed: page,
        notehead: mask.clone(),
        symbols: mask.clone(),
        staff: mask.clone(),
        clefs_keys: mask.clone(),
        stems_rest: mask,
    };
    let (pairs, crops) = page_inputs(&predictions, &[staff_between(100, 800, 100.0), staff_between(100, 800, 250.0)]);
    assert_eq!(pairs, [(0, 1)]);
    assert_eq!((crops.dims.len(), crops.dims[0], crops.dims.iter().product()), (4, 1, crops.data.len()));
}

// point_mapping

#[test]
fn points_go_back_through_a_resize_and_a_crop() {
    // Cut at (100, 50), then from 400x200 to 800x100 (width and height).
    let to_input = chain(vec![Box::new(undo_resize((400, 200), (800, 100))), Box::new(undo_crop(100.0, 50.0))]);
    assert_eq!(to_input((80.0, 30.0)), (140.0, 110.0));
}

// number_recognition

/// Three empty slots for digits, or those of a number, right aligned.
fn slots<const N: usize>(number: Option<u32>) -> [usize; N] {
    let digits: Vec<usize> =
        number.map_or(Vec::new(), |n| n.to_string().bytes().map(|b| (b - b'0') as usize + 1).collect());
    let mut slots = [0; N];
    slots[N - digits.len()..].copy_from_slice(&digits);
    slots
}

/// The scores of a network that reads the same in every crop: 3/4 or no time signature, and the number over a rest.
fn scores(crops: usize, is_three_four: bool, count: Option<u32>) -> Vec<Tensor> {
    let one_hot = |classes: &[usize], size: usize, dims: Vec<usize>| {
        let row = classes.iter().flat_map(|&class| (0..size).map(move |i| if i == class { 20.0 } else { 0.0 }));
        let row: Vec<f32> = row.collect();
        Tensor { dims, data: row.repeat(crops) }
    };
    vec![
        one_hot(&slots::<2>(is_three_four.then_some(3)), 11, vec![crops, 2, 11]),
        one_hot(&[if is_three_four { 3 } else { 0 }], 7, vec![crops, 7]),
        one_hot(&slots::<3>(count), 11, vec![crops, 3, 11]),
    ]
}

/// Reads a staff with lines 12 pixels apart from y = 100 and with these bar lines. Rhythms may have an x.
fn read_staff(bar_lines: &[usize], rhythms: &[(&'static str, Option<f64>)], answers: Vec<Vec<Tensor>>) -> Vec<String> {
    let mut picture = Image::filled(1000, 256, 1, 255);
    (0..5).for_each(|i| picture.data[(100 + 12 * i) * 1000 + 40..][..921].fill(0));
    let mut staff = staff((40..961).step_by(10).map(|x| x as f64), 100.0, 12.0);
    for &x in bar_lines {
        (100..149).for_each(|y| picture.data[y * 1000 + x - 1..][..2].fill(0));
        let bounds = bounds((x as f64, 124.0), (2.0, 48.0), 0.0);
        staff.symbols.push(SymbolOnStaff::BarLine(BarLine { center: bounds.center(), bounds }));
    }
    let symbol = |&(rhythm, x): &(&'static str, Option<f64>)| EncodedSymbol {
        coordinates: x.map(|x| Coordinates::Point(x, 124.0)),
        ..EncodedSymbol::new(rhythm)
    };
    let replay = Replay::new(answers);
    let read = ready(read_numbers(&replay, &picture, rhythms.iter().map(symbol).collect(), &staff)).unwrap();
    assert!(replay.calls().iter().all(|(network, _)| *network == Network::Numbers));
    read.iter().map(|s| s.rhythm.to_string()).collect()
}

/// Rhythms without places.
fn unplaced(rhythms: &'static str) -> Vec<(&'static str, Option<f64>)> {
    rhythms.split(' ').map(|r| (r, None)).collect()
}

#[test]
fn a_time_signature_gets_its_numerator() {
    let mut rhythms = unplaced("clef_G2 timeSignature/4 note_4 barline");
    rhythms[1].1 = Some(100.0);
    assert_eq!(read_staff(&[959], &rhythms, vec![scores(1, true, None)])[1], "timeSignature3/4");
}

#[test]
fn a_numbered_rest_drops_the_other_rests_of_its_measure() {
    let rhythms = unplaced("clef_G2 rest_2 chord rest_8 barline note_4 note_4 barline");
    let read = read_staff(&[500, 959], &rhythms, vec![scores(1, false, Some(7))]);
    assert_eq!(read[..3], ["clef_G2", "rest_7m", "barline"]);
}

#[test]
fn a_rest_of_several_measures_without_a_number_lasts_one() {
    let rhythms = unplaced("clef_G2 rest_4m barline note_4 note_4 barline");
    assert_eq!(read_staff(&[500, 959], &rhythms, vec![scores(1, false, None)])[1], "measureRest");
}

#[test]
fn rests_which_point_to_the_same_measure_get_no_number() {
    // Two bar lines for three measures, so the rests are where the attention was.
    let read = |places: [f64; 2], crops: usize| {
        let mut rhythms = unplaced("clef_G2 rest_1 barline rest_1 barline note_4 note_4 barline");
        (rhythms[1].1, rhythms[3].1) = (Some(places[0]), Some(places[1]));
        let answers = if crops > 0 { vec![scores(crops, false, Some(5))] } else { Vec::new() };
        read_staff(&[500, 959], &rhythms, answers)
    };
    assert_eq!(read([200.0, 700.0], 2)[1], "rest_5m");
    let same = read([200.0, 300.0], 0);
    assert_eq!((&*same[1], &*same[3]), ("rest_1", "rest_1"));
}
