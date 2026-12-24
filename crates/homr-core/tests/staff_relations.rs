//! Compares the relations of staffs and the repair of systems with native homr: on the recorded pages, and on random
//! staffs (tools/make_relations_cases.py).
mod common;
mod replay;
use common::*;
use homr_core::bounding_boxes::RotatedBoundingBox;
use homr_core::model::{BarLine, InputPredictions, MultiStaff, Staff, StaffPoint, SymbolOnStaff};
use homr_core::staff_relations::*;
use homr_core::system_repair::{layout, repair_systems};
use homr_core::{numpy, Network, Tensor};
use homr_cv::RotatedRect;
use homr_testdata::{recordings_folder, Array, Record, Stage};
use replay::{ready, Replay};
use std::path::Path;
use std::sync::{Arc, OnceLock};

fn data() -> &'static Stage {
    static DATA: OnceLock<Stage> = OnceLock::new();
    DATA.get_or_init(|| Stage::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data"), "relations"))
}

/// The recorded cases, each with its values.
fn cases<const N: usize>(name: &str) -> Vec<[Record<'static>; N]> {
    let cases = data().record(name).list(|r| r.items().try_into().ok().expect("as many values in each case"));
    assert!(!cases.is_empty());
    cases
}

fn numbers(r: Record) -> Vec<f64> {
    r.list(|v| v.f64())
}

fn pairs(r: Record) -> Vec<Pair> {
    r.list(|p| (p.pair().0 as usize, p.pair().1 as usize))
}

/// The probabilities of each pair.
fn rows(r: Record) -> Vec<Vec<f32>> {
    r.list(|row| row.list(|v| v.f64() as f32))
}

fn tensor(a: &Array) -> Tensor {
    Tensor { dims: a.shape.clone(), data: a.f32() }
}

/// The largest difference of two tensors.
fn largest_difference(actual: &Tensor, expected: &Tensor, what: &str) -> f32 {
    assert_eq!(actual.dims, expected.dims, "{what}");
    assert_eq!(actual.data.len(), expected.data.len(), "{what}");
    let differences = actual.data.iter().zip(&expected.data).map(|(a, b)| (a - b).abs());
    differences.fold(0.0, |max, d| if d <= max { max } else { d })
}

#[test]
fn numpy_functions() {
    for [xp, fp, x, expected] in cases("interp") {
        let (xp, fp) = (numbers(xp), numbers(fp));
        for (x, expected) in numbers(x).into_iter().zip(numbers(expected)) {
            assert_eq!(numpy::interp(x, &xp, &fp), expected, "{x} in {xp:?}");
        }
    }
    for [start, stop, count, expected] in cases("linspace") {
        assert_eq!(numpy::linspace(start.f64(), stop.f64(), count.i32() as usize), numbers(expected));
    }
    for [x, y, line] in cases("polyfit") {
        let (x, y) = (numbers(x), numbers(y));
        let (actual, expected) = (numpy::polyfit_line(&x, &y), line.pair());
        // What counts is the line over the staff and as far again.
        for at in [2.0 * x[0] - x[x.len() - 1], x[0], x[x.len() - 1], 2.0 * x[x.len() - 1] - x[0]] {
            let (a, b) = (actual.0 * at + actual.1, expected.0 * at + expected.1);
            assert_close(a, b, 1e-8, &format!("{actual:?}, expected {expected:?}, at {at} of {x:?}"));
        }
    }
}

/// A staff made like in the tool: from x of the first point, distance and number of the points, y of the top line,
/// unit size and slope per point, or two of those for a grand staff.
fn staff_of(spec: Record) -> Staff {
    let spec = spec.items();
    if let [upper, lower] = spec[..] {
        return staff_of(upper).merge(&staff_of(lower)).unwrap();
    }
    let v: Vec<f64> = spec.iter().map(|v| v.f64()).collect();
    let [x, step, count, top, unit, slope] = v[..] else { panic!("not a staff") };
    let point = |k: usize| {
        let y = (0..5).map(|i| top + i as f64 * unit + k as f64 * slope).collect();
        StaffPoint::new(x + k as f64 * step, y, slope).unwrap()
    };
    let mut staff = Staff::new((0..count as usize).map(point).collect()).unwrap();
    let rect = RotatedRect { center: (x, top + 2.0 * unit), size: (2.0, 4.0 * unit), angle: 0.0 };
    let bounds = RotatedBoundingBox::new(rect, Arc::new([]), 0);
    staff.symbols.push(SymbolOnStaff::BarLine(BarLine { center: rect.center, bounds }));
    staff
}

fn assert_numbers(actual: &[f64], expected: Record, tolerance: f64, what: &str) {
    assert_all(actual, &numbers(expected), what, |a, b, what| assert_close(*a, *b, tolerance, what));
}

/// Compares with the first and the last point, the sizes and the places of the symbols.
fn assert_described(actual: &Staff, expected: Record, what: &str) {
    let [is_grandstaff, count, ends, sizes, symbols] = expected.items()[..] else { panic!("not a staff") };
    assert_eq!(actual.is_grandstaff, is_grandstaff.bool(), "{what}");
    assert_eq!(actual.grid.len(), count.i32() as usize, "{what}");
    for (point, expected) in [&actual.grid[0], &actual.grid[actual.grid.len() - 1]].into_iter().zip(ends.items()) {
        let [x, y, angle] = expected.items()[..] else { panic!("not a point") };
        assert_eq!((point.x, point.angle), (x.f64(), angle.f64()), "{what}");
        assert_numbers(&point.y, y, 0.0, what);
    }
    let own = [actual.min_x, actual.max_x, actual.min_y, actual.max_y, actual.average_unit_size];
    assert_numbers(&own, sizes, 0.0, what);
    assert_all(&actual.symbols, &symbols.items(), what, |a, b, what| assert_eq!(a.center(), b.pair(), "{what}"));
}

fn assert_systems(actual: &[MultiStaff], expected: Record, what: &str) {
    assert_all(actual, &expected.items(), &format!("{what} system"), |a, b, what| {
        let [certain, staffs] = b.items()[..] else { panic!("not a system") };
        assert_eq!(a.certain, certain.bool(), "{what}");
        assert_all(&a.staffs, &staffs.items(), &format!("{what} staff"), |a, b, what| assert_described(a, *b, what));
    });
}

#[test]
fn groups_random_staffs() {
    let mut failed = 0;
    for (i, case) in cases("groupings").into_iter().enumerate() {
        let [specs, horizontal, features, pieces, joined, vertical, relations, systems] = case;
        let staffs = specs.list(staff_of);
        assert_eq!(horizontal_pairs(&staffs), pairs(horizontal), "case {i}");
        let blank = homr_core::Image::filled(8, 8, 1, 0);
        let predictions = predictions(&blank, [&blank; 4]);
        let expected = Tensor { dims: vec![features.items().len(), 5], data: rows(features).concat() };
        let actual = horizontal_inputs(&predictions, &staffs, &pairs(horizontal)).1;
        assert!(largest_difference(&actual, &expected, "features") < 1e-6, "case {i}");

        let actual = join_staff_pieces(&staffs, &pairs(horizontal), &rows(pieces)).unwrap();
        assert_all(&actual, &joined.items(), &format!("case {i} joined"), |a, b, what| assert_described(a, *b, what));
        assert_eq!(vertical_pairs(&actual), pairs(vertical), "case {i}");
        let actual = group_staffs(actual, &pairs(vertical), &rows(relations));
        failed += systems.is_none() as usize;
        match systems.some() {
            Some(expected) => assert_systems(&actual.unwrap(), expected, &format!("case {i}")),
            None => assert!(actual.is_err(), "case {i}"),
        }
    }
    assert!(failed > 0, "homr can't merge some staffs");
}

fn predictions(page: &homr_core::Image, masks: [&homr_core::Image; 4]) -> InputPredictions {
    let [symbols, staff, clefs_keys, stems_rest] = masks.map(|m| m.clone());
    InputPredictions {
        original: page.clone(),
        preprocessed: page.clone(),
        notehead: symbols.clone(),
        symbols,
        staff,
        clefs_keys,
        stems_rest,
    }
}

/// From the page to the systems, with the scores which homr's networks gave.
#[test]
fn relates_staffs_of_random_pages() {
    for (i, [specs, page, masks, calls, systems]) in cases("pages").into_iter().enumerate() {
        let masks: Vec<_> = masks.list(|m| image(m.array()));
        // In homr's order of the fields: notehead and symbols, staff, clefs_keys, stems_rest.
        let predictions = predictions(&image(page.array()), [&masks[0], &masks[1], &masks[2], &masks[3]]);
        let calls: Vec<[Record; 3]> = calls.list(|c| c.items().try_into().ok().unwrap());
        let replay = Replay::new(calls.iter().map(|[_, _, scores]| vec![tensor(scores.array())]).collect());
        let actual = ready(relate_staffs(&replay, &predictions, specs.list(staff_of))).unwrap();
        assert_systems(&actual, systems, &format!("page {i}"));
        for ((network, inputs), [crops, features, _]) in replay.calls().iter().zip(calls) {
            let has_features = features.json.is_object();
            assert_eq!(*network, if has_features { Network::StaffPieces } else { Network::StaffRelations });
            assert_eq!(inputs[0].0, "crop");
            let off = largest_difference(&inputs[0].1, &tensor(crops.array()), "crops");
            println!("page {i} {network:?}: {:?} differ by up to {off:e}", inputs[0].1.dims);
            assert!(off <= CROP_TOLERANCE, "page {i} {network:?}: {off}");
            assert_eq!(inputs.len(), 1 + has_features as usize);
            if has_features {
                assert_eq!(inputs[1].0, "features");
                let off = largest_difference(&inputs[1].1, &tensor(features.array()), "features");
                assert!(off < 1e-6, "page {i}: {off}");
            }
        }
    }
}

/// OpenCV's remap may round its interpolation with fused multiply-adds. The values are 0..=1.
const CROP_TOLERANCE: f32 = 1e-6;

/// Scores whose softmax is what homr's network gave.
fn scores(probabilities: &Array) -> Tensor {
    let data = probabilities.f32().iter().map(|p| p.ln()).collect();
    Tensor { dims: probabilities.shape.clone(), data }
}

#[test]
#[ignore = "needs recordings of private photos"]
fn groups_recorded_pages() {
    on_all_pages(|page| {
        let name = page.display();
        let predictions = input_predictions(Stage::load(page, "filtered").record("predictions"));
        let staffs = Stage::load(page, "staffs").record("staffs").list(staff);
        let groups = Stage::load(page, "groups");
        let joined = groups.record("joined").list(staff);
        let expected = groups.record("multiStaffs").list(multi_staff);

        let (actual, crops) = page_inputs(&predictions, &joined);
        assert_eq!(actual, pairs(groups.record("pairs")), "{name}");
        let off = largest_difference(&crops, &tensor(groups.array("crops")), "crops");
        println!("{name}: {} crops differ by up to {off:e}", actual.len());
        assert!(off <= CROP_TOLERANCE, "{name}: {off}");

        assert!(horizontal_pairs(&staffs).is_empty(), "{name}: no page has pieces of staffs");
        let replay = Replay::new(vec![vec![scores(groups.array("probabilities"))]]);
        let actual = ready(relate_staffs(&replay, &predictions, staffs)).unwrap();
        assert_eq!(replay.calls().len(), 1);
        assert_all(&actual, &expected, &format!("{name} system"), |a, b, what| assert_multi_staff(a, b, 0.0, what));

        let repaired = Stage::load(page, "repaired").record("multiStaffs").list(multi_staff);
        let actual = repair_systems(expected).unwrap();
        assert_all(&actual, &repaired, &format!("{name} repaired"), |a, b, what| assert_multi_staff(a, b, 0.0, what));
    });
}

/// Staffs of recorded pages, cut in two.
#[test]
#[ignore = "needs recordings of private photos"]
fn joins_pieces_of_recorded_staffs() {
    let data = Stage::load_private("relations");
    let cases = data.record("pieces").items();
    assert!(!cases.is_empty());
    for case in cases {
        let [page, index, cut, expected_pairs, crops, features, probabilities, joined] = case.items()[..] else {
            panic!("not a case")
        };
        let (page, index, cut) = (page.str(), index.i32() as usize, cut.i32() as usize);
        let folder = recordings_folder().join(page).join("photo/1");
        let predictions = input_predictions(Stage::load(&folder, "filtered").record("predictions"));
        let staffs = Stage::load(&folder, "staffs").record("staffs").list(|s| Staff::new(staff(s).grid).unwrap());
        let grid = &staffs[index].grid;
        let mut pieces =
            vec![Staff::new(grid[..cut - 3].to_vec()).unwrap(), Staff::new(grid[cut + 3..].to_vec()).unwrap()];
        pieces.extend(staffs.iter().enumerate().filter(|(i, _)| *i != index).map(|(_, s)| s.clone()));
        assert_eq!(horizontal_pairs(&pieces), pairs(expected_pairs), "{page}");
        let replay = Replay::new(vec![vec![scores(probabilities.array())]]);
        let actual = ready(join_pieces_with_model(&replay, &predictions, pieces)).unwrap();
        assert_all(&actual, &joined.items(), &format!("{page} joined"), |a, b, what| assert_described(a, *b, what));
        let (network, inputs) = &replay.calls()[0];
        assert_eq!(*network, Network::StaffPieces);
        let off = largest_difference(&inputs[0].1, &tensor(crops.array()), "crops");
        let features_off = largest_difference(&inputs[1].1, &tensor(features.array()), "features");
        println!("{page}: crops differ by up to {off:e}, features by {features_off:e}");
        assert!(off <= CROP_TOLERANCE && features_off < 1e-6, "{page}: {off} {features_off}");
    }
}

#[test]
fn repairs_random_systems() {
    let (mut changed, mut failed) = (0, 0);
    for (i, [page, expected]) in cases("repairs").into_iter().enumerate() {
        let given = page.list(|row| {
            let [certain, staffs] = row.items()[..] else { panic!("not a system") };
            MultiStaff::new(staffs.list(|s| Arc::new(staff_of(s))), Vec::new(), certain.bool())
        });
        let before: Vec<_> = given.iter().map(layout).collect();
        let actual = repair_systems(given);
        let Some(expected) = expected.some() else {
            assert!(actual.is_err(), "case {i}");
            failed += 1;
            continue;
        };
        let actual = actual.unwrap();
        assert_all(&actual, &expected.items(), &format!("case {i} system"), |a, b, what| {
            let [certain, staffs] = b.items()[..] else { panic!("not a system") };
            assert_eq!(a.certain, certain.bool(), "{what}");
            assert_all(&a.staffs, &staffs.items(), &format!("{what} staff"), |a, b, what| {
                let [is_grandstaff, points, symbols, min_x, min_y, max_y] = b.items()[..] else { panic!("no staff") };
                assert_eq!(a.is_grandstaff, is_grandstaff.bool(), "{what}");
                let counts = (points.i32() as usize, symbols.i32() as usize);
                assert_eq!((a.grid.len(), a.symbols.len()), counts, "{what}");
                assert_eq!((a.min_x, a.min_y, a.max_y), (min_x.f64(), min_y.f64(), max_y.f64()), "{what}");
            });
        });
        changed += (actual.iter().map(layout).collect::<Vec<_>>() != before) as usize;
    }
    println!("{changed} repaired, {failed} can't be merged");
    assert!(changed > 100 && failed > 0);
}
