//! Turns recordings of native homr into the types of homr-core and compares the two, for the tests of all steps.
//! Each test uses some of it.
#![allow(dead_code)]
use homr_core::bounding_boxes::{AngledBoundingBox, BoundingEllipse, RotatedBoundingBox};
use homr_core::model::{BarLine, InputPredictions, MultiStaff, Note, Staff, StaffPoint, StemDirection, SymbolOnStaff};
use homr_core::transformer::vocabulary::{Coordinates, EncodedSymbol, SymbolDuration};
use homr_core::{fraction::Fraction, Image, Point};
use homr_cv::RotatedRect;
use homr_testdata::{recorded_pages, Array, Record};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Runs a check on every recorded page, a few at once, as reading them takes most of the time and memory. The results
/// are in the order of the pages.
pub fn on_all_pages<T: Send>(check: impl Fn(&Path) -> T + Sync) -> Vec<T> {
    let pages = recorded_pages();
    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, T)> = std::thread::scope(|scope| {
        let work = || {
            let mut done = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(page) = pages.get(i) else { return done };
                done.push((i, check(page)));
            }
        };
        let workers: Vec<_> = (0..4).map(|_| scope.spawn(work)).collect();
        workers.into_iter().flat_map(|w| w.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    results.sort_by_key(|(i, _)| *i);
    results.into_iter().map(|(_, result)| result).collect()
}

// From a recording to the types of homr-core.

pub fn image(a: &Array) -> Image {
    let (h, w, c) = a.image_shape();
    Image::new(w, h, c, a.u8().to_vec())
}

/// Points in an array of whole numbers of either size.
pub fn points(a: &Array) -> Vec<Point> {
    let values = if a.dtype == "<i8" { a.i64().iter().map(|&v| v as i32).collect() } else { a.i32() };
    values.chunks_exact(2).map(|p| Point { x: p[0], y: p[1] }).collect()
}

pub fn input_predictions(r: Record) -> InputPredictions {
    let names = ["original", "preprocessed", "notehead", "symbols", "staff", "clefs_keys", "stems_rest"];
    let [original, preprocessed, notehead, symbols, staff, clefs_keys, stems_rest] =
        r.fields("InputPredictions", names).map(|f| image(f.array()));
    InputPredictions { original, preprocessed, notehead, symbols, staff, clefs_keys, stems_rest }
}

/// Where homr keeps a rectangle: ((x, y), (width, height), angle).
pub fn rotated_rect(r: Record) -> RotatedRect {
    let [center, size, angle] = r.items()[..] else { panic!("not a rectangle: {}", r.json) };
    RotatedRect { center: center.pair(), size: size.pair(), angle: angle.f64() }
}

const BOX_FIELDS: [&str; 11] = [
    "box",
    "polygon",
    "contours",
    "debug_id",
    "center",
    "size",
    "angle",
    "top_left",
    "bottom_left",
    "top_right",
    "bottom_right",
];

fn angled_box(r: Record, class: &str) -> AngledBoundingBox {
    let [rect, polygon, contours, debug_id, ..] = r.fields(class, BOX_FIELDS);
    AngledBoundingBox {
        rect: rotated_rect(rect),
        polygon: points(polygon.array()).into(),
        contours: points(contours.array()).into(),
        debug_id: debug_id.i32() as usize,
    }
}

pub fn rotated_box(r: Record) -> RotatedBoundingBox {
    RotatedBoundingBox::from_parts(angled_box(r, "RotatedBoundingBox"))
}

pub fn ellipse(r: Record) -> BoundingEllipse {
    BoundingEllipse::from_parts(angled_box(r, "BoundingEllipse"))
}

/// The stem and its direction of a note or of a notehead with a stem.
pub fn stem(stem: Record, direction: Record) -> (Option<RotatedBoundingBox>, Option<StemDirection>) {
    let direction = direction.some().map(|d| match d.enum_member() {
        "StemDirection.UP" => StemDirection::Up,
        "StemDirection.DOWN" => StemDirection::Down,
        other => panic!("not a stem direction: {other}"),
    });
    (stem.some().map(rotated_box), direction)
}

pub fn note(r: Record) -> Note {
    let names = ["center", "box", "position", "has_dot", "stem", "stem_direction", "beams", "flags"];
    let [center, notehead, position, has_dot, stem_box, direction, beams, flags] = r.fields("Note", names);
    assert!(!has_dot.bool() && beams.items().is_empty() && flags.items().is_empty(), "homr never sets these");
    let (stem, stem_direction) = stem(stem_box, direction);
    let (center, notehead, position) = (center.pair(), ellipse(notehead), position.i32());
    Note { center, notehead, position, stem, stem_direction }
}

pub fn symbol_on_staff(r: Record) -> SymbolOnStaff {
    if r.class() == "Note" {
        return SymbolOnStaff::Note(note(r));
    }
    let [center, bounds] = r.fields("BarLine", ["center", "box"]);
    SymbolOnStaff::BarLine(BarLine { center: center.pair(), bounds: rotated_box(bounds) })
}

pub fn staff_point(r: Record) -> StaffPoint {
    let [x, y, angle, size] = r.fields("StaffPoint", ["x", "y", "angle", "average_unit_size"]);
    StaffPoint { x: x.f64(), y: y.list(|v| v.f64()), angle: angle.f64(), average_unit_size: size.f64() }
}

pub fn staff(r: Record) -> Staff {
    let names =
        ["grid", "min_x", "max_x", "min_y", "max_y", "average_unit_size", "symbols", "is_grandstaff", "_y_tolerance"];
    let [grid, min_x, max_x, min_y, max_y, average_unit_size, symbols, is_grandstaff, _] = r.fields("Staff", names);
    Staff {
        grid: grid.list(staff_point),
        min_x: min_x.f64(),
        max_x: max_x.f64(),
        min_y: min_y.f64(),
        max_y: max_y.f64(),
        average_unit_size: average_unit_size.f64(),
        symbols: symbols.list(symbol_on_staff),
        is_grandstaff: is_grandstaff.bool(),
    }
}

/// A recording does not tell which systems share a staff: here each has its own.
pub fn multi_staff(r: Record) -> MultiStaff {
    let [staffs, connections, certain] = r.fields("MultiStaff", ["staffs", "connections", "certain"]);
    MultiStaff {
        staffs: staffs.list(|s| Arc::new(staff(s))),
        connections: connections.list(rotated_box),
        certain: certain.bool(),
    }
}

pub fn fraction(r: Record) -> Fraction {
    let [numerator, denominator] = r.fields("Fraction", ["_numerator", "_denominator"]);
    Fraction::new(numerator.i32() as i64, denominator.i32() as i64)
}

pub fn symbol_duration(r: Record) -> SymbolDuration {
    let names = ["base_duration", "dots", "actual_notes", "normal_notes", "fraction", "kern"];
    let [base_duration, dots, actual_notes, normal_notes, length, kern] = r.fields("SymbolDuration", names);
    SymbolDuration {
        base_duration: fraction(base_duration),
        dots: dots.i32() as u32,
        actual_notes: actual_notes.i32() as i64,
        normal_notes: normal_notes.i32() as i64,
        fraction: fraction(length),
        kern: kern.i32() as i64,
    }
}

pub fn encoded_symbol(r: Record) -> EncodedSymbol {
    let names = [
        "rhythm",
        "pitch",
        "lift",
        "articulation",
        "slur",
        "position",
        "coordinates",
        "image_coordinates",
        "_duration",
    ];
    let [rhythm, pitch, lift, articulation, slur, position, coordinates, image_coordinates, duration] =
        r.fields("EncodedSymbol", names);
    let token = |r: Record| r.str().to_string().into();
    EncodedSymbol {
        rhythm: token(rhythm),
        pitch: token(pitch),
        lift: token(lift),
        articulation: token(articulation),
        slur: token(slur),
        position: token(position),
        coordinates: coordinates.some().and_then(|c| match c.json.get("array") {
            Some(_) => Coordinates::from_attention(&c.array().f32()),
            None => Some(Coordinates::Point(c.pair().0, c.pair().1)),
        }),
        image_coordinates: image_coordinates.some().map(|c| c.pair()),
        remembered_duration: duration.some().map(symbol_duration),
    }
}

// Comparing: `what` says where in a failure, and lengths may differ by `tolerance` pixels or degrees. Zero means that
// they are the same.

pub fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    let same = actual == expected || actual.is_nan() && expected.is_nan();
    assert!(same || (actual - expected).abs() <= tolerance, "{what}: {actual}, expected {expected}");
}

pub fn assert_pair(actual: (f64, f64), expected: (f64, f64), tolerance: f64, what: &str) {
    assert_close(actual.0, expected.0, tolerance, &format!("{what} x"));
    assert_close(actual.1, expected.1, tolerance, &format!("{what} y"));
}

/// Compares lists item by item.
pub fn assert_all<A, B>(actual: &[A], expected: &[B], what: &str, compare: impl Fn(&A, &B, &str)) {
    assert_eq!(actual.len(), expected.len(), "number of {what}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        compare(a, b, &format!("{what} {i}"));
    }
}

/// Without any tolerance this includes the polygon, whose whole pixels can otherwise be one off.
pub fn assert_box(actual: &AngledBoundingBox, expected: &AngledBoundingBox, tolerance: f64, what: &str) {
    assert_eq!(actual.debug_id, expected.debug_id, "{what} debug_id");
    assert_eq!(actual.contours, expected.contours, "{what} contours");
    assert_pair(actual.center(), expected.center(), tolerance, &format!("{what} center"));
    assert_pair(actual.size(), expected.size(), tolerance, &format!("{what} size"));
    assert_close(actual.angle(), expected.angle(), tolerance, &format!("{what} angle"));
    let away = if tolerance == 0.0 { 0 } else { 1 };
    assert_all(&actual.polygon, &expected.polygon, &format!("{what} polygon point"), |a, b, what| {
        assert!((a.x - b.x).abs().max((a.y - b.y).abs()) <= away, "{what}: {a:?}, expected {b:?}");
    });
}

pub fn assert_note(actual: &Note, expected: &Note, tolerance: f64, what: &str) {
    assert_pair(actual.center, expected.center, tolerance, &format!("{what} center"));
    assert_eq!(actual.position, expected.position, "{what} position");
    assert_eq!(actual.stem_direction, expected.stem_direction, "{what} stem direction");
    assert_box(&actual.notehead, &expected.notehead, tolerance, &format!("{what} notehead"));
    assert_eq!(actual.stem.is_some(), expected.stem.is_some(), "{what} has a stem");
    if let (Some(a), Some(b)) = (&actual.stem, &expected.stem) {
        assert_box(a, b, tolerance, &format!("{what} stem"));
    }
}

pub fn assert_symbol_on_staff(actual: &SymbolOnStaff, expected: &SymbolOnStaff, tolerance: f64, what: &str) {
    match (actual, expected) {
        (SymbolOnStaff::Note(a), SymbolOnStaff::Note(b)) => assert_note(a, b, tolerance, &format!("{what} (note)")),
        (SymbolOnStaff::BarLine(a), SymbolOnStaff::BarLine(b)) => {
            assert_pair(a.center, b.center, tolerance, &format!("{what} (bar line) center"));
            assert_box(&a.bounds, &b.bounds, tolerance, &format!("{what} (bar line)"));
        }
        _ => panic!("{what}: {actual:?}, expected {expected:?}"),
    }
}

pub fn assert_staff_point(actual: &StaffPoint, expected: &StaffPoint, tolerance: f64, what: &str) {
    assert_close(actual.x, expected.x, tolerance, &format!("{what} x"));
    assert_close(actual.angle, expected.angle, tolerance, &format!("{what} angle"));
    assert_close(actual.average_unit_size, expected.average_unit_size, tolerance, &format!("{what} unit size"));
    assert_all(&actual.y, &expected.y, &format!("{what} line"), |a, b, what| assert_close(*a, *b, tolerance, what));
}

pub fn assert_staff(actual: &Staff, expected: &Staff, tolerance: f64, what: &str) {
    assert_eq!(actual.is_grandstaff, expected.is_grandstaff, "{what} is a grand staff");
    assert_all(&actual.grid, &expected.grid, &format!("{what} point"), |a, b, what| {
        assert_staff_point(a, b, tolerance, what)
    });
    let numbers = |s: &Staff| [s.min_x, s.max_x, s.min_y, s.max_y, s.average_unit_size];
    assert_all(&numbers(actual), &numbers(expected), &format!("{what} size"), |a, b, what| {
        assert_close(*a, *b, tolerance, what)
    });
    assert_all(&actual.symbols, &expected.symbols, &format!("{what} symbol"), |a, b, what| {
        assert_symbol_on_staff(a, b, tolerance, what)
    });
}

pub fn assert_multi_staff(actual: &MultiStaff, expected: &MultiStaff, tolerance: f64, what: &str) {
    assert_eq!(actual.certain, expected.certain, "{what} is certain");
    assert_all(&actual.staffs, &expected.staffs, &format!("{what} staff"), |a, b, what| {
        assert_staff(a, b, tolerance, what)
    });
    assert_all(&actual.connections, &expected.connections, &format!("{what} connection"), |a, b, what| {
        assert_box(a, b, tolerance, what)
    });
}

/// Symbols with their coordinates and the durations homr remembers.
pub fn assert_encoded_symbol(actual: &EncodedSymbol, expected: &EncodedSymbol, tolerance: f64, what: &str) {
    assert_eq!(actual.to_string(), expected.to_string(), "{what}");
    assert_eq!(actual.duration(), expected.duration(), "{what} duration of {actual}");
    let pairs = [
        (actual.coordinates.map(|c| c.point()), expected.coordinates.map(|c| c.point()), "coordinates"),
        (actual.image_coordinates, expected.image_coordinates, "image coordinates"),
    ];
    for (a, b, name) in pairs {
        assert_eq!(a.is_some(), b.is_some(), "{what} has {name}");
        if let (Some(a), Some(b)) = (a, b) {
            assert_pair(a, b, tolerance, &format!("{what} {name}"));
        }
    }
}
