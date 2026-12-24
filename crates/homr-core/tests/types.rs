//! Compares the parts that all steps share with native homr on random input (tools/make_types_cases.py).
mod common;
use common::{assert_close, points};
use homr_core::bounding_boxes::*;
use homr_core::circle_of_fifths::strip_naturals;
use homr_core::fraction::Fraction;
use homr_core::image_utils::crop_image_and_return_new_top;
use homr_core::model::{BarLine, Note, Staff, StaffPoint, SymbolOnStaff};
use homr_core::point_mapping::{chain, undo_crop, undo_resize, PointMapping};
use homr_core::transformer::vocabulary::*;
use homr_core::{numpy, Point};
use homr_cv::RotatedRect;
use homr_testdata::{Record, Stage};
use std::path::Path;
use std::sync::OnceLock;

fn data() -> &'static Stage {
    static DATA: OnceLock<Stage> = OnceLock::new();
    DATA.get_or_init(|| Stage::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data"), "types"))
}

/// The recorded cases, each with its values.
fn cases<const N: usize>(name: &str) -> Vec<[Record<'static>; N]> {
    let cases = data().record(name).list(|r| r.items().try_into().ok().expect("as many values in each case"));
    assert!(!cases.is_empty());
    cases
}

fn strings(r: Record) -> Vec<String> {
    r.list(|s| s.str().to_string())
}

fn numbers(r: Record) -> Vec<f64> {
    r.list(|v| v.f64())
}

fn fraction(r: Record) -> Fraction {
    let v = r.list(|v| v.i32() as i64);
    let f = Fraction::new(v[0], v[1]);
    assert_eq!((f.numerator(), f.denominator()), (v[0], v[1]), "Python's are in lowest terms");
    f
}

fn symbol(r: Record) -> EncodedSymbol {
    let [rhythm, pitch, lift, articulation, slur, position]: [Token; 6] =
        r.str().split(' ').map(|t| t.to_string().into()).collect::<Vec<_>>().try_into().unwrap();
    EncodedSymbol { pitch, lift, articulation, slur, position, ..EncodedSymbol::new(rhythm) }
}

#[test]
fn rhythms() {
    for [rhythm, duration, without_tuplet, is_tuplet, has_position, is_beam, clef, shift] in cases("rhythms") {
        let symbol = EncodedSymbol::new(rhythm.str());
        let d = symbol.duration();
        let base = [d.base_duration.numerator(), d.base_duration.denominator()];
        let notes = [d.dots as i64, d.actual_notes, d.normal_notes];
        let length = [d.fraction.numerator(), d.fraction.denominator(), d.kern];
        let actual = [&base[..], &notes, &length].concat();
        assert_eq!(actual, duration.list(|v| v.i32() as i64), "{symbol}");
        assert_eq!(symbol.remove_tuplet().rhythm, without_tuplet.str());
        assert_eq!(symbol.is_tuplet(), is_tuplet.bool(), "{symbol}");
        assert_eq!(has_rhythm_symbol_a_position(&symbol.rhythm), has_position.bool(), "{symbol}");
        assert_eq!(is_beamable(&symbol), is_beam.bool(), "{symbol}");
        assert_eq!(octaves_of_clef(&symbol.rhythm), clef.i32(), "{symbol}");
        assert_eq!(octaves_of_shift(&symbol.rhythm), shift.i32(), "{symbol}");
    }
    let sizes = [Branch::Rhythm, Branch::Pitch, Branch::Lift, Branch::Articulation, Branch::Slur, Branch::Position]
        .map(|branch| tokens(branch).len());
    assert_eq!(sizes, [285, 72, 7, 96, 17, 5]);
    assert_eq!(tokens(Branch::Rhythm)[..4], ["PAD", "BOS", "EOS", "chord"]);
}

#[test]
fn slurs_and_pitches() {
    for [value, slurs, beam] in cases("slurs") {
        assert_eq!(split_slur_and_beam(value.str()), (slurs.str().to_string(), beam.str()));
    }
    for [pitch, octaves, moved] in cases("pitches") {
        assert_eq!(transpose_octaves(pitch.str(), octaves.i32()), moved.str());
    }
}

#[test]
fn changed_symbols() {
    for case in cases::<13>("symbols") {
        let [before, valid, new_a, with_a, new_s, with_s, away, off_a, without_a, off_s, without_s, upper, natural] =
            case;
        let s = symbol(before);
        assert_eq!(s.to_string(), before.str());
        assert_eq!(s.is_valid(), valid.bool(), "{s}");
        assert_eq!(s.add_articulations(&new_a.list(|a| a.str())), symbol(with_a));
        assert_eq!(s.add_slurs(&new_s.list(|a| a.str())), symbol(with_s));
        let away = strings(away);
        let remove = |part: &str| away.iter().any(|a| a == part);
        assert_eq!(s.strip_articulations(remove), (strings(off_a), symbol(without_a)), "{s} {away:?}");
        assert_eq!(s.strip_slurs(remove), (strings(off_s), symbol(without_s)), "{s} {away:?}");
        assert_eq!(s.to_upper_position(), symbol(upper));
        assert_eq!(s.change_lift("N"), symbol(natural));
        assert_eq!(strip_naturals(&[symbol(natural)])[0], s.change_lift(EMPTY));
    }
}

#[test]
fn sequences_of_symbols() {
    for [before, clean, only_doubles, chords, joined_chords] in cases("sequences") {
        let symbols = before.list(symbol);
        assert_eq!(remove_duplicated_symbols(&symbols, true), clean.list(symbol));
        assert_eq!(remove_duplicated_symbols(&symbols, false), only_doubles.list(symbol));
        assert_eq!(sort_token_chords(&symbols, false), chords.list(|c| c.list(symbol)));
        assert_eq!(sort_token_chords(&symbols, true), joined_chords.list(|c| c.list(symbol)));
    }
}

#[test]
fn durations_that_stay() {
    let mut rest = EncodedSymbol::new("rest_2");
    rest.remember_duration();
    rest.rhythm = "measureRest".into();
    assert_eq!(rest.to_upper_position().duration().fraction, Fraction::new(1, 2));
    let mut note = EncodedSymbol::new("note_12");
    note.remember_duration();
    assert_eq!(note.remove_tuplet().duration().fraction, Fraction::new(1, 8));
}

#[test]
fn fractions() {
    for [a, b, sum, difference, product, quotient, absolute, less, round, int, text, float, some, median, total] in
        cases("fractions")
    {
        let (a, b) = (fraction(a), fraction(b));
        assert_eq!([a + b, a - b, a * b, a.abs()], [sum, difference, product, absolute].map(fraction));
        if b != Fraction::ZERO {
            assert_eq!(a / b, fraction(quotient));
        }
        assert_eq!(a < b, less.bool());
        assert_eq!((a.round(), a.trunc()), (round.i32() as i64, int.i32() as i64), "{a}");
        assert_eq!((a.to_string().as_str(), a.to_f64()), (text.str(), float.f64()));
        let some = some.list(fraction);
        assert_eq!(Fraction::median(&some), Some(fraction(median)));
        assert_eq!(some.into_iter().sum::<Fraction>(), fraction(total));
    }
    assert_eq!(Fraction::median(&[]), None);
    assert_eq!(Fraction::checked(1, 0), None);
}

#[test]
fn numpy_functions() {
    let arrays = &data().arrays;
    let values = arrays["numpy/values"].f64();
    let mut rest = &values[..];
    let lengths = arrays["numpy/lengths"].i32();
    for (&n, expected) in lengths.iter().zip(arrays["numpy/results"].f64().chunks_exact(4)) {
        let (v, after) = rest.split_at(n as usize);
        rest = after;
        assert_eq!([numpy::sum(v), numpy::mean(v), numpy::std(v), numpy::median(v)], expected, "{n} values");
    }
    assert!(rest.is_empty() && numpy::median(&[]).is_nan() && numpy::mean(&[]).is_nan());
    for case in arrays["numpy/floor_div"].f64().chunks_exact(3) {
        assert_eq!(numpy::floor_div(case[0], case[1]), case[2], "{case:?}");
    }
    // NumPy has an exponential function of its own.
    let (logits, expected) = (arrays["numpy/logits"].f32(), arrays["numpy/softmax"].f32());
    let mut worst = 0f32;
    for (logits, expected) in logits.chunks_exact(285).zip(expected.chunks_exact(285)) {
        for (a, b) in numpy::softmax(logits).iter().zip(expected) {
            worst = worst.max((a - b).abs());
        }
    }
    println!("softmax: at most {worst} off");
    assert!(worst <= 3e-7, "{worst}");
}

fn mapping() -> PointMapping<'static> {
    let resize = undo_resize((200, 300), (131, 128));
    chain(vec![Box::new(undo_crop(-3.5, 7.0)), Box::new(resize), Box::new(undo_crop(11.0, 0.25))])
}

#[test]
fn crops_and_mappings() {
    let image = common::image(&data().arrays["crop/image"]);
    for [corners, at, width, height, pixels] in cases("crops") {
        let c = numbers(corners);
        let (part, top_left) = crop_image_and_return_new_top(&image, c[0], c[1], c[2], c[3]);
        assert_eq!(vec![top_left.x, top_left.y], at.list(|v| v.i32()), "{c:?}");
        assert_eq!((part.width as i32, part.height as i32), (width.i32(), height.i32()), "{c:?}");
        let pixels = pixels.list(|v| v.i32() as u8);
        assert_eq!(part.data[..part.data.len().min(60)], pixels);
    }
    for [point, mapped] in cases("mapped") {
        assert_eq!(mapping()(point.pair()), mapped.pair());
    }
}

fn rect(r: Record) -> RotatedRect {
    let v = numbers(r);
    RotatedRect { center: (v[0], v[1]), size: (v[2], v[3]), angle: v[4] }
}

fn polygons() -> &'static [Vec<Point>] {
    static POLYGONS: OnceLock<Vec<Vec<Point>>> = OnceLock::new();
    POLYGONS.get_or_init(|| {
        let mut points = points(&data().arrays["polygons/points"]).into_iter();
        let lengths = data().arrays["polygons/lengths"].i32();
        lengths.iter().map(|&n| points.by_ref().take(n as usize).collect()).collect()
    })
}

fn assert_shape(actual: &AngledBoundingBox, recorded_rect: Record, polygon: Record, what: &str) {
    assert_eq!(actual.rect, rect(recorded_rect), "{what}");
    assert_eq!(actual.polygon[..], polygons()[polygon.i32() as usize], "{what} {:?}", actual.rect);
}

#[test]
fn boxes() {
    for case in cases::<19>("boxes") {
        let same = |actual: &AngledBoundingBox, i: usize, what: &str| {
            let [rect, polygon] = case[i].items()[..] else { panic!() };
            assert_shape(actual, rect, polygon, what);
        };
        let new = |r| RotatedBoundingBox::new(rect(r), [].into(), 0);
        let new_ellipse = |r| BoundingEllipse::new(rect(r), [].into(), 0);
        let (a, b) = (new(case[0]), new(case[1]));
        let (round_a, round_b) = (new_ellipse(case[0]), new_ellipse(case[1]));
        let (t, x, unit) = (case[2].i32(), case[3].f64(), case[4].f64());
        same(&a, 5, "box");
        same(&round_a, 6, "ellipse");
        let corners = [a.top_left(), a.bottom_left(), a.top_right(), a.bottom_right()];
        assert_eq!(corners.map(|p| [p.0, p.1]).concat(), numbers(case[7]));
        same(&a.make_box_thicker(t), 8, "thicker");
        same(&a.make_box_taller(t), 9, "taller");
        same(&a.move_to_x_horizontal_by(t), 10, "moved");
        same(&round_a.make_box_thicker(t.abs()), 11, "thicker ellipse");
        same(&round_a.make_box_taller(t), 12, "taller ellipse");
        // Each system has its own tangent.
        assert_close(a.get_center_extrapolated(x), case[13].f64(), 1e-9, "extrapolated");
        assert_eq!(a.is_overlapping_extrapolated(&b, unit), case[14].bool(), "{a:?} {b:?} {unit}");
        assert_eq!(a.is_overlapping(&b), case[15].bool(), "{a:?} {b:?}");
        assert_eq!(a.is_intersecting(&b), case[16].bool(), "{a:?} {b:?}");
        assert_eq!(a.is_overlapping(&round_b), case[17].bool(), "{a:?} {round_b:?}");
        assert_eq!(round_a.is_overlapping(&round_b), case[18].bool(), "{round_a:?} {round_b:?}");
        assert_eq!(a.is_overlapping_with_any([&*round_b, &*b]), case[15].bool() || case[17].bool());
    }
}

#[test]
fn boxes_of_small_masks() {
    fn same(actual: &[impl std::ops::Deref<Target = AngledBoundingBox>], expected: Record, what: &str) {
        let expected = expected.items();
        assert_eq!(actual.len(), expected.len(), "{what}");
        for (b, r) in actual.iter().zip(expected) {
            let [id, points, rect, polygon] = r.items()[..] else { panic!() };
            assert_eq!((b.debug_id as i32, b.contours.len() as i32), (id.i32(), points.i32()), "{what}");
            assert_shape(b, rect, polygon, what);
        }
    }
    for (i, case) in cases::<7>("masks").iter().enumerate() {
        let mask = common::image(&data().arrays[&format!("masks/{i}")]);
        let [min_size, max_size] = [case[0].pair(), case[1].pair()];
        let options = |merge| BoxOptions { merge, min_size, max_size };
        same(&create_rotated_bounding_boxes(&mask, options(true)), case[2], "joined");
        same(&create_rotated_bounding_boxes(&mask, options(false)), case[3], "single");
        same(&create_bounding_ellipses(&mask, options(true)), case[4], "joined ellipses");
        same(&create_bounding_ellipses(&mask, options(false)), case[5], "single ellipses");
        same(&create_rotated_bounding_boxes(&mask, BoxOptions::default()), case[6], "of any size");
    }
}

fn staff(r: Record) -> Staff {
    let [grid, symbols] = r.items()[..] else { panic!() };
    let mut staff = Staff::new(grid.list(|p| {
        let [x, y, angle, unit_size] = p.items()[..] else { panic!() };
        let point = StaffPoint::new(x.f64(), numbers(y), angle.f64()).unwrap();
        assert_eq!(point.average_unit_size, unit_size.f64());
        point
    }))
    .unwrap();
    staff.symbols = symbols.list(|s| {
        let [class, shape] = s.items()[..] else { panic!() };
        if class.str() == "Note" {
            SymbolOnStaff::Note(Note::new(BoundingEllipse::new(rect(shape), [].into(), 0), 3, None, None))
        } else {
            let bounds = RotatedBoundingBox::new(rect(shape), [].into(), 0);
            SymbolOnStaff::BarLine(BarLine { center: bounds.center(), bounds })
        }
    });
    staff
}

fn assert_staff(staff: &Staff, r: Record, what: &str) {
    let [grid, sizes, is_grandstaff, centers] = r.items()[..] else { panic!() };
    let actual = [staff.min_x, staff.max_x, staff.min_y, staff.max_y, staff.average_unit_size];
    assert_eq!(actual[..], numbers(sizes), "{what}");
    assert_eq!(staff.is_grandstaff, is_grandstaff.bool(), "{what}");
    assert_eq!(staff.symbols.iter().map(|s| s.center()).collect::<Vec<_>>(), centers.list(|c| c.pair()), "{what}");
    let grid = grid.list(|p| {
        let [x, y, angle, unit_size] = p.items()[..] else { panic!() };
        StaffPoint { x: x.f64(), y: numbers(y), angle: angle.f64(), average_unit_size: unit_size.f64() }
    });
    assert_eq!(staff.grid, grid, "{what}");
}

#[test]
fn staffs() {
    for [upper, lower, merged, parts, probe, at, position, on_staff, moved] in cases("staffs") {
        let (a, b) = (staff(upper), staff(lower));
        let grand_staff = a.merge(&b).ok();
        assert_eq!(grand_staff.is_some(), !merged.is_none());
        if let Some(grand_staff) = &grand_staff {
            assert_staff(grand_staff, merged, "merged");
            let (upper, lower) = grand_staff.split().unwrap();
            let [first, second] = parts.items()[..] else { panic!() };
            assert_staff(&upper, first, "upper");
            assert_staff(&lower, second, "lower");
        }
        assert!(a.split().is_none(), "one staff can't be split");
        let of = grand_staff.unwrap_or(a);
        let probe = RotatedBoundingBox::new(rect(probe), [].into(), 0);
        let point = of.get_at(probe.center().0);
        assert_eq!(point.map(|p| p.x), at.some().map(|x| x.f64()));
        assert_eq!(point.map(|p| p.find_position_in_unit_sizes(&probe)), position.some().map(|p| p.i32()));
        assert_eq!(of.is_on_staff_zone(&probe), on_staff.bool());
        assert_staff(&of.transform_coordinates(mapping()), moved, "moved");
    }
    assert!(Staff::new(Vec::new()).is_err());
    assert!(StaffPoint::new(0.0, vec![1.0; 6], 0.0).is_err());
}
