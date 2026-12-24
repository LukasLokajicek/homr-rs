//! Compares the reading of numbers with native homr (tools/make_numbers_cases.py), with the scores its network gave.
mod common;
mod replay;
use common::*;
use homr_core::bounding_boxes::RotatedBoundingBox;
use homr_core::model::{BarLine, Staff, StaffPoint, SymbolOnStaff};
use homr_core::number_recognition::read_numbers;
use homr_core::transformer::vocabulary::{Coordinates, EncodedSymbol, Token};
use homr_core::{Error, Image, Network, Tensor};
use homr_cv::RotatedRect;
use homr_testdata::{Array, Record, Stage};
use replay::{ready, Replay};
use std::path::Path;
use std::sync::{Arc, OnceLock};

fn data() -> &'static Stage {
    static DATA: OnceLock<Stage> = OnceLock::new();
    DATA.get_or_init(|| Stage::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data"), "numbers"))
}

fn tensor(a: &Array) -> Tensor {
    Tensor { dims: a.shape.clone(), data: a.f32() }
}

/// Reads with the scores that homr's network gave in each call, and compares the crops the network is given.
fn read(
    calls: Record,
    image: &Image,
    symbols: Vec<EncodedSymbol>,
    staff: &Staff,
    what: &str,
) -> Result<Vec<EncodedSymbol>, Error> {
    let calls: Vec<Vec<&Array>> = calls.list(|call| call.list(|a| a.array()));
    let answers = calls.iter().map(|call| call[1..].iter().map(|a| tensor(a)).collect()).collect();
    let replay = Replay::new(answers);
    let result = ready(read_numbers(&replay, image, symbols, staff));
    for (i, ((network, inputs), call)) in replay.calls().iter().zip(&calls).enumerate() {
        assert_eq!(*network, Network::Numbers);
        let (name, crops) = &inputs[0];
        assert_eq!((*name, inputs.len()), ("crops", 1));
        let shape = &call[0].shape;
        assert_eq!(crops.dims, [shape[0], 1, shape[1], shape[2]], "{what} call {i}");
        let off = crops.data.iter().zip(call[0].u8()).filter(|(&a, &b)| a != b as f32 / 255.0).count();
        assert_eq!(off, 0, "{what} call {i}: {off} of {} pixels differ", crops.data.len());
    }
    result
}

fn symbol_of(tokens: &str) -> EncodedSymbol {
    let [rhythm, pitch, lift, articulation, slur, position]: [Token; 6] =
        tokens.split(' ').map(|t| t.to_string().into()).collect::<Vec<_>>().try_into().unwrap();
    EncodedSymbol { pitch, lift, articulation, slur, position, ..EncodedSymbol::new(rhythm) }
}

/// Symbols from pairs of their tokens and coordinates.
fn symbols_of(r: Record) -> Vec<EncodedSymbol> {
    r.list(|symbol| {
        let [tokens, at] = symbol.items()[..] else { panic!("not a symbol") };
        let at = at.some().map(|at| at.list(|v| v.f64() as f32));
        let coordinates = at.and_then(|at| Coordinates::from_attention(&at));
        EncodedSymbol { coordinates, ..symbol_of(tokens.str()) }
    })
}

/// Compares the tokens and the durations which symbols remember.
fn assert_symbols(actual: &[EncodedSymbol], expected: Record, what: &str) {
    assert_all(actual, &expected.items(), &format!("{what} symbol"), |a, b, what| {
        let [tokens, duration] = b.items()[..] else { panic!("not a symbol") };
        assert_eq!(a.to_string(), tokens.str(), "{what}");
        let remembered = a.remembered_duration.map(|d| (d.fraction.numerator(), d.fraction.denominator()));
        let expected = duration.some().map(|d| (d.pair().0 as i64, d.pair().1 as i64));
        assert_eq!(remembered, expected, "{what} duration of {a}");
    });
}

/// The staff images of the recordings, as they are and as single staffs whose notes became rests in some measures.
#[test]
#[ignore = "needs recordings of private photos"]
fn reads_recorded_staffs() {
    let data = Stage::load_private("numbers");
    let counts = on_all_pages(|page| {
        let photo = page.ancestors().nth(2).unwrap().file_name().unwrap().to_str().unwrap();
        let stage = Stage::load(page, "staffImages");
        let field = |name: &str| stage.record(name).items();
        let (images, staffs, tokens, expected) =
            (field("image"), field("staff"), field("tokens"), field("withNumbers"));
        let of_page = |name: &str| data.record(name).items().into_iter().filter(|c| c.items()[0].str() == photo);

        let mut read_staffs = 0;
        for case in of_page("recorded") {
            let [_, index, calls] = case.items()[..] else { panic!("not a case") };
            let i = index.i32() as usize;
            let what = format!("{photo} staff {i}");
            let symbols = tokens[i].list(encoded_symbol);
            let actual = read(calls, &image(images[i].array()), symbols, &staff(staffs[i]), &what).unwrap();
            assert_all(&actual, &expected[i].list(encoded_symbol), &format!("{what} symbol"), |a, b, what| {
                assert_encoded_symbol(a, b, 0.0, what);
                assert_eq!(a.remembered_duration, b.remembered_duration, "{what}");
            });
            read_staffs += 1;
        }
        assert_eq!(read_staffs, images.len(), "{photo}");
        for case in of_page("singles") {
            let [_, index, part, before, calls, after] = case.items()[..] else { panic!("not a case") };
            let i = index.i32() as usize;
            let what = format!("{photo} single staff {i}");
            let (upper, lower) = staff(staffs[i]).split().unwrap();
            let single = if part.i32() == 0 { upper } else { lower };
            let actual = read(calls, &image(images[i].array()), symbols_of(before), &single, &what).unwrap();
            assert_symbols(&actual, after, &what);
            read_staffs += 1;
        }
        read_staffs
    });
    let all = data.record("recorded").items().len() + data.record("singles").items().len();
    assert_eq!(counts.iter().sum::<usize>(), all);
    println!("{all} staffs");
}

#[test]
fn reads_random_staffs() {
    let (mut numbers, mut failed) = (0, 0);
    for (i, case) in data().record("random").items().into_iter().enumerate() {
        let [page, is_grandstaff, grid, bar_lines, before, calls, after] = case.items()[..] else { panic!("no case") };
        let point = |p: Record| {
            let [x, y] = p.items()[..] else { panic!("not a point") };
            StaffPoint::new(x.f64(), y.list(|v| v.f64()), 0.0).unwrap()
        };
        let mut staff = Staff::new(grid.list(point)).unwrap();
        staff.is_grandstaff = is_grandstaff.bool();
        staff.symbols = bar_lines.list(|x| {
            let rect = RotatedRect { center: (x.f64(), 0.0), size: (1.0, 1.0), angle: 0.0 };
            let bounds = RotatedBoundingBox::new(rect, Arc::new([]), 0);
            SymbolOnStaff::BarLine(BarLine { center: rect.center, bounds })
        });
        let actual = read(calls, &image(page.array()), symbols_of(before), &staff, &format!("case {i}"));
        match after.some() {
            Some(after) => {
                let actual = actual.unwrap();
                assert_symbols(&actual, after, &format!("case {i}"));
                let is_read = |s: &&EncodedSymbol| s.rhythm.starts_with("rest_") && s.rhythm.ends_with('m');
                numbers += actual.iter().filter(is_read).count();
            }
            None => {
                assert!(actual.is_err(), "case {i}: homr looks for a line below the image");
                failed += 1;
            }
        }
    }
    println!("{numbers} multi-measure rests, {failed} staffs outside of their image");
    assert!(numbers > 50 && failed > 0);
}
