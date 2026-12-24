//! Close decisions, answered by native homr: systems at the limits of the repair, staffs with equal or no
//! probabilities, and odd answers of the decoder. Made by tools/make_decision_cases.py.
mod common;
mod recorded;
use common::*;
use homr_core::model::{MultiStaff, Staff, StaffPoint};
use homr_core::staff_relations::{group_staffs, vertical_pairs};
use homr_core::system_repair::repair_systems;
use homr_core::transformer::staff2score::predict;
use homr_core::transformer::vocabulary::Coordinates;
use homr_core::{DecodedStaff, Error, Image, Network, Networks, Tensor};
use homr_testdata::{Record, Stage};
use recorded::finish;
use std::path::Path;
use std::sync::Arc;

fn cases() -> Stage {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/decisions.json");
    Stage::from_json(&std::fs::read_to_string(path).unwrap())
}

/// A staff made like in the tool: x of the first point, number of the points, unit size, and y of the top line, or of
/// those of both staffs of a grand staff.
fn staff_of(spec: Record) -> Staff {
    let spec = spec.list(|v| v.f64());
    let [x, count, unit, tops @ ..] = &spec[..] else { panic!("not a staff") };
    let single = |top: &f64| {
        let lines = |k| StaffPoint::new(x + 5.0 * k as f64, (0..5).map(|i| top + i as f64 * unit).collect(), 0.0);
        Staff::new((0..*count as usize).map(|k| lines(k).unwrap()).collect()).unwrap()
    };
    match tops {
        [top] => single(top),
        [upper, lower] => single(upper).merge(&single(lower)).unwrap(),
        _ => panic!("not a staff"),
    }
}

/// Compares with homr's systems, or its failure.
fn assert_decided(actual: Result<Vec<MultiStaff>, Error>, expected: Record, what: &str) {
    let Some(expected) = expected.some() else { return assert!(actual.is_err(), "{what}: homr fails") };
    assert_all(&actual.unwrap(), &expected.items(), &format!("{what} system"), |a, b, what| {
        let [certain, staffs] = b.items()[..] else { panic!("not a system") };
        assert_eq!(a.certain, certain.bool(), "{what}");
        assert_all(&a.staffs, &staffs.items(), &format!("{what} staff"), |a, b, what| {
            let [is_grandstaff, count, sizes @ ..] = &b.items()[..] else { panic!("not a staff") };
            let expected = (is_grandstaff.bool(), count.i32() as usize);
            assert_eq!((a.is_grandstaff, a.grid.len()), expected, "{what}");
            assert_all(&[a.min_x, a.min_y, a.max_y], sizes, what, |a, b, what| assert_close(*a, b.f64(), 0.0, what));
        });
    });
}

#[test]
fn repairs_systems_at_the_limits() {
    let cases = cases();
    let cases = cases.record("repairs").items();
    for (i, case) in cases.iter().enumerate() {
        let [page, expected] = case.items()[..] else { panic!("not a case") };
        let systems = page.list(|system| {
            let [certain, staffs] = system.items()[..] else { panic!("not a system") };
            MultiStaff::new(staffs.list(|s| Arc::new(staff_of(s))), vec![], certain.bool())
        });
        assert_decided(repair_systems(systems), expected, &format!("case {i}"));
    }
    assert!(cases.len() > 900);
}

#[test]
fn groups_staffs_with_equal_probabilities() {
    let cases = cases();
    let cases = cases.record("groupings").items();
    for (i, case) in cases.iter().enumerate() {
        let [specs, probabilities, expected] = case.items()[..] else { panic!("not a case") };
        let staffs = specs.list(staff_of);
        let pairs = vertical_pairs(&staffs);
        let probabilities = probabilities.list(|p| p.list(|v| v.f64() as f32));
        assert_eq!(pairs.len(), probabilities.len(), "case {i}");
        assert_decided(group_staffs(staffs, &pairs, &probabilities), expected, &format!("case {i}"));
    }
    assert!(cases.len() > 700);
}

/// The best token of rhythm, pitch, lift, articulation, slur and position, or -1 where all scores are NaN.
type Step = [i32; 6];

/// Answers with these steps, and repeats the last one until the decoder stops.
struct Decoder(Vec<Step>);

impl Networks for Decoder {
    async fn run(&self, _: Network, _: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
        panic!("not the transformer")
    }

    async fn read_staff(&self, _: Tensor) -> Result<DecodedStaff, Error> {
        let mut tokens = Vec::new();
        for i in 0..608 {
            // np.argmax gives the first of the scores that are not numbers.
            let best = self.0[i.min(self.0.len() - 1)].map(|token| token.max(0));
            tokens.extend(best);
            if best[0] == 2 {
                break;
            }
        }
        let attention = [3.0, 4.0].repeat(tokens.len() / 6);
        Ok(DecodedStaff { tokens, attention })
    }
}

fn step(r: Record) -> Step {
    r.list(|v| v.i32()).try_into().unwrap()
}

#[test]
fn stops_decoding_like_homr() {
    let cases = cases();
    let mut longest = 0;
    for case in cases.record("decodings").items() {
        let [name, steps, count, first, _, _] = case.items()[..] else { panic!("not a case") };
        let steps = steps.list(|run| {
            let [times, tokens] = run.items()[..] else { panic!("not a repeated step") };
            vec![step(tokens); times.i32() as usize]
        });
        let what = format!("{} after {} steps", name.str(), steps.len());
        let symbols = finish(predict(&Image::filled(1280, 256, 1, 255), &Decoder(steps.concat()))).unwrap();
        assert_eq!(symbols.len(), count.i32() as usize, "{what}");
        // The symbols which are not kept are as the last one of those that are.
        let expected = first.list(|s| s.str());
        for (i, symbol) in symbols.iter().enumerate() {
            assert_eq!(symbol.to_string(), expected[i.min(expected.len() - 1)], "{what}: symbol {i}");
            assert_eq!(symbol.coordinates.map(|c: Coordinates| c.point()), Some((3.0, 4.0)), "{what}");
        }
        longest = longest.max(symbols.len());
    }
    assert_eq!(longest, 608);
}
