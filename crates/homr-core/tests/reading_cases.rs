//! Random input between the staffs and the symbols of the voices, answered by native homr. Made by
//! tools/make_reading_cases.py.
mod common;
use common::*;
use homr_core::model::{MultiStaff, Staff, StaffPoint};
use homr_core::staff_parsing::{assign_voices, join_voices, prepare_staff_image, Readings};
use homr_core::staff_regions::StaffRegions;
use homr_core::system_repair::layout;
use homr_core::transformer::vocabulary::EncodedSymbol;
use homr_core::triplet_restoration::restore_unmarked_triplets;
use homr_testdata::{Record, Stage};
use std::path::Path;
use std::sync::Arc;

fn cases() -> Stage {
    Stage::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data"), "reading")
}

fn symbols(r: Record) -> Vec<EncodedSymbol> {
    let symbol = |text: &str| {
        let [rhythm, pitch, position] = text.split(' ').map(|t| t.to_string()).collect::<Vec<_>>().try_into().unwrap();
        EncodedSymbol { pitch: pitch.into(), position: position.into(), ..EncodedSymbol::new(rhythm) }
    };
    r.str().split(',').filter(|text| !text.is_empty()).map(symbol).collect()
}

fn text(symbols: &[EncodedSymbol]) -> Vec<String> {
    symbols.iter().map(|s| s.to_string()).collect()
}

#[test]
fn restores_triplets_like_homr() {
    let data = cases();
    let cases = data.record("triplets").items();
    let mut restored = 0;
    for (i, case) in cases.iter().enumerate() {
        let [given, places, changed] = case.items()[..] else { panic!("another case") };
        let mut expected = symbols(given);
        for (place, symbol) in places.items().iter().zip(symbols(changed)) {
            expected[place.i32() as usize] = symbol;
            restored += 1;
        }
        assert_eq!(text(&restore_unmarked_triplets(&symbols(given))), text(&expected), "case {i}");
    }
    assert!(cases.len() >= 380 && restored > 1000);
}

#[test]
fn joins_voices_like_homr() {
    let data = cases();
    let cases = data.record("voices").items();
    let mut hidden = 0;
    for (i, case) in cases.iter().enumerate() {
        let [layouts, readings, order, voices] = case.items()[..] else { panic!("another case") };
        let staff_of = |is_grandstaff: bool, y: usize| {
            let lines = (0..if is_grandstaff { 10 } else { 5 }).map(|l| (300 * y + 10 * l) as f64).collect();
            let mut staff = Staff::new(vec![StaffPoint::new(0.0, lines, 0.0).unwrap()]).unwrap();
            staff.is_grandstaff = is_grandstaff;
            Arc::new(staff)
        };
        let systems = layouts.list(|row| {
            let staffs = row.items().iter().enumerate().map(|(y, kind)| staff_of(kind.bool(), y)).collect();
            MultiStaff::new(staffs, Vec::new(), false)
        });
        let all: Vec<&Arc<Staff>> = systems.iter().flat_map(|s| &s.staffs).collect();
        let (assigned, parts) = assign_voices(&systems);
        let mut read = Readings::new();
        let mut places = Vec::new();
        for (system, row) in assigned.iter().enumerate() {
            for (staff, &part) in row.staffs.iter().zip(&parts[system]) {
                let place = all.iter().position(|s| Arc::ptr_eq(s, staff)).unwrap();
                places.push((part, system, place));
                let symbols = symbols(readings.items()[place]);
                if !symbols.is_empty() {
                    read.insert((system, part), symbols);
                }
            }
        }
        // Part by part, from the top of the page down.
        places.sort();
        assert_eq!(places.iter().map(|p| p.2 as i32).collect::<Vec<_>>(), order.list(|o| o.i32()), "case {i}");
        let largest = assigned.iter().rev().max_by_key(|row| row.staffs.len()).unwrap();
        let actual: Vec<_> = join_voices(&read, &parts, &layout(largest)).iter().map(|v| text(v)).collect();
        assert_eq!(actual, voices.list(|v| text(&symbols(v))), "case {i}");
        hidden += parts.iter().any(|p| p.len() < layout(largest).len()) as usize;
    }
    assert!(cases.len() >= 300 && hidden > 25, "{hidden} pages with hidden staffs");
}

#[test]
fn prepares_bent_staffs_like_homr() {
    let data = cases();
    let numbers = |r: Record| r.list(|v| v.f64());
    let (mut prepared, mut failed, mut off, mut pixels) = (0, 0, 0, 0);
    for (i, case) in data.record("images").items().iter().enumerate() {
        let [page, staffs] = case.items()[..] else { panic!("another case") };
        let page = image(page.array());
        let staff_of = |r: Record| {
            let grid = r.items()[0].list(|p| {
                let p = numbers(p);
                StaffPoint::new(p[0], p[1..].to_vec(), 0.0).unwrap()
            });
            Arc::new(Staff::new(grid).unwrap())
        };
        let systems = staffs.list(|r| MultiStaff::new(vec![staff_of(r)], Vec::new(), false));
        let regions = StaffRegions::new(&systems);
        for (k, (system, recorded)) in systems.iter().zip(staffs.items()).enumerate() {
            let what = format!("page {i} staff {k}");
            let actual = prepare_staff_image(&system.staffs[0], &page, &regions);
            let Some(expected) = recorded.items()[2].some() else {
                assert!(actual.is_err(), "{what}");
                failed += 1;
                continue;
            };
            let (actual, expected) = (actual.unwrap_or_else(|e| panic!("{what}: {e}")), expected.items());
            for (a, b) in actual.image.data.iter().zip(expected[0].array().u8()) {
                assert!(a.abs_diff(*b) <= 1, "{what}: {a}, expected {b}");
                off += (a != b) as usize;
            }
            pixels += actual.image.data.len();
            assert_all(&actual.staff.grid, &expected[1].items(), &format!("{what} point"), |a, b, what| {
                let a = [&[a.x][..], &a.y].concat();
                assert_all(&a, &numbers(*b), what, |a, b, what| assert_close(*a, *b, 1e-9, what));
            });
            assert_close(actual.staff.average_unit_size, expected[2].f64(), 1e-9, &what);
            for (point, there) in recorded.items()[1].items().iter().zip(expected[3].items()) {
                assert_pair((actual.to_page)(point.pair()), there.pair(), 1e-9, &format!("{what} {:?}", point.pair()));
            }
            prepared += 1;
        }
    }
    println!("{prepared} staffs, {failed} without area, {off} of {pixels} pixels off by one");
    assert!(prepared > 40 && failed > 0);
    assert_eq!(off, 0);
}
