//! Reads homr's objects from the recordings of whole photos and works out again what homr derives from their fields.
mod common;
use common::*;
use homr_core::bounding_boxes::*;
use homr_core::model::{InputPredictions, MultiStaff, Note, Staff, StaffPoint, SymbolOnStaff};
use homr_core::transformer::vocabulary::{tokens, Branch, EncodedSymbol};
use homr_cv::min_area_rect;
use homr_testdata::{Record, Stage};
use std::path::Path;

/// How many objects were compared.
#[derive(Debug, Default)]
struct Seen {
    boxes: usize,
    polygons: usize,
    staffs: usize,
    symbols: usize,
    remembered: usize,
}

impl Seen {
    fn check_box(&mut self, b: &AngledBoundingBox, r: Record, what: &str) {
        self.boxes += 1;
        for (name, corner) in [
            ("center", b.center()),
            ("size", b.size()),
            ("top_left", b.top_left()),
            ("bottom_left", b.bottom_left()),
            ("top_right", b.top_right()),
            ("bottom_right", b.bottom_right()),
        ] {
            assert_pair(corner, r.field(name).pair(), 0.0, &format!("{what} {name}"));
        }
        assert_eq!(b.angle(), r.field("angle").f64(), "{what} angle");
        assert!(b.angle().abs() <= 45.0 && !b.contours.is_empty());
    }

    fn check_rotated(&mut self, r: Record, what: &str) {
        let b = rotated_box(r);
        self.check_box(&b, r, what);
        // The polygon can be worked out again only if the box is still the one around its contour.
        let new = RotatedBoundingBox::new(min_area_rect(&b.contours), b.contours.clone(), b.debug_id);
        if new == b {
            self.polygons += 1;
            assert_box(&new, &b, 0.0, what);
        }
    }

    fn check_note(&mut self, r: Record, what: &str) {
        let note = note(r);
        self.check_box(&note.notehead, r.field("box"), what);
        if let Some(stem) = r.field("stem").some() {
            self.check_rotated(stem, what);
        }
        let new = Note::new(note.notehead.clone(), note.position, note.stem.clone(), note.stem_direction);
        assert_note(&Note { center: note.center, ..new }, &note, 0.0, what);
    }

    fn check_staff(&mut self, r: Record, what: &str) {
        self.staffs += 1;
        let staff = staff(r);
        let grid = staff.grid.iter().map(|p| StaffPoint::new(p.x, p.y.clone(), p.angle).unwrap()).collect();
        let mut new = Staff::new(grid).unwrap();
        new.symbols = staff.symbols.clone();
        new.is_grandstaff = staff.is_grandstaff;
        assert_staff(&new, &staff, 0.0, what);
        assert_eq!(4.0 * new.average_unit_size, r.field("_y_tolerance").f64(), "{what}");
        assert_eq!(new.symbols.len(), r.field("symbols").items().len());
        assert_eq!(new.get_notes().count(), r.field("symbols").items().iter().filter(|s| s.class() == "Note").count());
        for (symbol, r) in new.symbols.iter().zip(r.field("symbols").items()) {
            match symbol {
                SymbolOnStaff::Note(_) => self.check_note(r, what),
                SymbolOnStaff::BarLine(_) => self.check_rotated(r.field("box"), what),
            }
            assert_pair(symbol.center(), r.field("center").pair(), 0.0, what);
        }
    }

    fn check_multi_staffs(&mut self, r: Record, what: &str) {
        for r in r.items() {
            let recorded = multi_staff(r);
            let mut staffs = recorded.staffs.clone();
            staffs.reverse();
            let new = MultiStaff::new(staffs, recorded.connections.clone(), recorded.certain);
            assert_multi_staff(&new, &recorded, 0.0, what);
            r.field("staffs").items().into_iter().for_each(|r| self.check_staff(r, what));
            r.field("connections").items().into_iter().for_each(|r| self.check_rotated(r, what));
        }
    }

    fn check_symbols(&mut self, r: Record, what: &str) {
        for r in r.items() {
            self.symbols += 1;
            let symbol: EncodedSymbol = encoded_symbol(r);
            assert_encoded_symbol(&symbol.clone(), &symbol, 0.0, what);
            let known = |branch, token: &str| tokens(branch).contains(&token);
            assert!(known(Branch::Pitch, &symbol.pitch) && known(Branch::Lift, &symbol.lift), "{symbol}");
            assert!(known(Branch::Slur, &symbol.slur) && known(Branch::Position, &symbol.position), "{symbol}");
            assert!(known(Branch::Articulation, &symbol.articulation), "{symbol}");
            assert_eq!(symbol.coordinates.is_some(), !r.field("coordinates").is_none());
            if symbol.remembered_duration.is_some() {
                self.remembered += 1;
                let fresh = EncodedSymbol { remembered_duration: None, ..symbol.clone() };
                // See EncodedSymbol::remember_duration.
                if symbol.rhythm != "measureRest" && !symbol.rhythm.ends_with('m') {
                    assert_eq!(fresh.duration(), symbol.duration(), "{what} {symbol}");
                }
            }
        }
    }
}

fn check(page: &Path) -> Seen {
    let name = page.display().to_string();
    let mut seen = Seen::default();
    let load = |stage: &str| Stage::load(page, stage);

    let symbols = load("symbols");
    let predicted = symbols.record("predicted");
    let kinds = ["noteheads", "staff_fragments", "clefs_keys", "stems_rest", "bar_lines"];
    let [noteheads, others @ ..] = predicted.fields("PredictedSymbols", kinds);
    for r in noteheads.items() {
        seen.check_box(&ellipse(r), r, &format!("{name} notehead"));
    }
    for r in others.iter().chain([&symbols.record("staffFragments")]).flat_map(|r| r.items()) {
        seen.check_rotated(r, &format!("{name} predicted"));
    }

    let staffs = load("staffs");
    for r in staffs.record("noteheadsWithStems").items() {
        let [notehead, stem_box, direction] = r.fields("NoteheadWithStem", ["notehead", "stem", "stem_direction"]);
        seen.check_box(&ellipse(notehead), notehead, &name);
        let (stem, direction) = stem(stem_box, direction);
        assert_eq!(stem.is_some(), direction.is_some());
    }
    staffs.record("barLineBoxes").items().into_iter().for_each(|r| seen.check_rotated(r, &name));
    staffs.record("staffs").items().into_iter().for_each(|r| seen.check_staff(r, &name));
    staffs.record("notes").items().into_iter().for_each(|r| seen.check_note(r, &name));

    let groups = load("groups");
    groups.record("joined").items().into_iter().for_each(|r| seen.check_staff(r, &name));
    seen.check_multi_staffs(groups.record("multiStaffs"), &name);
    seen.check_multi_staffs(load("repaired").record("multiStaffs"), &name);

    let images = load("staffImages");
    images.record("staff").items().into_iter().for_each(|r| seen.check_staff(r, &name));
    for kind in ["decoded", "tokens", "withNumbers", "parsed"] {
        for r in images.record(kind).items() {
            seen.check_symbols(r, &format!("{name} {kind}"));
        }
    }
    seen
}

#[test]
#[ignore = "needs recordings of private photos"]
fn recorded_objects() {
    let mut total = Seen::default();
    for seen in on_all_pages(check) {
        println!("{seen:?}");
        assert!(seen.boxes > 0 && seen.polygons > 0 && seen.staffs > 0 && seen.symbols > 0);
        total.boxes += seen.boxes;
        total.polygons += seen.polygons;
        total.staffs += seen.staffs;
        total.symbols += seen.symbols;
        total.remembered += seen.remembered;
    }
    println!("all: {total:?}");
}

/// The boxes homr makes from the masks of a page.
#[test]
#[ignore = "needs recordings of private photos"]
fn boxes_of_masks() {
    let counts = on_all_pages(|page| {
        let filtered = Stage::load(page, "filtered");
        let recorded = Stage::load(page, "symbols");
        let InputPredictions { notehead, staff, clefs_keys, stems_rest, .. } =
            input_predictions(filtered.record("predictions"));
        let expected = |name: &str| recorded.record("predicted").field(name).items();
        let what = |name: &str| format!("{} {name}", page.display());

        let options = BoxOptions { min_size: (4.0, 4.0), ..BoxOptions::default() };
        let noteheads = create_bounding_ellipses(&notehead, options);
        assert_all(&noteheads, &expected("noteheads"), &what("notehead"), |a, b, what| {
            assert_box(a, &ellipse(*b), 0.0, what)
        });

        let rotated = |name: &str, actual: Vec<RotatedBoundingBox>| {
            assert_all(&actual, &expected(name), &what(name), |a, b, what| assert_box(a, &rotated_box(*b), 0.0, what));
            actual.len()
        };
        let options = BoxOptions { merge: false, min_size: (5.0, 1.0), max_size: (10000.0, 100.0) };
        let fragments = rotated("staff_fragments", create_rotated_bounding_boxes(&staff, options));
        let options = BoxOptions { merge: true, min_size: (20.0, 40.0), max_size: (1000.0, 1000.0) };
        let clefs = rotated("clefs_keys", create_rotated_bounding_boxes(&clefs_keys, options));
        let stems = rotated("stems_rest", create_rotated_bounding_boxes(&stems_rest, BoxOptions::default()));
        [noteheads.len(), fragments, clefs, stems]
    });
    println!("noteheads, staff fragments, clefs and keys, stems and rests of each page: {counts:?}");
}
