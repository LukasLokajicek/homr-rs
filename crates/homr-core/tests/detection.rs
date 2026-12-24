//! Compares the way from the segmentation's masks to staffs with recordings of native homr on whole photos. Each step
//! is given what homr's step before it gave.
mod common;
use common::*;
use homr_core::bounding_boxes::RotatedBoundingBox;
use homr_core::model::InputPredictions;
use homr_core::note_detection::{combine_noteheads_with_stems, NoteheadWithStem};
use homr_core::staff_detection::break_wide_fragments;
use homr_core::symbols::{predict_symbols, PredictedSymbols};
use homr_core::{clean_predictions, find_bar_lines, staffs_from_symbols, Image};
use homr_testdata::{Record, Stage};
use std::path::Path;

fn filtered(page: &Path) -> InputPredictions {
    input_predictions(Stage::load(page, "filtered").record("predictions"))
}

fn same_image(actual: &Image, expected: &Image, what: &str) {
    assert!(actual == expected, "{what} differs");
}

#[test]
#[ignore = "needs recordings of private photos"]
fn cleans_masks_like_homr() {
    on_all_pages(|page| {
        let name = page.display();
        let (prepare, segmentation) = (Stage::load(page, "prepare"), Stage::load(page, "segmentation"));
        let names = ["filename", "original", "staff", "symbols", "stems_rests", "notehead", "clefs_keys"];
        let [_, preprocessed, staff, symbols, stems_rest, notehead, clefs_keys] =
            segmentation.record("result").fields("ExtractResult", names);
        let [preprocessed, staff, symbols, stems_rest, notehead, clefs_keys] =
            [preprocessed, staff, symbols, stems_rest, notehead, clefs_keys].map(|r| image(r.array()));
        let original = image(prepare.array("resized"));
        let masks = InputPredictions { original, preprocessed, notehead, symbols, staff, clefs_keys, stems_rest };
        let (actual, expected) = (clean_predictions(masks).unwrap(), filtered(page));
        same_image(&actual.original, &expected.original, &format!("{name} original"));
        same_image(&actual.preprocessed, &expected.preprocessed, &format!("{name} preprocessed"));
        same_image(&actual.notehead, &expected.notehead, &format!("{name} notehead"));
        same_image(&actual.symbols, &expected.symbols, &format!("{name} symbols"));
        same_image(&actual.staff, &expected.staff, &format!("{name} staff"));
        same_image(&actual.clefs_keys, &expected.clefs_keys, &format!("{name} clefs_keys"));
        same_image(&actual.stems_rest, &expected.stems_rest, &format!("{name} stems_rest"));
    });
}

/// The recorded symbols, with the staff fragments before and after they were broken up.
fn recorded_symbols(page: &Path) -> (PredictedSymbols, Vec<RotatedBoundingBox>) {
    let stage = Stage::load(page, "symbols");
    let names = ["noteheads", "staff_fragments", "clefs_keys", "stems_rest", "bar_lines"];
    let [noteheads, staff_fragments, clefs_keys, stems_rest, bar_lines] =
        stage.record("predicted").fields("PredictedSymbols", names);
    let symbols = PredictedSymbols {
        noteheads: noteheads.list(ellipse),
        staff_fragments: staff_fragments.list(rotated_box),
        clefs_keys: clefs_keys.list(rotated_box),
        stems_rest: stems_rest.list(rotated_box),
        bar_lines: bar_lines.list(rotated_box),
    };
    (symbols, stage.record("staffFragments").list(rotated_box))
}

fn same_boxes(actual: &[RotatedBoundingBox], expected: &[RotatedBoundingBox], what: &str) -> usize {
    assert_all(actual, expected, what, |a, b, what| assert_box(a, b, 0.0, what));
    actual.len()
}

#[test]
#[ignore = "needs recordings of private photos"]
fn predicts_symbols_like_homr() {
    let counts = on_all_pages(|page| {
        let name = page.display();
        let (expected, broken) = recorded_symbols(page);
        let actual = predict_symbols(&filtered(page));
        assert_all(&actual.noteheads, &expected.noteheads, &format!("{name} noteheads"), |a, b, what| {
            assert_box(a, b, 0.0, what)
        });
        let same = |a: &[_], b: &[_], what| same_boxes(a, b, &format!("{name} {what}"));
        actual.noteheads.len()
            + same(&actual.staff_fragments, &expected.staff_fragments, "staff fragments")
            + same(&actual.clefs_keys, &expected.clefs_keys, "clefs and keys")
            + same(&actual.stems_rest, &expected.stems_rest, "stems and rests")
            + same(&actual.bar_lines, &expected.bar_lines, "bar lines")
            + same(&break_wide_fragments(expected.staff_fragments), &broken, "broken fragments")
    });
    println!("{} boxes on {} pages", counts.iter().sum::<usize>(), counts.len());
}

fn assert_notehead_with_stem(actual: &NoteheadWithStem, expected: Record, what: &str) {
    let [notehead, stem_box, direction] = expected.fields("NoteheadWithStem", ["notehead", "stem", "stem_direction"]);
    let (expected_stem, stem_direction) = stem(stem_box, direction);
    assert_box(&actual.notehead, &ellipse(notehead), 0.0, what);
    assert_eq!(actual.stem_direction, stem_direction, "{what} stem direction");
    assert_eq!(actual.stem.is_some(), expected_stem.is_some(), "{what} has a stem");
    if let (Some(a), Some(b)) = (&actual.stem, &expected_stem) {
        assert_box(a, b, 0.0, &format!("{what} stem"));
    }
}

#[test]
#[ignore = "needs recordings of private photos"]
fn finds_staffs_like_homr() {
    let counts = on_all_pages(|page| {
        let name = page.display();
        let (mut symbols, broken) = recorded_symbols(page);
        symbols.staff_fragments = broken;
        let expected = Stage::load(page, "staffs");

        let noteheads = combine_noteheads_with_stems(&symbols.noteheads, &symbols.stems_rest);
        let what = format!("{name} noteheads");
        assert_all(&noteheads, &expected.record("noteheadsWithStems").items(), &what, |a, b, what| {
            assert_notehead_with_stem(a, *b, what)
        });
        let bar_lines = find_bar_lines(&noteheads, &symbols).unwrap();
        same_boxes(&bar_lines, &expected.record("barLineBoxes").list(rotated_box), &format!("{name} bar lines"));

        let staffs = staffs_from_symbols(&filtered(page), &symbols).unwrap();
        let recorded = expected.record("staffs").list(staff);
        assert_all(&staffs, &recorded, &format!("{name} staffs"), |a, b, what| assert_staff(a, b, 0.0, what));
        let notes: Vec<_> = staffs.iter().flat_map(|s| s.get_notes()).collect();
        assert_all(&notes, &expected.record("notes").list(note), &format!("{name} notes"), |a, b, what| {
            assert_note(a, b, 0.0, what)
        });
        (staffs.len(), staffs.iter().map(|s| s.symbols.len()).sum::<usize>())
    });
    println!("staffs and their symbols on each page: {counts:?}");
}
