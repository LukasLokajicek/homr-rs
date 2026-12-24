//! Reads the staffs of the recorded pages, with the networks' answers replayed from the recordings of native homr.
mod common;
mod recorded;
use common::*;
use homr_core::model::{MultiStaff, Staff};
use homr_core::point_mapping::{chain, undo_crop, undo_resize, PointMapping};
use homr_core::staff_parsing::{assign_voices, join_voices, parse_staffs, prepare_staff_image, Readings};
use homr_core::staff_regions::StaffRegions;
use homr_core::transformer::vocabulary::EncodedSymbol;
use homr_core::Image;
use homr_testdata::Stage;
use recorded::{finish, Recorded};
use std::path::Path;

/// The page as homr reads it.
struct Page {
    systems: Vec<MultiStaff>,
    gray: Image,
}

fn page(folder: &Path) -> Page {
    let repaired = Stage::load(folder, "repaired");
    let filtered = Stage::load(folder, "filtered");
    Page {
        systems: repaired.record("multiStaffs").list(multi_staff),
        gray: input_predictions(filtered.record("predictions")).preprocessed,
    }
}

/// The staffs in the order in which homr reads them. All recorded pages have one staff in each system.
fn staffs_in_order(systems: &[MultiStaff]) -> Vec<&Staff> {
    systems.iter().map(|s| if let [staff] = &s.staffs[..] { &**staff } else { panic!("another order") }).collect()
}

#[test]
#[ignore = "needs recordings of private photos"]
fn prepares_staff_images_like_homr() {
    let counts = on_all_pages(|folder| {
        let page = page(folder);
        let recorded = Stage::load(folder, "staffImages");
        let images = recorded.record("image").list(|r| image(r.array()));
        let expected = recorded.record("staff").list(staff);
        let (systems, _) = assign_voices(&page.systems);
        let staffs = staffs_in_order(&systems);
        assert_eq!((staffs.len(), staffs.len()), (images.len(), expected.len()));
        let regions = StaffRegions::new(&systems);
        let (mut off, mut largest) = (0, 0);
        for (i, staff) in staffs.iter().enumerate() {
            let what = format!("{} staff {i}", folder.display());
            let prepared = prepare_staff_image(staff, &page.gray, &regions).unwrap();
            assert_eq!((prepared.image.width, prepared.image.height), (images[i].width, images[i].height));
            for (a, b) in prepared.image.data.iter().zip(&images[i].data) {
                off += (a != b) as usize;
                largest = largest.max(a.abs_diff(*b));
            }
            assert_staff(&prepared.staff, &expected[i], 1e-9, &what);
        }
        println!("{}: {} staffs, {off} pixels differ, by up to {largest}", folder.display(), staffs.len());
        (staffs.len(), off, largest)
    });
    assert!(counts.iter().map(|c| c.0).sum::<usize>() > 50);
    assert!(counts.iter().all(|c| c.1 == 0));
}

#[test]
#[ignore = "needs recordings of private photos"]
fn reads_pages_like_homr() {
    let symbols = on_all_pages(|folder| {
        let page = page(folder);
        let recorded = Stage::load(folder, "staffImages");
        let prepared = Stage::load(folder, "prepare");
        let networks = Recorded::new(folder);
        let (height, width, _) = prepared.array("autocrop").image_shape();
        let top_left = prepared.record("topLeft").pair();
        let steps: Vec<PointMapping> = vec![
            Box::new(undo_resize((width, height), (page.gray.width, page.gray.height))),
            Box::new(undo_crop(top_left.0, top_left.1)),
        ];
        let actual = finish(parse_staffs(&page.systems, &page.gray, &networks, chain(steps))).unwrap();
        networks.assert_all_read();
        let parsed = recorded.record("parsed").items();
        // The recording keeps one result per page.
        let expected: Vec<Vec<EncodedSymbol>> = parsed.iter().map(|voice| voice.list(encoded_symbol)).collect();
        assert_all(&actual, &expected, &format!("{} voice", folder.display()), |a, b, what| {
            assert_all(a, b, &format!("{what} symbol"), |a, b, what| assert_encoded_symbol(a, b, 1e-6, what));
        });
        let located = actual.iter().flatten().filter(|s| s.image_coordinates.is_some()).count();
        println!("{}: {} symbols", folder.display(), actual.iter().map(Vec::len).sum::<usize>());
        (located, networks.numbers.len())
    });
    let located: usize = symbols.iter().map(|s| s.0).sum();
    println!("{located} symbols with coordinates");
    assert!(located > 4000);
    assert!(symbols.iter().any(|s| s.1 > 0), "no numbers were read");
}

/// All recorded staffs are grand staffs. Taken for single ones, they must lose the lower staff.
#[test]
#[ignore = "needs recordings of private photos"]
fn leaves_out_the_lower_staff_of_single_staffs() {
    let folder = &homr_testdata::recorded_pages()[0];
    let mut page = page(folder);
    for staff in page.systems.iter_mut().flat_map(|s| &mut s.staffs) {
        std::sync::Arc::make_mut(staff).is_grandstaff = false;
    }
    let recorded = Stage::load(folder, "staffImages");
    let mut networks = Recorded::new(folder);
    networks.numbers.clear();
    let actual = finish(parse_staffs(&page.systems, &page.gray, &networks, |p| p)).unwrap();
    let mut readings = Readings::new();
    let mut lower = 0;
    for (system, symbols) in recorded.record("decoded").items().iter().enumerate() {
        let mut symbols = symbols.list(encoded_symbol);
        let all = symbols.len();
        symbols.retain(|s| !s.position.starts_with("lower"));
        lower += all - symbols.len();
        readings.insert((system, 0), symbols);
    }
    let expected = join_voices(&readings, &vec![vec![0]; page.systems.len()], &[false]);
    let notes = |voices: &[Vec<EncodedSymbol>]| -> Vec<String> {
        voices.iter().flatten().filter(|s| s.rhythm.starts_with("note")).map(|s| s.to_string()).collect()
    };
    assert_eq!(notes(&actual), notes(&expected));
    assert!(lower > 100 && notes(&actual).len() > 100);
}
