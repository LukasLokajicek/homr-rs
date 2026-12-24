//! Reads pages which are not piano music, from the picture over homr's masks to the MusicXML, with the networks'
//! answers replayed from recordings of native homr. Made by tools/make_other_pages.py.
mod common;
mod recorded;
use common::image;
use homr_core::xml::Element;
use homr_core::{read_page, PageInfo, ReadOptions};
use homr_testdata::Stage;
use recorded::{finish, Recorded};
use std::path::Path;

/// Reads a page, which must give homr's MusicXML.
fn read(name: &str) -> (Element, PageInfo, Recorded) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pages").join(name);
    let networks = Recorded::new(&folder);
    let picture = image(Stage::load(&folder, "prepare").array("input"));
    let (xml, info) = finish(read_page(&picture, &networks, &(), ReadOptions { straighten: false }, &[])).unwrap();
    networks.assert_all_read();
    let expected = Stage::load(&folder, "pageXml").record("xml").field("xml").str().to_string();
    assert!(xml.serialize(false) == expected, "{name}: another MusicXML");
    (xml, info, networks)
}

fn count(xml: &Element, name: &str) -> usize {
    xml.iter(name).len()
}

#[test]
fn reads_a_quartet() {
    let (xml, info, networks) = read("quartet");
    assert_eq!((count(&xml, "part"), info.staves, info.lines.len()), (4, 8, 2));
    assert_eq!((networks.staffs_read.get(), networks.numbers_read.get()), (8, 2));
    assert!(count(&xml, "note") > 100);
}

#[test]
fn fills_a_hidden_violin_with_rests() {
    let (xml, info, networks) = read("hidden");
    // Violin and piano in four systems: twelve staffs, but the violin is missing in one.
    assert_eq!((count(&xml, "part"), info.staves, info.lines.len()), (2, 11, 4));
    assert_eq!(networks.staffs_read.get(), 7);
    let rests = xml.iter("rest").iter().filter(|rest| rest.get("measure") == Some("yes")).count();
    assert!(rests >= 5, "{rests} measures of rest");
}

#[test]
fn reads_rests_of_several_measures_and_asks_about_pieces() {
    let (xml, info, networks) = read("rests");
    assert_eq!((count(&xml, "part"), info.staves, info.lines.len()), (1, 6, 6));
    assert!(networks.pieces_read.get() > 0 && networks.numbers_read.get() > 0);
    assert!(count(&xml, "multiple-rest") > 0);
}
