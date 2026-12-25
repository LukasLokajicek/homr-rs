//! Reads pages which are not piano music, from the picture over homr's masks to the MusicXML, with the networks'
//! answers replayed from recordings of native homr. Made by tools/make_other_pages.py.
mod common;
mod recorded;
use common::image;
use homr_core::xml::Element;
use homr_core::{read_page, Monitor, PageInfo, ReadOptions, StepPicture};
use homr_testdata::Stage;
use recorded::{finish, Recorded};
use std::cell::RefCell;
use std::path::Path;

/// Keeps the pictures of the steps.
#[derive(Default)]
struct Album(RefCell<Vec<StepPicture>>);

impl Monitor for Album {
    fn wants_pictures(&self) -> bool {
        true
    }

    fn picture(&self, picture: StepPicture) {
        self.0.borrow_mut().push(picture);
    }
}

fn read(name: &str) -> (Element, PageInfo, Recorded) {
    read_watched(name, &())
}

/// Reads a page, which must give homr's MusicXML.
fn read_watched(name: &str, monitor: &impl Monitor) -> (Element, PageInfo, Recorded) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pages").join(name);
    let networks = Recorded::new(&folder);
    let picture = image(Stage::load(&folder, "prepare").array("input"));
    let (xml, info) = finish(read_page(&picture, &networks, monitor, ReadOptions { straighten: false }, &[])).unwrap();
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
fn shows_each_step_and_the_staffs_in_the_order_they_are_read_in() {
    let album = Album::default();
    let (_, _, networks) = read_watched("quartet", &album);
    let pictures = album.0.into_inner();
    use homr_core::Stage::*;
    assert_eq!(pictures.iter().map(|p| p.stage).collect::<Vec<_>>(), [Prepare, Segmentation, Staffs]);
    let sizes: Vec<_> = pictures.iter().filter_map(|p| p.image.as_ref()).map(|i| (i.width, i.height)).collect();
    assert!(sizes.len() == 2 && sizes[0] == sizes[1] && sizes[0].0.max(sizes[0].1) == 1200, "{sizes:?}");
    // Coloured symbols on white.
    let symbols = pictures[1].image.as_ref().unwrap();
    assert!(symbols.data.chunks_exact(3).any(|p| p[0] != p[2]) && symbols.data.contains(&255));

    let staffs = &pictures[2].staffs;
    assert_eq!(staffs.len(), networks.staffs_read.get());
    // Both lines of the first violin, then those of the second.
    assert!(staffs[0].top < staffs[2].top && staffs[2].top < staffs[1].top && staffs[1].top < staffs[3].top);
    assert!(staffs.iter().all(|s| 0.0 < s.top && s.top < s.bottom && s.bottom < 1.0 && s.left < s.right));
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
