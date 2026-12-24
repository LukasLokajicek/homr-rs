//! homr/relieur.py, based on relieur (https://github.com/papoteur-mga/relieur, Apache-2.0): joins the MusicXML of pages
//! into one piece.
use crate::xml::{parse, Element};
use crate::Error;

/// The texts of some children, the last one of each tag. The outer None is for a missing child.
type Texts<const N: usize> = [Option<Option<String>>; N];

fn texts<const N: usize>(element: &Element, tags: [&str; N]) -> Texts<N> {
    tags.map(|tag| element.find_all(tag).last().map(|child| child.text.clone()))
}

/// relieur means to compare the line of a clef too, but reads its sign twice.
fn clef_attributes(clef: &Element) -> Texts<2> {
    texts(clef, ["sign", "clef-octave-change"])
}

fn time_attributes(time: &Element) -> Texts<4> {
    texts(time, ["beats", "beat-type", "interchangeable", "senza-misura"])
}

fn key_attributes(key: &Element) -> Texts<3> {
    texts(key, ["fifths", "key-alter", "mode"])
}

/// What a part has said last. As in relieur, divisions without text are the same as none.
#[derive(Default)]
struct InForce {
    divisions: Option<String>,
    key: Option<Texts<3>>,
    time: Option<Texts<4>>,
    clef: Option<Texts<2>>,
}

impl InForce {
    fn update(&mut self, measure: &Element) {
        for child in measure.find_all("attributes").flat_map(|a| &a.children) {
            match child.tag.as_ref() {
                "divisions" => self.divisions = child.text.clone(),
                "key" => self.key = Some(key_attributes(child)),
                "time" => self.time = Some(time_attributes(child)),
                "clef" => self.clef = Some(clef_attributes(child)),
                _ => {}
            }
        }
    }

    /// Whether a child of `attributes` only repeats what is in force.
    fn has(&self, child: &Element) -> bool {
        match child.tag.as_ref() {
            "divisions" => self.divisions == child.text,
            "key" => self.key == Some(key_attributes(child)),
            "time" => self.time == Some(time_attributes(child)),
            "clef" => self.clef == Some(clef_attributes(child)),
            _ => false,
        }
    }
}

/// The pages' parts joined in order, measures renumbered, and repeated divisions, keys, times and clefs left out.
/// Parts that the first page doesn't have are lost, as in homr.
pub fn process_concat(pages: &[Element]) -> Result<Element, Error> {
    // homr writes the pages to files and reads them back, which removes the comments.
    let mut pages = pages.iter().map(|page| parse(&page.serialize(false)));
    let mut main = pages.next().ok_or(Error::NoStaffs)??;
    let mut parts: Vec<&mut Element> = main.children.iter_mut().filter(|c| c.tag == "part").collect();
    let mut in_force: Vec<InForce> = parts
        .iter()
        .map(|part| {
            let mut in_force = InForce::default();
            part.find_all("measure").for_each(|measure| in_force.update(measure));
            in_force
        })
        .collect();
    for page in pages {
        let new_parts = page?.children.into_iter().filter(|c| c.tag == "part");
        for ((part, in_force), new_part) in parts.iter_mut().zip(&mut in_force).zip(new_parts) {
            let length = part.find_all("measure").count() as i64;
            for mut measure in new_part.children.into_iter().filter(|c| c.tag == "measure") {
                let number: i64 = measure
                    .get("number")
                    .and_then(|n| n.trim().parse().ok())
                    .ok_or_else(|| Error::Unreadable("a measure has no number".into()))?;
                if number == 1 {
                    for attributes in measure.children.iter_mut().filter(|c| c.tag == "attributes") {
                        attributes.children.retain(|child| !in_force.has(child));
                    }
                }
                measure.set("number", number + length);
                in_force.update(&measure);
                part.children.push(measure);
            }
        }
    }
    Ok(main)
}
