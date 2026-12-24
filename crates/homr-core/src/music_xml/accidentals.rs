//! homr/music_xml/accidentals.py: printed accidentals, from the sounding pitches of the model.
use super::mapping::alter_to_accidental;
use super::model::{ItemKind, Measure, Part};
use std::collections::{HashMap, HashSet};

fn key_signature_alter(fifths: i32, step: char) -> i32 {
    let order = if fifths > 0 { "FCGDAEB" } else { "BEADGCF" };
    let is_altered = order.chars().take(fifths.unsigned_abs() as usize).any(|s| s == step);
    if is_altered {
        fifths.signum()
    } else {
        0
    }
}

/// Adds printed signs to the notes, without changing sounding pitches.
pub fn add_accidentals(part: &mut Part) {
    let mut fifths = 0;
    for measure in &mut part.measures {
        for item in &measure.items {
            if let ItemKind::Key { fifths: new } = item.kind {
                fifths = new;
            }
        }
        add_measure_accidentals(measure, fifths);
    }
}

/// A sign holds until the end of the measure for its staff, step and octave.
fn add_measure_accidentals(measure: &mut Measure, fifths: i32) {
    // A note tied into the first measure of a new line restates its sign.
    let new_line = measure.new_systems > 0;
    let mut active = HashMap::new();
    let mut printed = HashSet::new();
    let mut notes: Vec<_> = measure.notes.iter_mut().collect();
    // Grace notes share the onset of the note they precede, but sound first.
    notes.sort_by_key(|n| (n.start, !n.is_grace));
    for note in notes {
        let Some(pitch) = &note.pitch else { continue };
        if note.ties.contains(&"stop") && !(new_line && note.start == 0) {
            continue;
        }
        let key = (note.staff, pitch.step, pitch.octave.clone());
        let alter = pitch.alter.unwrap_or(0);
        if alter != active.get(&key).copied().unwrap_or_else(|| key_signature_alter(fifths, pitch.step)) {
            // Two voices on the same note at the same time share one sign.
            let unison = (note.start, key.clone(), alter);
            if note.is_grace || !printed.contains(&unison) {
                note.accidental = Some(alter_to_accidental(alter));
                if !note.is_grace {
                    printed.insert(unison);
                }
            }
        }
        active.insert(key, alter);
    }
}

/// homr's tests/test_accidentals.py. tests/homr_tests.rs has those which go through the whole generator.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::music_xml::model::{Item, Note, Pitch};

    fn note(alter: i32, start: i64) -> Note {
        let pitch = Some(Pitch { step: 'F', octave: "4".into(), alter: Some(alter) });
        Note { staff: 1, voice: 1, pitch, start, duration: Some(4), ..Default::default() }
    }

    fn with_step(step: char, note: Note) -> Note {
        Note { pitch: note.pitch.map(|p| Pitch { step, ..p }), ..note }
    }

    fn printed(fifths: i32, measures: Vec<Vec<Note>>) -> Vec<Option<&'static str>> {
        let measures = measures.into_iter().map(|notes| Measure { notes, ..Measure::new(1) }).collect();
        let mut part = Part { has_two_staves: true, measures, divisions: 4 };
        part.measures[0].items.push(Item { time: 0, kind: ItemKind::Key { fifths } });
        add_accidentals(&mut part);
        part.measures.iter().flat_map(|m| &m.notes).map(|n| n.accidental).collect()
    }

    #[test]
    fn the_key_goes_on_but_signs_end_with_the_measure() {
        let signs = printed(1, vec![vec![note(1, 0), note(0, 4), note(0, 8)], vec![note(1, 0), note(0, 4)]]);
        assert_eq!(signs, [None, Some("natural"), None, None, Some("natural")]);
    }

    #[test]
    fn signs_hold_for_one_staff_and_octave() {
        let mut higher = note(0, 4);
        higher.pitch.as_mut().unwrap().octave = "5".into();
        let lower_staff = Note { staff: 2, ..note(0, 8) };
        let signs = printed(0, vec![vec![note(1, 0), higher, lower_staff, note(1, 12), note(0, 16)]]);
        assert_eq!(signs, [Some("sharp"), None, None, None, Some("natural")]);
    }

    #[test]
    fn two_voices_on_one_note_share_the_sign() {
        assert_eq!(printed(0, vec![vec![note(-1, 0), Note { voice: 2, ..note(-1, 0) }]]), [Some("flat"), None]);
    }

    #[test]
    fn voices_are_read_in_the_order_they_sound() {
        let signs = printed(0, vec![vec![with_step('G', note(0, 0)), note(1, 4), Note { voice: 2, ..note(1, 0) }]]);
        assert_eq!(signs, [None, None, Some("sharp")]);
    }

    #[test]
    fn a_tied_note_does_not_set_the_sign_of_the_next_measure() {
        let start = Note { ties: vec!["start"], ..note(1, 0) };
        let stop = Note { ties: vec!["stop"], ..note(1, 0) };
        assert_eq!(printed(0, vec![vec![start], vec![stop, note(1, 4)]]), [Some("sharp"), None, Some("sharp")]);
    }

    #[test]
    fn the_notes_of_a_chord_sound_at_the_same_time() {
        let chord = [with_step('D', note(0, 0)), Note { is_chord: true, ..note(1, 0) }];
        let signs = printed(0, vec![[&chord[..], &[Note { voice: 2, ..note(1, 0) }]].concat()]);
        assert_eq!(signs, [None, Some("sharp"), None]);
    }

    #[test]
    fn a_grace_note_sets_the_sign_before_the_note_it_precedes() {
        let grace = Note { is_grace: true, duration: None, ..note(1, 0) };
        assert_eq!(printed(0, vec![vec![note(0, 0), grace]]), [Some("natural"), Some("sharp")]);
    }
}
