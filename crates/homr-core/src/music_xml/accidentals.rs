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
