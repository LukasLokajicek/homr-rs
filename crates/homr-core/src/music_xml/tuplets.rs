//! homr/music_xml/tuplets.py: where tuplets start and stop, for each voice once the voices are final.
use super::model::{Measure, Note, Part};
use crate::fraction::Fraction;
use std::collections::BTreeMap;

/// A chord of a run of tuplet chords.
struct TupletChord {
    /// Its notes that belong to the tuplet, by their places in the measure.
    notes: Vec<usize>,
    /// In whole notes.
    start: Fraction,
    duration: Fraction,
}

/// A tuplet ends with the chord which ends on the beat grid again, e.g. after three eighth triplets or a quarter and an
/// eighth triplet. Counting by time rather than by notes keeps a voice in phase whose tuplet begins with a rest in
/// another voice.
pub fn mark_tuplets(part: &mut Part) {
    let whole = 4 * part.divisions;
    if whole <= 0 {
        return;
    }
    for measure in &mut part.measures {
        let mut by_voice: BTreeMap<i32, Vec<_>> = BTreeMap::new();
        for chord in measure.chords() {
            let first = &measure.notes[chord.start];
            if !first.is_grace {
                by_voice.entry(first.voice).or_default().push(chord);
            }
        }
        for mut chords in by_voice.into_values() {
            chords.sort_by_key(|chord| measure.notes[chord.start].start);
            let (mut run, mut run_format) = (Vec::new(), None);
            for chord in chords {
                let start = Fraction::new(measure.notes[chord.start].start, whole);
                let notes: Vec<usize> = chord.filter(|&i| measure.notes[i].time_modification.is_some()).collect();
                let first: Option<&Note> = notes.first().map(|&i| &measure.notes[i]);
                let format = first.and_then(|n| n.time_modification);
                let duration = Fraction::new(first.and_then(|n| n.duration).unwrap_or(0), whole);
                if format != run_format {
                    mark_run(measure, &std::mem::take(&mut run));
                }
                run_format = format;
                if format.is_some() {
                    run.push(TupletChord { notes, start, duration });
                }
            }
            mark_run(measure, &run);
        }
    }
}

/// Splits consecutive tuplet chords into tuplets. A tuplet ends once its own notes add up to a duration without a
/// tuplet, e.g. three eighth triplets or a quarter and an eighth triplet. That keeps working if an earlier note has a
/// wrong length. If that leaves notes over, e.g. if the tuplet starts with a rest in another voice, a tuplet ends where
/// it reaches the beat grid instead. Notes left over form an incomplete tuplet.
fn mark_run(measure: &mut Measure, run: &[TupletChord]) {
    let by_length = split(run, |total, _| total);
    let by_grid = split(run, |_, end| end);
    let (mut tuplets, left_over) = if by_length.1 <= by_grid.1 { by_length } else { by_grid };
    if left_over > 0 {
        tuplets.push((run.len() - left_over, run.len() - 1));
    }
    for (first, last) in tuplets {
        for (chord, kind) in [(first, "start"), (last, "stop")] {
            for &i in &run[chord].notes {
                measure.notes[i].tuplets.push(kind);
            }
        }
    }
}

/// The first and last chord of the complete tuplets, and how many chords are left over at the end. `measure` chooses
/// between the length of a tuplet so far and the time where it ends.
fn split(run: &[TupletChord], measure: impl Fn(Fraction, Fraction) -> Fraction) -> (Vec<(usize, usize)>, usize) {
    let mut tuplets = Vec::new();
    let (mut first, mut total) = (0, Fraction::ZERO);
    for (i, chord) in run.iter().enumerate() {
        total = total + chord.duration;
        // A power of two: on the beat grid.
        if measure(total, chord.start + chord.duration).denominator().count_ones() == 1 {
            tuplets.push((first, i));
            (first, total) = (i + 1, Fraction::ZERO);
        }
    }
    (tuplets, run.len() - first)
}
