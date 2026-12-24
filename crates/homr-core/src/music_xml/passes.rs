//! homr/music_xml/passes.py: completes the model after all tokens are laid out.
use super::accidentals::add_accidentals;
use super::builder::xml_voice;
use super::mapping::beams_per_type;
use super::model::{Measure, Note, Part};
use super::tuplets::mark_tuplets;
use crate::fraction::Fraction;
use crate::transformer::vocabulary::Token;
use std::collections::HashMap;
use std::ops::Range;

/// All passes over one part, in homr's order.
pub fn complete(part: &mut Part) {
    part.measures.iter_mut().filter(|m| !m.is_rest_filler).for_each(rebalance_voices);
    convert_ties(part);
    add_accidentals(part);
    part.measures.iter_mut().for_each(add_stems);
    convert_beams(part);
    mark_tuplets(part);
}

/// Stable, non-overlapping voices for each staff of a measure.
fn rebalance_voices(measure: &mut Measure) {
    let notes = &mut measure.notes;
    let mut events: Vec<Range<usize>> = Vec::new();
    for (i, note) in notes.iter().enumerate() {
        let what = |n: &Note| (n.staff, n.start, n.end());
        match events.last_mut().filter(|e| note.is_chord && what(&notes[e.start]) == what(note)) {
            Some(event) => event.end = i + 1,
            None => events.push(i..i + 1),
        }
    }
    events.sort_by_key(|e| (notes[e.start].staff, notes[e.start].start, notes[e.start].end()));
    let mut staff = 0;
    let mut active: Vec<(i64, usize)> = Vec::new(); // end and voice
    for event in events {
        let first = &notes[event.start];
        if first.staff != staff {
            staff = first.staff;
            active.clear();
        }
        active.retain(|&(end, _)| end > first.start);
        let is_free = |voice: &usize| active.iter().all(|(_, used)| used != voice);
        // The second voice of the model (e.g. upper2) prefers the second voice.
        let preferred = if first.is_second_voice() { 2 } else { 1 };
        let voice = std::iter::once(preferred).chain(1..).find(is_free).expect("few voices are used");
        active.push((first.end(), voice));
        for note in &mut notes[event] {
            note.voice = xml_voice(staff, voice - 1);
        }
    }
}

/// A chord: its measure and its notes there.
type Event = (usize, Range<usize>);

/// The model learns slurs and ties as one class, so a tie reaches us as a slur. A slur is a tie when it joins a chord
/// to the next chord of its own voice and both notes have the same pitch. Ties cross barlines, so this runs over the
/// part.
fn convert_ties(part: &mut Part) {
    let mut previous: HashMap<(i32, i32), Event> = HashMap::new();
    for m in 0..part.measures.len() {
        for chord in part.measures[m].chords() {
            let first = &part.measures[m].notes[chord.start];
            let before = previous.insert((first.staff, first.voice), (m, chord.clone()));
            if let Some(before) = before {
                tie_event(part, before, (m, chord));
            }
        }
    }
}

/// Each slurred note looks for its own pitch in the next chord: the model marks the notehead which the curve touches,
/// not the whole chord.
fn tie_event(part: &mut Part, (m_before, before): Event, (m_after, after): Event) {
    let slur = |note: &Note, kind: &str| note.slurs.iter().position(|s| s.kind == kind);
    let mut is_tied = false;
    for i in before.clone() {
        let start_note = &part.measures[m_before].notes[i];
        let (Some(begin), Some(pitch)) = (slur(start_note, "start"), &start_note.pitch) else { continue };
        let held = after.clone().find_map(|j| {
            let stop_note = &part.measures[m_after].notes[j];
            let end = slur(stop_note, "stop").filter(|_| stop_note.pitch.as_ref() == Some(pitch))?;
            Some((j, end))
        });
        if let Some((j, end)) = held {
            part.measures[m_before].notes[i].slurs.remove(begin);
            part.measures[m_after].notes[j].slurs.remove(end);
            part.measures[m_before].notes[i].ties.insert(0, "start");
            part.measures[m_after].notes[j].ties.insert(0, "stop");
            is_tied = true;
        }
    }
    if !is_tied || before.len() < 2 || after.len() < 2 {
        return;
    }
    // A tied chord is engraved with a tie on every held notehead.
    for i in before {
        let start_note = &part.measures[m_before].notes[i];
        let Some(pitch) = &start_note.pitch else { continue };
        let after_notes = &part.measures[m_after].notes;
        let Some(j) = after.clone().rev().find(|&j| after_notes[j].pitch.as_ref() == Some(pitch)) else { continue };
        if !start_note.ties.contains(&"start") && !after_notes[j].ties.contains(&"stop") {
            part.measures[m_before].notes[i].ties.insert(0, "start");
            part.measures[m_after].notes[j].ties.insert(0, "stop");
        }
    }
}

/// Where a staff has two voices in a measure, the first has stems up, the second down.
fn add_stems(measure: &mut Measure) {
    for staff in [1, 2] {
        let mut on_staff: Vec<_> = measure.notes.iter_mut().filter(|n| n.staff == staff && !n.is_rest()).collect();
        let has = |second: bool| on_staff.iter().any(|n| n.position.is_some() && n.is_second_voice() == second);
        if has(true) && has(false) {
            for note in &mut on_staff {
                note.stem = Some(if note.is_second_voice() { "down" } else { "up" });
            }
        }
    }
}

struct BeamEvent {
    measure: usize,
    notes: Range<usize>,
    position: Token,
    staff: i32,
    voice: i32,
    is_grace: bool,
    /// How many beams its duration has.
    beams: usize,
    state: Option<&'static str>,
    /// Measure and time within it.
    start: (usize, i64),
    end: (usize, i64),
}

/// Beams being drawn, each by the position and kind of the notes that started it.
struct OpenGroup {
    position: Token,
    is_grace: bool,
    events: Vec<BeamEvent>,
}

/// Turns the primary beam states into complete beams. Groups are formed for each position of the model rather than each
/// voice; rests don't interrupt a group and it can cross a barline. A beam which continues on the other staff joins the
/// open group there. Secondary beams and hooks follow from the durations.
fn convert_beams(part: &mut Part) {
    let mut open: Vec<OpenGroup> = Vec::new();
    let mut groups: Vec<Vec<BeamEvent>> = Vec::new();
    for event in beam_events(part) {
        let own = open.iter().position(|g| g.position == event.position && g.is_grace == event.is_grace);
        if event.state.is_none() || event.beams == 0 {
            groups.extend(own.map(|i| open.remove(i).events));
            continue;
        }
        let ends = event.state == Some("end");
        let begins = event.state == Some("begin");
        let group = match own {
            Some(i) if begins => {
                groups.push(open.remove(i).events);
                None
            }
            None if !begins => cross_staff_group(&open, &event),
            _ => own,
        };
        let group = group.unwrap_or_else(|| {
            open.push(OpenGroup { position: event.position.clone(), is_grace: event.is_grace, events: Vec::new() });
            open.len() - 1
        });
        open[group].events.push(event);
        if ends {
            groups.push(open.remove(group).events);
        }
    }
    groups.extend(open.into_iter().map(|g| g.events));
    for group in groups.iter().filter(|g| g.len() >= 2) {
        join_voice(part, group);
        write_beams(part, group);
    }
}

/// A beam is drawn within one voice. A beam across staves belongs to the voice of the staff with most of its notes, the
/// notes on the other staff are cross-staff notes. On a tie it's the lower staff, so that a passage of such beams keeps
/// one voice.
fn join_voice(part: &mut Part, group: &[BeamEvent]) {
    let on = |staff: i32| group.iter().filter(move |e| e.staff == staff);
    let main = if on(2).count() >= on(1).count() { 2 } else { 1 };
    let voice = on(main).next().expect("most events are on it").voice;
    for event in group {
        for note in &mut part.measures[event.measure].notes[event.notes.clone()] {
            note.voice = voice;
        }
    }
}

fn beam_events(part: &Part) -> Vec<BeamEvent> {
    let mut events = Vec::new();
    for (m, measure) in part.measures.iter().enumerate() {
        for notes in measure.chords() {
            let first = &measure.notes[notes.start];
            let Some(position) = first.position.clone().filter(|_| !first.is_rest()) else { continue };
            events.push(BeamEvent {
                measure: m,
                position,
                staff: first.staff,
                voice: first.voice,
                is_grace: first.is_grace,
                beams: first.kind.map_or(0, beams_per_type),
                state: measure.notes[notes.clone()].iter().find_map(|n| n.beam_state),
                start: (m, first.start),
                end: (m, first.end()),
                notes,
            });
        }
    }
    events.sort_by_key(|e| e.start);
    events
}

/// The open group on the other staff which the event can continue, if there is one.
fn cross_staff_group(open: &[OpenGroup], event: &BeamEvent) -> Option<usize> {
    // The other staff is the staff of the group's first note: its last one can be on this staff already, joined from
    // here.
    let can_continue = |g: &OpenGroup| {
        g.is_grace == event.is_grace
            && g.events.first().is_some_and(|first| first.staff != event.staff)
            && g.events.last().is_some_and(|last| last.end <= event.start)
    };
    let mut candidates = (0..open.len()).filter(|&i| can_continue(&open[i]));
    candidates.next().filter(|_| candidates.next().is_none())
}

fn write_beams(part: &mut Part, group: &[BeamEvent]) {
    for (i, event) in group.iter().enumerate() {
        for level in 1..=event.beams {
            let has_previous = i > 0 && group[i - 1].beams >= level;
            let has_next = group.get(i + 1).is_some_and(|next| next.beams >= level);
            let beam = match (has_previous, has_next) {
                (true, true) => "continue",
                (true, false) => "end",
                (false, true) => "begin",
                (false, false) if i == 0 => "forward hook",
                (false, false) => "backward hook",
            };
            part.measures[event.measure].notes[event.notes.start].beams.push((level, beam));
        }
    }
}

/// A part with nothing in its first measure gets a whole-measure rest there. If another part has a shorter first
/// measure, it's a pickup and the rest has to be as short. A first measure without any notes or rests gets such a rest
/// too.
pub fn shorten_measure_rests_in_pickup(parts: &mut [Part]) {
    let plays = |p: &&Part| p.measures[0].notes.iter().any(|n| !n.is_rest());
    let played = parts.iter().filter(plays).map(|p| Fraction::new(p.measures[0].end(), p.divisions)).max();
    let Some(pickup) = played else { return };
    for part in parts {
        let duration = (pickup * Fraction::from(part.divisions)).trunc().max(1);
        let staves = part.staves();
        let measure = &mut part.measures[0];
        if measure.notes.is_empty() {
            measure.notes.extend(staves.map(|staff| Note {
                staff,
                voice: xml_voice(staff, 0),
                is_measure_rest: true,
                duration: Some(duration),
                ..Default::default()
            }));
        } else if measure.notes.iter().all(|n| n.is_measure_rest)
            && Fraction::new(measure.end(), part.divisions) > pickup
        {
            measure.notes.iter_mut().for_each(|note| note.duration = Some(duration));
        }
    }
}

/// homr's tests/test_music_xml_generator.py.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::music_xml::model::Pitch;

    fn note(staff: i32, start: i64, duration: i64) -> Note {
        Note { staff, voice: 1, start, duration: Some(duration), ..Default::default() }
    }

    #[test]
    fn notes_that_sound_together_get_voices_of_their_own() {
        let mut measure = Measure::new(1);
        measure.notes = vec![
            note(1, 0, 4),
            note(1, 0, 2),
            note(1, 2, 2),
            Note { is_chord: true, ..note(1, 2, 2) },
            note(2, 0, 4),
            note(2, 0, 2),
        ];
        rebalance_voices(&mut measure);
        assert_eq!(measure.notes.iter().map(|n| n.voice).collect::<Vec<_>>(), [2, 1, 1, 1, 6, 5]);
    }

    #[test]
    fn without_slurs_there_are_no_ties() {
        let mut measure = Measure::new(1);
        let pitch = Some(Pitch { step: 'C', octave: "4".into(), alter: None });
        measure.notes = vec![Note { pitch: pitch.clone(), ..note(1, 0, 4) }, Note { pitch, ..note(1, 4, 4) }];
        let mut part = Part { has_two_staves: false, measures: vec![measure], divisions: 1 };
        convert_ties(&mut part);
        assert!(part.measures[0].notes.iter().all(|n| n.ties.is_empty()));
    }
}
