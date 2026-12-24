//! homr/music_xml/mapping.py: what the generator writes for a token.

/// Where a decoration of a note goes, with its tag.
pub enum Notation {
    /// Straight into `notations`.
    Direct(&'static str),
    Articulation(&'static str),
    Ornament(&'static str),
    Tremolo,
}

pub fn articulation(token: &str) -> Option<Notation> {
    use Notation::*;
    Some(match token {
        "fermata" => Direct("fermata"),
        "arpeggiate" => Direct("arpeggiate"),
        "accent" => Articulation("accent"),
        "accentStrong" => Articulation("strong-accent"),
        "mordent" => Articulation("mordent"),
        "staccato" => Articulation("staccato"),
        "staccatissimo" => Articulation("staccatissimo"),
        "tenuto" => Articulation("tenuto"),
        "breathMark" => Articulation("breath-mark"),
        "caesura" => Articulation("caesura"),
        "doit" => Articulation("doit"),
        "trill" => Ornament("trill-mark"),
        "turn" => Ornament("inverted-turn"),
        "tremolo" => Tremolo,
        _ => return None,
    })
}

pub fn beam_state(token: &str) -> Option<&'static str> {
    match token {
        "beamStart" => Some("begin"),
        "beamContinue" => Some("continue"),
        "beamStop" => Some("end"),
        _ => None,
    }
}

pub fn beams_per_type(kind: &str) -> usize {
    ["eighth", "16th", "32nd", "64th", "128th"].iter().position(|&k| k == kind).map_or(0, |i| i + 1)
}

/// The note type of a duration in **kern.
pub fn duration_name(kern: i64) -> Option<&'static str> {
    Some(match kern {
        0 => "breve",
        1 => "whole",
        2 => "half",
        4 => "quarter",
        8 => "eighth",
        16 => "16th",
        32 => "32nd",
        64 => "64th",
        128 => "128th",
        _ => return None,
    })
}

pub fn lift_to_alter(lift: &str) -> Option<i32> {
    Some(match lift {
        "N" => 0,
        "#" => 1,
        "##" => 2,
        "b" => -1,
        "bb" => -2,
        _ => return None,
    })
}

/// The sign of an alteration `lift_to_alter` gives.
pub fn alter_to_accidental(alter: i32) -> &'static str {
    match alter {
        ..=-2 => "flat-flat",
        -1 => "flat",
        0 => "natural",
        1 => "sharp",
        2.. => "double-sharp",
    }
}

pub fn bar_style(rhythm: &str) -> &'static str {
    if rhythm == "bolddoublebarline" {
        "heavy-heavy"
    } else {
        "light-light"
    }
}
