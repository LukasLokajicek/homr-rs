//! homr/circle_of_fifths.py
use crate::transformer::vocabulary::{EncodedSymbol, EMPTY};

/// The symbols with natural signs removed.
pub fn strip_naturals(symbols: &[EncodedSymbol]) -> Vec<EncodedSymbol> {
    symbols.iter().map(|s| if s.lift == "N" { s.change_lift(EMPTY) } else { s.clone() }).collect()
}
