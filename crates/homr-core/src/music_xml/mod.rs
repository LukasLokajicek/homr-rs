//! homr/music_xml: from the tokens of a part to its MusicXML. Only the generator's half; homr reads MusicXML for its
//! training alone.
mod accidentals;
pub(crate) mod builder;
mod mapping;
pub(crate) mod model;
pub(crate) mod passes;
pub(crate) mod tokens;
mod tuplets;
pub(crate) mod writer;
