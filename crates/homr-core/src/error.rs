/// Why a page could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// No staff was found: the page has no music, or it can't be seen.
    NoStaffs,
    /// Too few staffs start with a clef, as on a page upside down: only this percentage of them. `Piece` turns such pages.
    UpsideDown(usize),
    /// The page is so narrow or so flat that it can't be resized to homr's width.
    Shape { width: usize, height: usize },
    /// A network failed in the host.
    Network(String),
    /// homr would stop here too: what the networks gave makes no sense.
    Unreadable(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Error::NoStaffs => write!(f, "No staffs were found"),
            Error::UpsideDown(clefs) => write!(f, "Only {clefs} % of the staffs start with a clef"),
            Error::Shape { width, height } => {
                write!(f, "A page of {width}x{height} pixels is too narrow or too flat to read")
            }
            Error::Network(why) => write!(f, "A network failed: {why}"),
            Error::Unreadable(why) => write!(f, "The page can't be read: {why}"),
        }
    }
}

impl std::error::Error for Error {}
