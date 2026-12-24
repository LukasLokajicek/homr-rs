//! Reads .npz files: the test cases made by tools/make_cv_cases.py, and the recordings of native homr made by
//! homr-web's reference/record_stages.py.
mod record;

pub use record::Record;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Array {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub bytes: Vec<u8>,
}

impl Array {
    /// The values of an 8-bit or boolean array.
    pub fn u8(&self) -> &[u8] {
        assert!(matches!(self.dtype.as_str(), "|u1" | "|b1"), "not 8-bit: {}", self.dtype);
        &self.bytes
    }

    pub fn i32(&self) -> Vec<i32> {
        assert_eq!(self.dtype, "<i4");
        self.bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    pub fn i64(&self) -> Vec<i64> {
        assert_eq!(self.dtype, "<i8");
        self.bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()
    }

    pub fn f32(&self) -> Vec<f32> {
        assert_eq!(self.dtype, "<f4");
        self.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    pub fn f64(&self) -> Vec<f64> {
        assert_eq!(self.dtype, "<f8");
        self.bytes.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
    }

    /// Height, width and channels of an image.
    pub fn image_shape(&self) -> (usize, usize, usize) {
        (self.shape[0], self.shape[1], self.shape.get(2).copied().unwrap_or(1))
    }
}

fn between<'a>(text: &'a str, from: &str, to: char) -> &'a str {
    let start = text.find(from).unwrap_or_else(|| panic!("no {from} in {text}")) + from.len();
    let rest = &text[start..];
    &rest[..rest.find(to).unwrap()]
}

pub fn read_npy(bytes: &[u8]) -> Array {
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let (length, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize, 12)
    };
    let header = std::str::from_utf8(&bytes[start..start + length]).unwrap();
    assert!(header.contains("'fortran_order': False"), "Fortran order is not supported");
    Array {
        shape: between(header, "'shape': (", ')')
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap())
            .collect(),
        dtype: between(header, "'descr': '", '\'').to_string(),
        bytes: bytes[start + length..].to_vec(),
    }
}

pub fn read_npz(path: &Path) -> BTreeMap<String, Array> {
    let file = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut zip = zip::ZipArchive::new(file).unwrap();
    (0..zip.len())
        .map(|i| {
            let mut entry = zip.by_index(i).unwrap();
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            (entry.name().unwrap().trim_end_matches(".npy").to_string(), read_npy(&bytes))
        })
        .collect()
}

/// Where the recordings are: HOMR_RECORDINGS, or the trial folder beside this repository.
pub fn recordings_folder() -> PathBuf {
    std::env::var_os("HOMR_RECORDINGS")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../homr-web-trial/repo/.tmp/recordings"))
}

/// A file of cases made from the recordings, which stay as private as these. Fails without it.
pub fn private_file(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../homr-core/tests/data/private").join(name);
    assert!(path.exists(), "no {}: made from recordings, see docs/PORTING.md", path.display());
    path
}

/// The folders of all recorded pages: <piece>/<variant>/<page>. Fails without any, so that a missing folder never
/// looks like a passed test.
pub fn recorded_pages() -> Vec<PathBuf> {
    let list = |p: &Path| -> Vec<PathBuf> {
        let mut v: Vec<_> = std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.path()).collect();
        v.retain(|p| p.is_dir());
        v.sort();
        v
    };
    let root = recordings_folder();
    let pages: Vec<PathBuf> = list(&root)
        .iter()
        .flat_map(|p| list(p))
        .flat_map(|v| list(&v))
        .filter(|p| p.join("pageXml.json").exists())
        .collect();
    assert!(!pages.is_empty(), "no recordings in {}, see docs/PORTING.md", root.display());
    pages
}

pub struct Stage {
    pub json: serde_json::Value,
    pub arrays: BTreeMap<String, Array>,
}

impl Stage {
    pub fn load(page: &Path, stage: &str) -> Stage {
        let json = std::fs::read_to_string(page.join(format!("{stage}.json"))).unwrap();
        Stage { json: serde_json::from_str(&json).unwrap(), arrays: read_npz(&page.join(format!("{stage}.npz"))) }
    }

    /// Cases made from the recordings.
    pub fn load_private(stage: &str) -> Stage {
        Stage::load(private_file(&format!("{stage}.json")).parent().unwrap(), stage)
    }

    /// Values without arrays.
    pub fn from_json(json: &str) -> Stage {
        Stage { json: serde_json::from_str(json).unwrap(), arrays: BTreeMap::new() }
    }

    /// The array a top-level value of the recording refers to.
    pub fn array(&self, name: &str) -> &Array {
        &self.arrays[self.json[name]["array"].as_str().unwrap_or_else(|| panic!("{name} is not an array"))]
    }
}
