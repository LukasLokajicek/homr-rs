//! All networks of a recorded page, answering what they answered native homr. The images they are given must be those
//! homr gave them.
#![allow(dead_code)]
use crate::common::image;
use homr_core::transformer::vocabulary::{tokens, Branch};
use homr_core::{DecodedStaff, Error, Image, Network, Networks, Tensor};
use homr_testdata::{Record, Stage};
use std::cell::Cell;
use std::path::Path;

pub struct Recorded {
    /// The class of each pixel, and the size of the page.
    classes: Vec<u8>,
    size: (usize, usize),
    /// The scores of each pair of staffs.
    relations: Tensor,
    /// Those of each pair of pieces of staffs, if homr looked for pieces.
    pieces: Option<Tensor>,
    images: Vec<Image>,
    decoded: Vec<Vec<Answer>>,
    /// The crops and the scores of each call of the number network, over all staffs.
    /// Without any, the network never recognizes a number.
    pub numbers: Vec<[Tensor; 4]>,
    tiles_read: Cell<usize>,
    pub staffs_read: Cell<usize>,
    pub numbers_read: Cell<usize>,
    pub pieces_read: Cell<usize>,
    /// The largest difference of a staff image from the recorded one.
    pub largest_difference: Cell<f32>,
}

impl Recorded {
    pub fn new(folder: &Path) -> Self {
        let segmentation = Stage::load(folder, "segmentation");
        let result = segmentation.record("result");
        let mut classes = Vec::new();
        let mut size = (0, 0);
        for (class, name) in ["stems_rests", "notehead", "clefs_keys", "staff", "symbols"].into_iter().enumerate() {
            let mask = image(result.field(name).array());
            size = (mask.width, mask.height);
            classes.resize(mask.data.len(), 0);
            for (c, _) in classes.iter_mut().zip(&mask.data).filter(|(_, &m)| m != 0) {
                *c = class as u8 + 1;
            }
        }
        let groups = Stage::load(folder, "groups");
        let probabilities = groups.record("probabilities");
        // Scores whose softmax is what homr's network gave.
        let scores = |r: Record| {
            let a = r.array();
            Tensor { dims: a.shape.clone(), data: a.f32().iter().map(|p| p.ln()).collect() }
        };
        // A list if both networks were asked. Staffs have three relations, and pieces belong together or not.
        let asked =
            if probabilities.json.is_array() { probabilities.list(scores) } else { vec![scores(probabilities)] };
        let of = |relations| asked.iter().find(|t| t.dims[1] == relations).cloned();
        let staffs = Stage::load(folder, "staffImages");
        Recorded {
            classes,
            size,
            relations: of(3).expect("the relations of staffs"),
            pieces: of(2),
            images: staffs.record("encoderInput").list(|r| image(r.array())),
            decoded: staffs.record("decoded").list(|r| r.list(answer)),
            numbers: numbers(folder),
            tiles_read: Cell::new(0),
            staffs_read: Cell::new(0),
            numbers_read: Cell::new(0),
            pieces_read: Cell::new(0),
            largest_difference: Cell::new(0.0),
        }
    }

    /// Fails if a network was not run as often as homr ran it.
    pub fn assert_all_read(&self) {
        assert_eq!(self.staffs_read.get(), self.images.len());
        assert_eq!(self.numbers_read.get(), self.numbers.len());
    }

    /// Scores for the next tile: 1 for the class of each pixel.
    fn segment(&self) -> Tensor {
        const TILE: usize = 320;
        let (width, height) = self.size;
        let columns = width.div_ceil(TILE);
        let tile = self.tiles_read.replace(self.tiles_read.get() + 1);
        let (x, y) = ((tile % columns * TILE).min(width - TILE), (tile / columns * TILE).min(height - TILE));
        let mut data = vec![0.0; 6 * TILE * TILE];
        for row in 0..TILE {
            for column in 0..TILE {
                let class = self.classes[(y + row) * width + x + column] as usize;
                data[(class * TILE + row) * TILE + column] = 1.0;
            }
        }
        Tensor { dims: vec![1, 6, TILE, TILE], data }
    }
}

/// What the decoder answers at one step.
struct Answer {
    /// Rhythm, pitch, lift, articulation, slur and position.
    tokens: [i32; 6],
    attention: Vec<f32>,
}

const BRANCHES: [Branch; 6] =
    [Branch::Rhythm, Branch::Pitch, Branch::Lift, Branch::Articulation, Branch::Slur, Branch::Position];
const END: i32 = 2;

fn answer(r: Record) -> Answer {
    let number = |(branch, name): (Branch, &str)| {
        let token = r.field(name).str();
        tokens(branch).iter().position(|&t| t == token).unwrap() as i32
    };
    let names = ["rhythm", "pitch", "lift", "articulation", "slur", "position"];
    Answer {
        tokens: std::array::from_fn(|i| number((BRANCHES[i], names[i]))),
        attention: r.field("coordinates").array().f32(),
    }
}

impl Networks for Recorded {
    async fn run(&self, network: Network, inputs: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
        match network {
            Network::Segmentation => return Ok(vec![self.segment()]),
            Network::StaffRelations => return Ok(vec![self.relations.clone()]),
            Network::StaffPieces => {
                self.pieces_read.set(self.pieces_read.get() + 1);
                return Ok(vec![self.pieces.clone().expect("homr did not look for pieces")]);
            }
            Network::Numbers => {}
        }
        if self.numbers.is_empty() {
            let count = inputs[0].1.dims[0];
            let zeros = |dims: Vec<usize>| Tensor { data: vec![0.0; dims.iter().product()], dims };
            return Ok(vec![zeros(vec![count, 2, 11]), zeros(vec![count, 7]), zeros(vec![count, 3, 11])]);
        }
        let [crops, answers @ ..] = &self.numbers[self.numbers_read.replace(self.numbers_read.get() + 1)];
        let [(name, input)] = &inputs[..] else { panic!("one input") };
        assert_eq!((*name, &input.dims), ("crops", &crops.dims));
        for (a, b) in input.data.iter().zip(&crops.data) {
            assert!((a - b / 255.0).abs() < 1e-6, "{a}, expected {b} / 255");
        }
        Ok(answers.to_vec())
    }

    async fn read_staff(&self, input: Tensor) -> Result<DecodedStaff, Error> {
        let staff = self.staffs_read.replace(self.staffs_read.get() + 1);
        assert_eq!(input.dims, [1, 1, 256, 1280]);
        for (a, &b) in input.data.iter().zip(&self.images[staff].data) {
            assert_eq!(*a, ((b as f64 / 255.0 - 0.7931) / 0.1738) as f32);
        }
        let answers = &self.decoded[staff];
        let mut tokens: Vec<i32> = answers.iter().flat_map(|a| a.tokens).collect();
        let mut attention: Vec<f32> = answers.iter().flat_map(|a| a.attention.clone()).collect();
        tokens.extend([END, 0, 0, 0, 0, 0]);
        attention.extend([0.0; 2]);
        Ok(DecodedStaff { tokens, attention })
    }
}

/// The number network's answers for the staffs of a page: its own, or those from tools/make_numbers_cases.py.
fn numbers(folder: &Path) -> Vec<[Tensor; 4]> {
    if folder.join("numbers.json").exists() {
        return Stage::load(folder, "numbers").record("calls").list(number_call);
    }
    let cases = Stage::load_private("numbers");
    let page = folder.parent().and_then(Path::parent).and_then(Path::file_name).unwrap().to_str().unwrap();
    let mut result = Vec::new();
    for (i, staff) in cases.record("recorded").items().iter().filter(|r| r.items()[0].str() == page).enumerate() {
        assert_eq!(staff.items()[1].i32() as usize, i);
        result.extend(staff.items()[2].list(number_call));
    }
    result
}

fn number_call(r: Record) -> [Tensor; 4] {
    let tensor = |r: Record| {
        let a = r.array();
        let bytes = a.dtype == "|u1";
        let data = if bytes { a.u8().iter().map(|&v| v as f32).collect() } else { a.f32() };
        // The crops are images of one channel.
        let dims = if bytes { vec![a.shape[0], 1, a.shape[1], a.shape[2]] } else { a.shape.clone() };
        Tensor { dims, data }
    };
    r.list(tensor).try_into().unwrap()
}

/// Runs what never has to wait.
pub fn finish<T>(future: impl std::future::Future<Output = T>) -> T {
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match std::pin::pin!(future).poll(&mut context) {
        std::task::Poll::Ready(result) => result,
        std::task::Poll::Pending => panic!("the replayed networks answer at once"),
    }
}
