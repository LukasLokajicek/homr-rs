//! The neural networks, which the host runs with onnxruntime.
use crate::Error;

/// Values in single precision with their shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

/// The networks with a plain call; the transformer has calls of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Network {
    Segmentation,
    StaffRelations,
    StaffPieces,
    Numbers,
}

/// What the transformer read on the image of a staff, step by step. The last step has the end token, unless the decoder
/// made as many steps as it can.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedStaff {
    /// The tokens with the highest score at each step: rhythm, pitch, lift, articulation, slur and position.
    pub tokens: Vec<i32>,
    /// Where the decoder looked at each step: x and y on the image.
    pub attention: Vec<f32>,
}

/// Implemented by the host. Futures need not be Send: WASM has one thread.
#[allow(async_fn_in_trait)]
pub trait Networks {
    /// Runs a network with named inputs and returns its outputs, in the order the model declares them.
    async fn run(&self, network: Network, inputs: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error>;

    /// Runs the encoder on the image of a staff, and the decoder until it gives the end token.
    async fn read_staff(&self, image: Tensor) -> Result<DecodedStaff, Error>;
}
