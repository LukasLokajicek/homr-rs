//! The networks and the clock, which JavaScript has.
use homr_core::{DecodedStaff, Error, Monitor, Network, Networks, Stage, Tensor};
use js_sys::{Array, Float32Array, Int32Array};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
/** Values in single precision, row by row. Those the host gives must stay valid until its next call only. */
export interface Tensor { data: Float32Array; dims: readonly number[] }

/**
 * What the decoder gave, up to the end token: at each step the numbers of six tokens (rhythm, pitch, lift, articulation,
 * slur, position), and x and y of its attention.
 */
export interface DecodedStaff { tokens: Int32Array; attention: Float32Array }

/** What Reader needs: js/networks.mjs has it for onnxruntime. */
export interface Host {
  /** Runs a network and gives its outputs, in the order the model declares them. */
  run(
    network: 'segmentation' | 'staffRelations' | 'staffPieces' | 'numbers', inputs: [name: string, tensor: Tensor][],
  ): Promise<Tensor[]>;
  /** Runs the encoder on the image of a staff, and the decoder on what it gives. */
  readStaff(image: Tensor): Promise<DecodedStaff>;
  /**
   * Called before each part of a stage: the segmentation has tiles, the parsing staffs, the others one part. The stages
   * from 'prepare' on come a second time if a flattened page is read again as given.
   */
  progress(stage: Stage, done: number, total: number): void;
}
"#;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "Host")]
    pub type JsHost;
    #[wasm_bindgen(method, catch)]
    async fn run(this: &JsHost, network: &str, inputs: Array) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, catch, js_name = readStaff)]
    async fn read_staff(this: &JsHost, image: JsTensor) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method)]
    fn progress(this: &JsHost, stage: &str, done: usize, total: usize);

    /// Any plain object, for the properties read here. A property that is missing is an error of the host.
    #[wasm_bindgen(extends = js_sys::Object)]
    type JsTensor;

    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

pub struct Host(pub JsHost);

pub fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::Straighten => "straighten",
        Stage::Prepare => "prepare",
        Stage::Segmentation => "segmentation",
        Stage::Staffs => "staffs",
        Stage::Parsing => "parsing",
        Stage::MusicXml => "musicXml",
    }
}

fn network_name(network: Network) -> &'static str {
    match network {
        Network::Segmentation => "segmentation",
        Network::StaffRelations => "staffRelations",
        Network::StaffPieces => "staffPieces",
        Network::Numbers => "numbers",
    }
}

/// What JavaScript threw: the message of an Error, or whatever it is.
fn network_error(thrown: JsValue) -> Error {
    let message = match thrown.dyn_ref::<js_sys::Error>() {
        Some(error) => String::from(error.message()),
        None => thrown.as_string().unwrap_or_else(|| format!("{thrown:?}")),
    };
    Error::Network(message)
}

fn to_js(tensor: Tensor) -> JsTensor {
    let dims: Array = tensor.dims.iter().map(|&d| JsValue::from(d)).collect();
    crate::object(&[("data", Float32Array::from(&tensor.data[..]).into()), ("dims", dims.into())]).unchecked_into()
}

/// A property of what the host gave.
fn property<T: JsCast>(object: &JsValue, name: &str) -> Result<T, Error> {
    let value = js_sys::Reflect::get(object, &name.into()).map_err(network_error)?;
    value.dyn_into().map_err(|_| Error::Network(format!("the host gave no {name}")))
}

fn floats(object: &JsValue, name: &str) -> Result<Vec<f32>, Error> {
    Ok(property::<Float32Array>(object, name)?.to_vec())
}

fn from_js(tensor: JsValue) -> Result<Tensor, Error> {
    let dims = property::<Array>(&tensor, "dims")?.iter().map(|d| d.as_f64().unwrap_or(0.0) as usize).collect();
    Ok(Tensor { dims, data: floats(&tensor, "data")? })
}

impl Networks for Host {
    async fn run(&self, network: Network, inputs: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
        let inputs = inputs.into_iter().map(|(name, tensor)| Array::of2(&name.into(), &to_js(tensor))).collect();
        let outputs = self.0.run(network_name(network), inputs).await.map_err(network_error)?;
        let outputs: Array = outputs.dyn_into().map_err(|_| Error::Network("the host gave no outputs".into()))?;
        outputs.iter().map(from_js).collect()
    }

    async fn read_staff(&self, image: Tensor) -> Result<DecodedStaff, Error> {
        let decoded = self.0.read_staff(to_js(image)).await.map_err(network_error)?;
        let tokens = property::<Int32Array>(&decoded, "tokens")?.to_vec();
        Ok(DecodedStaff { tokens, attention: floats(&decoded, "attention")? })
    }
}

impl Monitor for Host {
    fn now(&self) -> f64 {
        now() / 1000.0
    }

    fn progress(&self, stage: Stage, done: usize, total: usize) {
        self.0.progress(stage_name(stage), done, total);
    }
}
