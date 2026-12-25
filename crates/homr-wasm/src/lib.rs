//! homr-core for JavaScript: reads pages one after another into MusicXML. The networks are the host's (js/).
mod host;

use homr_core::layout::{strips_of, Bounds, LineLayout, Strip};
use homr_core::{turn, Error, Image, PageInfo, Piece, ReadOptions, StepPicture};
use homr_cv::on_its_own;
use host::{stage_name, Host, JsHost};
use js_sys::{Array, Object, Reflect, Uint8ClampedArray};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
export type Stage = 'straighten' | 'prepare' | 'segmentation' | 'staffs' | 'parsing' | 'musicXml';

/** Where a line of music is, as shares of the page as given, and the measure that starts it, counted from 0. */
export interface Line { measure: number; top: number; bottom: number; left: number; right: number }

/** A part of the page where a title or a heading may be, in RGBA. */
export interface Strip {
  measure: number; top: number; bottom: number; width: number; height: number; data: Uint8ClampedArray;
}

export interface PageResult {
  /**
   * By how many right angles the picture was turned clockwise before it was read. All places here are those on the turned
   * one, which `the page as given` then means.
   */
  turned: number;
  /** Staffs found; 0 for a page without any, which is skipped. */
  staves: number;
  /** The median distance between staff lines, in pixels of the page as given. */
  staffSpace: number;
  /**
   * The upper and the lower end of the fold, as shares of the picture, if it is one of an open book: its two pages were
   * read one after the other.
   */
  fold: [[number, number], [number, number]] | null;
  /** The corners of the sheet, from the top left clockwise, if the page was straightened; null for an open book. */
  straightened: [number, number][] | null;
  /** Whether the page was flattened by its staff lines instead. */
  unbent: boolean;
  /** Seconds each stage took. */
  seconds: Partial<Record<Stage, number>>;
  lines: Line[];
  /** How long the music of this page and the pages before is, in quarter notes. */
  quarters: number;
  strips: Strip[];
}

/** An error of Reader has one of these kinds in its property `kind`. */
export type ErrorKind = 'no-music' | 'shape' | 'network' | 'unreadable';
"#;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "PageResult")]
    pub type JsPageResult;
}

/// An object with these properties.
fn object(properties: &[(&str, JsValue)]) -> JsValue {
    let object = Object::new();
    for (name, value) in properties {
        // Setting a property of a new plain object can't fail.
        let _ = Reflect::set(&object, &(*name).into(), value);
    }
    object.into()
}

fn array<T>(items: impl IntoIterator<Item = T>, to_js: impl Fn(T) -> JsValue) -> JsValue {
    items.into_iter().map(to_js).collect::<Array>().into()
}

fn sides(b: &Bounds) -> [(&'static str, JsValue); 4] {
    [("top", b.top.into()), ("bottom", b.bottom.into()), ("left", b.left.into()), ("right", b.right.into())]
}

fn line(line: &LineLayout) -> JsValue {
    let mut properties = vec![("measure", line.measure.into())];
    properties.extend(sides(&line.bounds));
    object(&properties)
}

fn points<const N: usize>(points: [[f64; 2]; N]) -> JsValue {
    array(points, |p: [f64; 2]| array(p, JsValue::from))
}

/// RGBA from gray or BGR.
fn to_rgba(image: &Image) -> Vec<u8> {
    let channels = image.channels;
    image.data.chunks_exact(channels).flat_map(|p| [p[channels - 1], p[channels / 2], p[0], 255]).collect()
}

fn step_picture(picture: &StepPicture) -> JsValue {
    let image = picture.image.as_ref().map_or(JsValue::NULL, |image| {
        let data = Uint8ClampedArray::from(&to_rgba(image)[..]).into();
        object(&[("width", image.width.into()), ("height", image.height.into()), ("data", data)])
    });
    object(&[
        ("stage", stage_name(picture.stage).into()),
        ("image", image),
        ("corners", picture.corners.map_or(JsValue::NULL, points)),
        ("staffs", array(&picture.staffs, |bounds| object(&sides(bounds)))),
    ])
}

fn strip(strip: Strip) -> JsValue {
    object(&[
        ("measure", strip.measure.into()),
        ("top", strip.top.into()),
        ("bottom", strip.bottom.into()),
        ("width", strip.width.into()),
        ("height", strip.height.into()),
        ("data", Uint8ClampedArray::from(&strip.data[..]).into()),
    ])
}

fn page_result(info: &PageInfo, width: usize, strips: Vec<Strip>) -> JsValue {
    let seconds: Vec<_> = info.seconds.iter().map(|&(stage, seconds)| (stage_name(stage), seconds.into())).collect();
    object(&[
        ("turned", info.turned.into()),
        ("staves", info.staves.into()),
        ("staffSpace", info.staff_space.into()),
        ("fold", info.fold.map_or(JsValue::NULL, |fold| points(fold.shares(width)))),
        ("straightened", info.straightened.map_or(JsValue::NULL, points)),
        ("unbent", info.unbent.into()),
        ("seconds", object(&seconds)),
        ("lines", array(&info.lines, line)),
        ("quarters", info.quarters.into()),
        ("strips", array(strips, strip)),
    ])
}

fn js_error(error: Error) -> JsValue {
    let kind = match error {
        Error::NoStaffs => "no-music",
        Error::Shape { .. } => "shape",
        Error::Network(_) => "network",
        Error::UpsideDown(_) | Error::Unreadable(_) => "unreadable",
    };
    let result = js_sys::Error::new(&error.to_string());
    let _ = Reflect::set(&result, &"kind".into(), &kind.into());
    result.into()
}

/// BGR from RGBA, BGR or gray pixels, in the same memory where it fits.
fn to_bgr(mut pixels: Vec<u8>, width: usize, height: usize) -> Result<Image, JsValue> {
    let count = width.checked_mul(height).filter(|&n| n > 0);
    match count.filter(|n| pixels.len().is_multiple_of(*n)).map(|n| pixels.len() / n) {
        Some(4) => {
            for y in 0..height {
                on_its_own(|| {
                    for i in y * width..(y + 1) * width {
                        let rgba: [u8; 4] = *pixels[4 * i..].first_chunk().unwrap();
                        // Red moves to the third byte. The fourth is overwritten by the next pixel.
                        let bgr = u32::from_be_bytes(rgba) >> 8;
                        pixels[3 * i..3 * i + 4].copy_from_slice(&bgr.to_le_bytes());
                    }
                });
            }
            pixels.truncate(width * height * 3);
            pixels.shrink_to_fit();
        }
        Some(3) => {}
        Some(1) => pixels = pixels.iter().flat_map(|&v| [v; 3]).collect(),
        _ => return Err(js_sys::Error::new("The pixels are not width * height * 4 (RGBA), 3 (BGR) or 1 bytes").into()),
    }
    Ok(Image::new(width, height, 3, pixels))
}

/// Reads the pages of a piece, one after another.
#[wasm_bindgen]
pub struct Reader {
    options: ReadOptions,
    piece: Piece,
}

#[wasm_bindgen]
impl Reader {
    /// `straighten`: turns pictures the right way up, reads both pages of an open book, and takes the perspective and the shadows off photos of a sheet first, or flattens a bent page. Without it, the results are
    /// those of native homr.
    #[wasm_bindgen(constructor)]
    pub fn new(straighten: bool) -> Self {
        // A panic stops the module for good, so it should at least say why.
        std::panic::set_hook(Box::new(|info| wasm_bindgen::throw_str(&format!("homr stopped: {info}"))));
        let options = ReadOptions { straighten };
        Reader { options, piece: Piece::new(options) }
    }

    /// Reads the next page: the bytes of its pixels in RGBA, BGR or gray, row by row. With `strips`, the result has the
    /// parts of the page where headings may be. After an error, the next page can be read as if this one was not there.
    /// Only one page can be read at a time.
    pub async fn read(
        &mut self,
        pixels: Vec<u8>,
        width: usize,
        height: usize,
        host: JsHost,
        strips: bool,
    ) -> Result<JsPageResult, JsValue> {
        let page = to_bgr(pixels, width, height)?;
        let host = Host(host);
        let info = self.piece.read(&page, &host, &host).await.map_err(js_error)?;
        let strips = if strips { strips_of(&turn(&page, info.turned), &info.lines) } else { Vec::new() };
        let width = if info.turned % 2 == 0 { width } else { height };
        Ok(page_result(&info, width, strips).unchecked_into())
    }

    /// The MusicXML of the pages read. The reader is then ready for another piece.
    pub fn finish(&mut self) -> Result<String, JsValue> {
        let piece = std::mem::replace(&mut self.piece, Piece::new(self.options));
        Ok(piece.finish().map_err(js_error)?.serialize(true))
    }
}
