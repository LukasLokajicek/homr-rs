//! medianBlur (modules/imgproc/src/median_blur.simd.hpp), in constant time for each pixel: Perreault and Hebert, Median
//! Filtering in Constant Time.
use crate::{on_its_own, Image};

/// Counts of 16 values in a window. The counts of a single column fit into 8 bits.
type Bins = [u16; 16];

/// Moves a window by one column.
fn slide(window: &mut Bins, out: &[u8; 16], into: &[u8; 16]) {
    for i in 0..16 {
        window[i] = window[i].wrapping_add(into[i] as u16).wrapping_sub(out[i] as u16);
    }
}

const NOTHING: [u8; 16] = [0; 16];

/// How often each value occurs in the rows around the current one, for each column.
struct Columns {
    /// By the upper four bits of the value.
    coarse: Vec<[u8; 16]>,
    /// By the whole value, sorted by its upper four bits first, so that what is read together lies together.
    fine: Vec<[u8; 16]>,
}

impl Columns {
    fn count(&mut self, x: usize, value: u8, by: u8) {
        let (high, low) = ((value >> 4) as usize, (value & 15) as usize);
        let c = &mut self.coarse[x][high];
        *c = c.wrapping_add(by);
        let f = &mut self.fine[high * self.coarse.len() + x][low];
        *f = f.wrapping_add(by);
    }

    /// The medians of the row, written to every `channels`th place of `out`. Not inlined, for the reason that
    /// `on_its_own` gives.
    #[inline(never)]
    fn medians(&self, out: &mut [u8], channels: usize, radius: usize) {
        let width = self.coarse.len();
        let inside = |x: isize| x.clamp(0, width as isize - 1) as usize;
        let r = radius as isize;
        // As many values lie below the median.
        let below = 2 * radius * (radius + 1);
        let mut coarse = Bins::default();
        for x in -r - 1..r {
            slide(&mut coarse, &NOTHING, &self.coarse[inside(x)]);
        }
        // The fine counts follow only where they are needed: each part remembers the pixel it was made for.
        let mut fine = [Bins::default(); 16];
        let mut made_for = [isize::MIN; 16];
        for (x, o) in out.iter_mut().step_by(channels).enumerate() {
            let x = x as isize;
            slide(&mut coarse, &self.coarse[inside(x - r - 1)], &self.coarse[inside(x + r)]);
            let mut seen = 0;
            let mut high = 0;
            while seen + coarse[high] as usize <= below {
                seen += coarse[high] as usize;
                high += 1;
            }
            let part = &self.fine[high * width..(high + 1) * width];
            let bins = &mut fine[high];
            if made_for[high] < x - r {
                *bins = Bins::default();
                for i in x - r..=x + r {
                    slide(bins, &NOTHING, &part[inside(i)]);
                }
            } else {
                for i in made_for[high] + 1..=x {
                    slide(bins, &part[inside(i - r - 1)], &part[inside(i + r)]);
                }
            }
            made_for[high] = x;
            let mut low = 0;
            while seen + bins[low] as usize <= below {
                seen += bins[low] as usize;
                low += 1;
            }
            *o = (high << 4 | low) as u8;
        }
    }
}

/// The median of the size * size pixels around each one, for each channel and an odd size below 256. The pixels at the
/// border repeat outside.
pub fn median_blur(image: &Image, size: usize) -> Image {
    assert!(size % 2 == 1 && size < 256);
    let (width, height, channels, radius) = (image.width, image.height, image.channels, size / 2);
    let mut out = image.clone();
    if width == 0 || height == 0 {
        return out;
    }
    for channel in 0..channels {
        let mut columns = Columns { coarse: vec![NOTHING; width], fine: vec![NOTHING; 16 * width] };
        for i in 0..size {
            let row = &image.row(i.saturating_sub(radius).min(height - 1))[channel..];
            for (x, &v) in row.iter().step_by(channels).enumerate() {
                columns.count(x, v, 1);
            }
        }
        for y in 0..height {
            if y > 0 {
                let old = &image.row((y - 1).saturating_sub(radius))[channel..];
                let new = &image.row((y + radius).min(height - 1))[channel..];
                on_its_own(|| {
                    for (x, (&a, &b)) in old.iter().step_by(channels).zip(new.iter().step_by(channels)).enumerate() {
                        if a != b {
                            columns.count(x, a, u8::MAX);
                            columns.count(x, b, 1);
                        }
                    }
                });
            }
            columns.medians(&mut out.row_mut(y)[channel..], channels, radius);
        }
    }
    out
}
