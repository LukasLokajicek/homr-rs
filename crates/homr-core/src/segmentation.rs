//! homr/segmentation/inference_segnet.py and get_predictions of homr/main.py: the segmentation network finds for each
//! pixel what it belongs to. Left out: 16-bit networks and the cache on the disk.
use crate::model::InputPredictions;
use crate::{Error, Image, Network, Networks, Tensor};
use homr_cv::on_its_own;

/// The width and height of a tile, and the way to the next one. The last tile of a row or column is moved back into
/// the page, so it can overlap the one before.
const TILE: usize = 320;

/// Where tiles start on a side of the page.
fn tile_starts(size: usize) -> impl Iterator<Item = usize> + Clone {
    (0..size.max(TILE)).step_by(TILE).map(move |start| start.min(size.saturating_sub(TILE)))
}

/// How often the network runs for a page.
pub(crate) fn tile_count(width: usize, height: usize) -> usize {
    tile_starts(width).count() * tile_starts(height).count()
}

/// A tile of the gray page as the network wants it: three equal channels of 0..=255, white beyond the page.
fn extract_tile(image: &Image, x: usize, y: usize) -> Tensor {
    let mut data = vec![255.0; 3 * TILE * TILE];
    let (first, others) = data.split_at_mut(TILE * TILE);
    for (row, target) in (y..image.height).zip(first.chunks_exact_mut(TILE)) {
        for (t, &v) in target.iter_mut().zip(&image.row(row)[x..]) {
            *t = v as f32;
        }
    }
    others.chunks_exact_mut(TILE * TILE).for_each(|channel| channel.copy_from_slice(first));
    Tensor { dims: vec![1, 3, TILE, TILE], data }
}

/// The class with the highest score for each pixel, the first one if several have it.
fn classes_of(scores: &Tensor) -> Result<Vec<u8>, Error> {
    let plane = TILE * TILE;
    match scores.dims[..] {
        [1, classes @ 1..=255, TILE, TILE] if scores.data.len() == classes * plane => {}
        _ => return Err(Error::Network(format!("the segmentation gave an output of {:?}", scores.dims))),
    }
    let mut best = scores.data[..plane].to_vec();
    let mut result = vec![0; plane];
    for (class, channel) in scores.data.chunks_exact(plane).enumerate().skip(1) {
        for ((best, result), &score) in best.iter_mut().zip(&mut result).zip(channel) {
            if score > *best {
                *best = score;
                *result = class as u8;
            }
        }
    }
    Ok(result)
}

/// The class of each pixel of a gray page: the mean of the tiles that cover it, cut to a whole number as in homr.
/// homr gives the network 8 tiles at once; one at a time takes far less memory and gives the same.
async fn classify(networks: &impl Networks, image: &Image) -> Result<Vec<u8>, Error> {
    assert_eq!(image.channels, 1);
    let width = image.width;
    // At most four tiles cover a pixel, so both fit into 8 bits.
    let mut sum = vec![0u8; image.data.len()];
    let mut count = vec![0u8; image.data.len()];
    for y in tile_starts(image.height) {
        for x in tile_starts(width) {
            let output =
                networks.run(Network::Segmentation, vec![("input", on_its_own(|| extract_tile(image, x, y)))]).await?;
            let scores = output.first().ok_or_else(|| Error::Network("the segmentation gave no output".into()))?;
            let classes = on_its_own(|| classes_of(scores))?;
            on_its_own(|| {
                for (row, tile_row) in (y..image.height).zip(classes.chunks_exact(TILE)) {
                    let pixels = row * width + x..(row + 1) * width;
                    let sums = sum[pixels.clone()].iter_mut().zip(&mut count[pixels]);
                    for ((sum, count), &class) in sums.zip(tile_row) {
                        *sum = sum.saturating_add(class);
                        *count += 1;
                    }
                }
            });
        }
    }
    // Most pixels are in one tile only, and dividing is slow.
    sum.iter_mut().zip(count).filter(|(_, count)| *count > 1).for_each(|(sum, count)| *sum /= count);
    Ok(sum)
}

/// What the network finds on a prepared page: the page in color, and in gray with its contrast evened out, both of
/// the same size.
pub async fn segment(
    networks: &impl Networks,
    original: Image,
    preprocessed: Image,
) -> Result<InputPredictions, Error> {
    assert_eq!((original.width, original.height), (preprocessed.width, preprocessed.height));
    let classes = classify(networks, &preprocessed).await?;
    let mask = |class: u8| {
        let data = on_its_own(|| classes.iter().map(|&c| (c == class) as u8).collect());
        Image::new(preprocessed.width, preprocessed.height, 1, data)
    };
    let (stems_rest, notehead, clefs_keys, staff, symbols) = (mask(1), mask(2), mask(3), mask(4), mask(5));
    Ok(InputPredictions { original, preprocessed, notehead, symbols, staff, clefs_keys, stems_rest })
}
