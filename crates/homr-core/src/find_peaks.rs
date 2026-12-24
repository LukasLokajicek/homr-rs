//! homr/find_peaks.py: the peaks of a row of numbers.

/// What a peak must have; the defaults ask for nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct PeakOptions {
    /// The least value.
    pub height: Option<f64>,
    /// The least distance to a higher peak.
    pub distance: Option<f64>,
    /// How far it must rise above the higher of the two valleys beside it.
    pub prominence: Option<f64>,
}

/// The lowest value on the way until something is higher than the peak.
fn valley<'a>(peak: f64, way: impl Iterator<Item = &'a f64>) -> f64 {
    way.take_while(|&&v| v <= peak).fold(peak, |lowest, &v| lowest.min(v))
}

/// np.argsort, with equal values in the order in which NumPy leaves them on x86 processors with AVX2 or newer, so on
/// nearly all computers homr runs on: that of a bitonic sorting network. NumPy splits more than 256 values before it
/// sorts them; here such a list, which no page should give, is sorted by the same network. Values must be finite.
fn argsort(values: &[f64]) -> Vec<usize> {
    let size = values.len().next_power_of_two();
    let mut order: Vec<(f64, usize)> = values.iter().copied().zip(0..).collect();
    order.resize(size, (f64::INFINITY, usize::MAX));
    let mut sort_pair = |a: usize, b: usize| {
        if order[a].0 > order[b].0 {
            order.swap(a, b);
        }
    };
    let mut block = 2;
    while block <= size {
        // Joins sorted halves: first against each other's mirror image, then in ever smaller steps.
        for start in (0..size).step_by(block) {
            (0..block / 2).for_each(|i| sort_pair(start + i, start + block - 1 - i));
        }
        let mut step = block / 4;
        while step > 0 {
            for start in (0..size).step_by(2 * step) {
                (start..start + step).for_each(|i| sort_pair(i, i + step));
            }
            step /= 2;
        }
        block *= 2;
    }
    order.truncate(values.len());
    order.into_iter().map(|(_, i)| i).collect()
}

/// The places of the peaks, from left to right. A plateau counts once, in its middle.
pub fn find_peaks(values: &[f64], options: PeakOptions) -> Vec<usize> {
    let mut peaks = Vec::new();
    let mut i = 1;
    while i + 1 < values.len() {
        if values[i] < values[i - 1] {
            i += 1;
            continue;
        }
        let mut end = i;
        while end + 1 < values.len() && values[end] == values[end + 1] {
            end += 1;
        }
        // As in homr, a plateau that begins at the first value counts too.
        if end + 1 < values.len() && values[end] > values[end + 1] {
            peaks.push((i + end) / 2);
        }
        i = end + 1;
    }
    if let Some(height) = options.height {
        peaks.retain(|&p| values[p] >= height);
    }
    if let Some(prominence) = options.prominence {
        peaks.retain(|&p| {
            let left = valley(values[p], values[..p].iter().rev());
            let right = valley(values[p], values[p + 1..].iter());
            values[p] - left.max(right) >= prominence
        });
    }
    if let Some(distance) = options.distance {
        // The highest first. Rows of lines often have the same height, and then their order decides which one stays.
        let mut kept: Vec<usize> = Vec::new();
        for peak in argsort(&peaks.iter().map(|&p| values[p]).collect::<Vec<_>>()).into_iter().rev().map(|i| peaks[i]) {
            if kept.iter().all(|k| k.abs_diff(peak) as f64 >= distance) {
                kept.push(peak);
            }
        }
        kept.sort();
        peaks = kept;
    }
    peaks
}
