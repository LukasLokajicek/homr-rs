use crate::Image;

/// Index i of a row of n values mirrored at its ends without repeating them (BORDER_REFLECT_101).
pub(crate) fn reflect_101(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let n = n as isize;
    let mut i = i;
    while i < 0 || i >= n {
        i = if i < 0 { -i } else { 2 * n - 2 - i };
    }
    i as usize
}

/// blur with the default border, for a small odd kernel: the rounded mean of the pixels around each one.
pub fn blur(image: &Image, kw: usize, kh: usize) -> Image {
    assert!(kw % 2 == 1 && kh % 2 == 1 && kw * kh <= 257, "sums must fit 16 bits");
    let (stride, ch) = (image.stride(), image.channels);
    let (rx, ry) = (kw / 2, kh / 2);
    let area = (kw * kh) as u32;
    // Sums of the kh rows around the current one, moved down row by row.
    let mut columns = vec![0u16; stride];
    for i in 0..kh {
        for (c, &v) in columns.iter_mut().zip(image.row(reflect_101(i as isize - ry as isize, image.height))) {
            *c += v as u16;
        }
    }
    let mut padded = vec![0u16; stride + 2 * rx * ch];
    let mut sums = vec![0u16; stride];
    let mut out = Image::filled(image.width, image.height, ch, 0);
    for y in 0..image.height {
        padded[rx * ch..rx * ch + stride].copy_from_slice(&columns);
        for i in 0..rx {
            for (at, from) in [(i, i as isize - rx as isize), (rx + image.width + i, (image.width + i) as isize)] {
                let from = reflect_101(from, image.width);
                for c in 0..ch {
                    padded[at * ch + c] = columns[from * ch + c];
                }
            }
        }
        sums.fill(0);
        for k in 0..kw {
            for (s, &v) in sums.iter_mut().zip(&padded[k * ch..]) {
                *s += v;
            }
        }
        for (o, &s) in out.row_mut(y).iter_mut().zip(&sums) {
            *o = ((s as u32 + area / 2) / area) as u8;
        }
        if y + 1 < image.height {
            let add = image.row(reflect_101((y + 1 + ry) as isize, image.height));
            let remove = image.row(reflect_101(y as isize - ry as isize, image.height));
            for ((c, &a), &r) in columns.iter_mut().zip(add).zip(remove) {
                *c = *c + a as u16 - r as u16;
            }
        }
    }
    out
}
