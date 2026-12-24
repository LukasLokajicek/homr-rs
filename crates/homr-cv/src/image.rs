/// An 8-bit image, row by row, with one channel or three in BGR order, as cv2.imread gives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
}

impl Image {
    pub fn new(width: usize, height: usize, channels: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), width * height * channels, "{width}x{height}x{channels}");
        Image { width, height, channels, data }
    }

    pub fn filled(width: usize, height: usize, channels: usize, value: u8) -> Self {
        Image { width, height, channels, data: vec![value; width * height * channels] }
    }

    pub fn stride(&self) -> usize {
        self.width * self.channels
    }

    pub fn row(&self, y: usize) -> &[u8] {
        &self.data[y * self.stride()..(y + 1) * self.stride()]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        let stride = self.stride();
        &mut self.data[y * stride..(y + 1) * stride]
    }

    /// A copy of a part of the image, which must lie inside it.
    pub fn crop(&self, r: Rect) -> Image {
        let (x, y, w, h) = (r.x as usize, r.y as usize, r.width as usize, r.height as usize);
        let mut data = Vec::with_capacity(w * h * self.channels);
        for row in y..y + h {
            data.extend_from_slice(&self.row(row)[x * self.channels..(x + w) * self.channels]);
        }
        Image::new(w, h, self.channels, data)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}
