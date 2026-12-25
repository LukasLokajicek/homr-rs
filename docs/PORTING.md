# How homr is ported

Goal: everything of homr around the neural networks in Rust, one WASM module, no OpenCV.js and no TypeScript logic. JavaScript only decodes pictures and PDFs, runs the networks with onnxruntime and passes messages.

**The truth is native homr** at commit a48efea (`../homr-web-trial/native/Lib/site-packages/homr`). homr-web's TypeScript (`../homr-web-trial/repo/src/homr`) is a guide that already solved Python's peculiarities (rounding, sorting, integer division, single precision). Where they differ, Python wins. homr-web has at least one real bug: views onto OpenCV.js's memory that went stale.

## Rules

- `homr-cv` holds OpenCV, NumPy and Pillow functions; nothing about music. `homr-core` holds homr. No IO, no threads, no clock in either.
- Same results: whole-pixel functions exact, others within a tolerance stated in the test. The order of results matters wherever homr depends on it. Python's `sorted` and `list.sort` are stable, `round` goes to even, `//` rounds down, `int()` cuts.
- No panics on odd input that a page can cause: where homr raises, return `Error`.
- Names follow homr's in Rust style. Each file starts with a comment naming the Python file it ports. Comments say why, not what. Lines up to 120 characters; `cargo fmt`; no clippy warnings beyond `chunks_exact`.
- Prefer few, plain types and functions. No generic framework, no unused options.
- No new dependencies in homr-cv and homr-core.
- Homr changes some objects after a step returns, and some steps share objects. Use indices or owned copies, and check what sharing means for the result.

## Tests

- Recordings of native homr, one folder per photo: `../homr-web-trial/repo/.tmp/recordings/<photo>/photo/1/<stage>.json + .npz`, written by `reference/record_stages.py` (its docstring lists the stages: prepare, segmentation, filtered, symbols, staffs, groups, repaired, staffImages, pageXml). Read with `homr-testdata`. Each step is tested with the recorded output of the step before it, so that errors do not pile up.
- Random small cases answered by OpenCV or Python, made by a script in `tools/`, stored under `tests/data` (keep each file under 2 MB).
- The recordings come from photos under a non-commercial licence ([homr-photo-pages](https://github.com/slobaspeed/homr-photo-pages)) and must not get into the repository, nor anything made from them. Cases that the scripts in `tools/` make from recordings go to `crates/homr-core/tests/data/private/`, which git ignores; the made-up ones go to `tests/data`. Tests that need either have `#[ignore = "needs recordings of photos"]` and run with `cargo test -- --include-ignored`.
- To have them, record photos with `reference/record_stages.py`, set `HOMR_RECORDINGS` to the folder, and give it to `make_numbers_cases.py`, `make_relations_cases.py`, `make_music_xml_cases.py` and `straighten.py cases`. Some of these tests expect what our photos show: ten pages of piano music, all in grand staffs. The scripts also write the made-up cases anew, and those of `numbers` depend on the recordings: don't commit them by accident.
- homr's own tests: `tools/make_homr_test_cases.py` runs those of homr's repository and records what they ask of ported functions; the rest are written in Rust. When homr moves on, run it again with the new checkout and look at its new tests. Left out are the tests of its training code and of its command line.
- A test that finds no data fails. Tests read several photos at once with threads, and finish in about a minute.

## Networks

`homr-core/src/networks.rs` has the trait the host implements. Calls are few and coarse: one for each tile or staff image. The encoder's output goes from one network to the other in the host, so it never passes through WASM memory.

The transformer's loop is not in Rust but in the decoder's file. homr's decoder makes one step in each call, and its cache, about 42 MB, would go out of onnxruntime and back in each time. `tools/make_decoder_loop.py` puts the same nodes and weights into an ONNX Loop. Its results are bit for bit those of homr's decoder with onnxruntime on an x86 processor (only the coordinates differ, by less than 0.001 pixels), and this matters: the decoder quantizes its values anew at each step, so that the smallest difference in rounding grows to 0.05 in the scores and to several pixels in the coordinates. The best score is sometimes ahead by less than 0.01. A form of the attention that was a quarter faster and only rounded otherwise read 3 of the 57 recorded staffs differently. For the same reason onnxruntime-web, whose arithmetic is another one, may read a symbol other than native homr.

`homr-core/src/process_image.rs` puts all steps together: `read_page` for one page, `Piece` for several. `homr-wasm` gives JavaScript the same as `Reader`, which calls an object with `run`, `readStaff` and `progress`. `js/networks.mjs` is that object for onnxruntime. Before a network runs on the graphics chip, `js/check.mjs` tries it on a made-up picture whose result is known; if the chip gets it wrong, as an Adreno 6xx does with the segmentation, that network and those after it run on the processor. Tensors given to Rust are copied, and JavaScript frees its own at the next call, because WebKit is slow to collect them.

## Page straightening

Not in homr. `straighten` runs first and brings a photo nearer to a scan: perspective removed by the four paper edges, then shadows removed. Only when the edges are found with confidence; otherwise `unbend` looks at the staff lines, and a photo without a clear bend stays exactly as it is. The page comes out in gray and at most 1920 pixels wide, as homr reads no more. An option turns it off, and then results are those of native homr.

`turn.rs` turns photos that lie on their side or upside down. Which way the staff lines go is told by the pieces of lines that `unbend.rs` looks for: they are counted in the picture as it is and on its side. Lines look the same upside down, so that is told by the clefs, once the segmentation is done and the staffs are found: where fewer than 75 % of them start with one, the picture is turned over and read again, and the better one of both is kept. This is also asked earlier, of the staffs in the first three rows of tiles or a few more: where fewer than half of them have a clef, the rest is not segmented. Of 45 pages upside down 43 were found so, which left out 63 % of the tiles of the first try; none was taken for one when it was the right way up. Only the first page with staffs of an open book is asked. All places the reader tells about are then those on the turned picture. `tests/turn.rs` has made-up pages.

`spread.rs` finds the fold in the picture of an open book, whose pages are then cut out and read one after the other, each straightened on its own. It goes by the same pieces of staff lines as `unbend.rs`: for slopes around that of the page it looks for the widest gap between them near the middle, with music in the proportions of a page on both sides, and cuts at the darkest place in it that has lighter margins, or in its middle if none is to be seen. It was tried on 12 spreads made of real photos, each also turned by 7 and 14 degrees: all were found, at most 1.4 % of the width off, and none of 118 single pages was split. It has not been tried on photos of real books. `tests/spread.rs` has made-up ones.

`unbend.rs` flattens a bent page, such as one in a book, whose edges `straighten` did not find. On flat paper staff lines are level, so it measures the slope of short pieces of dark lines, fits one smooth shape to those that agree (beams, slurs and letters do not), and moves every column so that the lines are level. How the distance between lines changes across the page tells how far away the paper is, and with that columns are spread to the width they have on the paper; beyond the staff lines the distance is taken to stay the same. A page that takes only a part of the photo is cut out around its staff lines, and all is done again on that part. It is not used where the edges were found: there it made as many photos worse as better. `tests/unbend.rs` bends made-up pages in five ways with a known camera. Three kinds of pages are left as they are: scans, whose lines are at most a little tilted but not bent; two pages side by side, whose staff lines leave a gap in the middle, as one shape does not fit both; and a page on whose flattened picture no staffs are found. Such a page, also one straightened by the edges of its paper, is read again: by its staff lines if it was not yet, and at last as given.

## Speed

Three things about WASM, learned from profiles in Node:

- A page is mostly read once, and V8 replaces its quickly compiled code by fast code only between calls. A loop over a whole image in a single call runs slowly to its end. So the body of such loops goes through `homr_cv::on_its_own`, a call for each row. This alone made some functions five times as fast. Measure in a fresh process each time: a second page in the same process hides the effect.
- `f32::min`, `f32::max` and their `f64` twins are calls into the C library there. In loops over pixels, compare instead.
- The compiler makes SIMD of long loops only. For loops over the channels of a pixel or four neighbours there is `homr-cv/src/simd.rs`.
