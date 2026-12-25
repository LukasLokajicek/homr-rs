# homr-rs

[homr](https://github.com/liebharc/homr) (commit `a48efea`), optical music recognition, in Rust: everything around its neural networks, for the browser as WASM and without OpenCV. The networks stay in onnxruntime.

It reads whole pieces, page by page: turn the photo the right way up, split the photo of an open book into its pages, straighten each, also of a bent page (not in homr, can be turned off), crop, resize, contrast, segmentation, staffs, systems, symbols, MusicXML. JavaScript only decodes the pictures and runs the networks.

| Crate | What it holds |
|---|---|
| `homr-cv` | the OpenCV and Pillow functions homr calls, with the same results |
| `homr-core` | homr's logic, without IO: `Piece` reads pages, the caller implements `Networks` |
| `homr-wasm` | `homr-core` for JavaScript: `Reader` |
| `homr-testdata` | reads NumPy recordings, for tests |

`js/` is the host: `networks.mjs` runs the networks for `Reader`, `node.mjs` and `worker.mjs` start it in Node and in a browser. `download.mjs` gets the networks there.

## Reading pictures

Build the module (below) first. The models are homr's [ONNX files](https://github.com/liebharc/homr/releases/tag/onnx_checkpoints), unpacked. The decoder is made from homr's once, into the folder `models/` of this repository, which git ignores; Python needs no packages for it:

```
python tools/make_decoder_loop.py <folder with homr's models>
```

It reads a staff in one call instead of one for each symbol, with the same results in less than half the time. The packages are `onnxruntime-node` 1.31.1 and `@napi-rs/canvas` 1.2.1 for Node, `onnxruntime-web` 1.31.1 for the browser; install them with npm in any folder. Nothing is installed here: `--models` and `--packages` (or `HOMR_MODELS` and `HOMR_PACKAGES`) say where they are, by default in `../homr-web-trial`, a folder of the author's.

```
node js/read.mjs page1.jpg page2.jpg -o piece.musicxml [--no-straighten] [--timings]
node js/serve.mjs        # a test page on http://127.0.0.1:8787
```

With `--no-straighten` the music is that of native homr. PDFs are not read yet.

## For web sites

```
node js/bundle.mjs <new folder>
```

needs a clean commit, builds the module from it, and puts the worker, the module, the networks and onnxruntime-web into one folder of about 220 MB, to be served as it is from the site of the page. Start `js/worker.mjs` there as a module worker; its first comment says what it is sent and answers. The networks are kept in the browser after the first reading.

The page needs no special headers. With `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`, on the page and on this folder, onnxruntime uses more threads: a page then took 39 s instead of 45 s with WebGPU, and 51 s instead of 83 s without.

## Tests

```
cargo test
cargo test -- --include-ignored    # also those that need recordings of photos
node --test js/networks.test.mjs js/download.test.mjs
```

- `homr-cv` is compared with answers of OpenCV 5.1.0 and Pillow 13.0.0 to random inputs. `tools/make_*cv*_cases.py` and `tools/make_polygon_cases.py` make them.
- `homr-core` is compared with native homr on random and made-up cases, made by the other scripts in `tools/`, and with recordings of native homr on whole photos, made by [homr-web](https://github.com/claudiamatosa/homr-web)'s `reference/record_stages.py`. The photos are under a non-commercial licence, so the recordings and all cases made from them are not in the repository, and `cargo test` lists the tests that need them as ignored. `docs/PORTING.md` says how to make them from other photos. `HOMR_RECORDINGS` says where the recordings are; without any, these tests fail. Each step is tested on its own, and `tests/process_image.rs` reads whole pages with the recorded answers of the networks.
- `tests/other_pages.rs` does so with pages other than piano music, which are in the repository: a quartet, a hidden violin and rests of several measures. `tools/make_other_pages.py` makes them from a scan in the public domain (`tests/data/pages/SOURCE.md`).
- `tests/homr_tests.rs` has homr's own tests of what is ported: `tools/make_homr_test_cases.py` runs them and writes down what they give homr's functions and what these answer; others are written in Rust, those for inner functions in `mod tests` beside them.
- `tests/known_pieces.rs` reads homr-web's generated test pieces and compares the notes with the right ones. `tools/make_known_pieces.py` makes them.
- `tools/check_whole_pages.py` reads recorded photos with the real networks in Node and compares the MusicXML with native homr's.
- `tools/check_decoder_loop.py` compares the decoder made by `tools/make_decoder_loop.py` with homr's. Run it after each update of onnxruntime.

## WASM

```
cargo build --release --target wasm32-unknown-unknown -p homr-wasm
wasm-bindgen --target web --out-dir pkg target/wasm32-unknown-unknown/release/homr_wasm.wasm
```

Node and browsers use the same files. The build needs `rustup target add wasm32-unknown-unknown` and `cargo install wasm-bindgen-cli` in the version of `wasm-bindgen` in `Cargo.lock`. The module needs WASM SIMD.

## Licence

AGPL-3.0 with homr's app permission, as homr itself: see `LICENSE`, `LICENSE_EXCEPTION.md` and `NOTICE`. The permission speaks of homr's folder `homr/`; here `crates/homr-core`, `crates/homr-wasm` and `js/` are the port of it. The parts from OpenCV and Pillow in `crates/homr-cv` keep their licences. homr's model weights are CC BY-SA 4.0.
