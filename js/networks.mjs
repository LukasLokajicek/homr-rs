/**
 * homr's six networks on onnxruntime (onnxruntime-node or onnxruntime-web): the host that homr-wasm's Reader calls.
 * What the encoder gives never enters the memory of homr-wasm.
 */
import { isRight } from './check.mjs';

/**
 * The files of the networks, from https://github.com/liebharc/homr/releases/tag/onnx_checkpoints, but for the decoder:
 * tools/make_decoder_loop.py makes it from homr's, so that it reads a staff in one call.
 */
export const MODELS = [
  {
    name: 'segmentation',
    file: 'segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f.onnx',
    bytes: 57311361,
    sha256: '6ed36640db4ef5d223098b6d5efe4eda97c66b24a2c72faab8a018c749003a8d',
  },
  {
    name: 'encoder',
    file: 'encoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx',
    bytes: 52827838,
    sha256: '5d3e126bf82659119f043d02e175049fb6caee258d10722655baa2e5dbbc0101',
  },
  {
    name: 'decoder',
    file: 'decoder_loop_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx',
    bytes: 47328147,
    sha256: '841febf713340a70adc0a3ffd68caa04094ce00ba5bc8cdeb721146fc05f7899',
  },
  {
    name: 'staffRelations',
    file: 'staff_relations_pdmx2-cc40992a36690003f7ed2bebe197016f19242fa6.onnx',
    bytes: 1573197,
    sha256: '893336b40287303b335b3c9ff9c678316e6f00d95e87973fe12cd0e4d0b2a582',
  },
  {
    name: 'staffPieces',
    file: 'staff_pieces_h1-165e413e0edb2d8d2486e2bface8f345e6641ec9.onnx',
    bytes: 1378747,
    sha256: '24c77f647cb0f8f01480089c2f43648c7aead76e75d0ab26667445f3e2fd3f65',
  },
  {
    name: 'numbers',
    file: 'numbers_v1.onnx',
    bytes: 14226192,
    sha256: '9631b7de3c1300f1388d1580d1ed455a9bf19bf4c65be68c16da93ee5b4f8f48',
  },
];

/**
 * Gives back a buffer's memory at once. WebKit lets large buffers pile up for gigabytes before it collects them, which
 * makes iPhones close the page. Nothing may use the buffer afterwards.
 */
function free(buffer) {
  if (buffer.byteLength) buffer.transfer?.(0);
}
const freeTensors = (tensors) => {
  for (const { data } of tensors) free(data.buffer);
};

const hex = (buffer) => [...new Uint8Array(buffer)].map((b) => b.toString(16).padStart(2, '0')).join('');

export class Networks {
  #ort;
  #sessions;
  #create;
  /** The outputs given last: valid until the next call. */
  #given = [];

  /**
   * @param sessions InferenceSessions of `ort` by the names in MODELS
   * @param create makes a session that is not among them, when it is needed
   */
  constructor(ort, sessions, create) {
    this.#ort = ort;
    this.#sessions = sessions;
    this.#create = create;
  }

  async #session(name) {
    return (this.#sessions[name] ??= await this.#create(name));
  }

  /** May be replaced: called with the stage, the parts done and all parts. */
  progress(_stage, _done, _total) {}

  /** May be replaced: called before each page of an open book, see Half in homr-wasm. */
  turn(_quarters) {}
  half(_half) {}

  /** May be replaced: called with a small picture of the page after a stage, see StepPicture in homr-wasm. */
  picture(_picture) {}

  /** Frees what is kept from the last call. Reader has no use for it between pages. */
  free() {
    freeTensors(this.#given);
    this.#given = [];
  }

  async release() {
    this.free();
    await Promise.all(Object.values(this.#sessions).map((session) => session.release()));
  }

  async run(network, inputs) {
    this.free();
    const session = await this.#session(network);
    const feeds = Object.fromEntries(inputs.map(([name, t]) => [name, this.#floats(t.data, t.dims)]));
    const outputs = await session.run(feeds);
    freeTensors(Object.values(feeds));
    this.#given = session.outputNames.map((name) => outputs[name]);
    return this.#given;
  }

  async readStaff(image) {
    this.free();
    const input = this.#floats(image.data, image.dims);
    const { output: context } = await (await this.#session('encoder')).run({ input });
    freeTensors([input]);
    try {
      const { tokens, coordinates } = await (await this.#session('decoder')).run({ context });
      return { tokens: Int32Array.from(tokens.data, Number), attention: coordinates.data };
    } finally {
      freeTensors([context]);
    }
  }

  #floats(data, dims) {
    return new this.#ort.Tensor('float32', data, dims);
  }
}

/**
 * Gives the networks at once, while their files are still loading one after the other: a page can be prepared and its
 * first network can run meanwhile. A session is only made when it is needed, so never while another network runs. A
 * file that is missing or wrong fails then, and is loaded again at the next try.
 *
 * @param ort onnxruntime-node or onnxruntime-web
 * @param load gives the bytes of a file of MODELS, as a Uint8Array with a buffer of its own
 * @param providersFor the execution providers for a model's name. A network on WebGPU is first tried out, see check.mjs,
 *   and if the graphics chip gives wrong numbers, this network and those after it run on the processor
 * @param keep is given the name and the bytes of each file once they are found to be right, before they are used
 */
export function loadNetworks(ort, load, providersFor, keep = async () => {}) {
  const loadModel = async (name) => {
    const { file, sha256 } = MODELS.find((model) => model.name === name);
    const bytes = await load(file);
    // An error page or half a file would otherwise fail later, in a confusing way.
    const found = hex(await crypto.subtle.digest('SHA-256', bytes));
    if (found !== sha256) throw new Error(`${file} is not the file it should be`);
    await keep(file, bytes);
    return bytes;
  };

  const loading = new Map();
  let last = Promise.resolve();
  for (const { name } of MODELS) {
    last = last.then(() => loadModel(name));
    loading.set(name, last);
    // `create` reports the error. The files after it are loaded all the same.
    last = last.catch(() => {});
  }

  let chipIsRight = true;
  const create = async (name) => {
    const started = loading.get(name);
    loading.delete(name);
    const bytes = await (started ?? loadModel(name));
    const start = (executionProviders) =>
      // Only errors: onnxruntime reports where it placed each node as a warning.
      ort.InferenceSession.create(bytes, { executionProviders, logSeverityLevel: 3 });
    const providers = providersFor(name).filter((provider) => provider !== 'webgpu' || chipIsRight);
    let session = await start(providers);
    if (providers.includes('webgpu') && !(await isRight(ort, session, name))) {
      chipIsRight = false;
      await session.release();
      session = await start(['wasm']);
    }
    free(bytes.buffer);
    return session;
  };
  return new Networks(ort, {}, create);
}
