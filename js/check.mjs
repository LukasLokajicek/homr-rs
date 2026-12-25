/**
 * Some graphics chips give wrong numbers without any error: on an Adreno 6xx (Galaxy Tab S7, Chrome 159) the segmentation
 * was off by half, so no staffs were found. So each network is first tried there on a made-up picture whose result is known.
 */

/**
 * How far the result may be from the one known. An Intel chip and the processor are at 0.00002, which is the rounding
 * below; the Adreno was above 0.02 in every setting tried.
 */
const MOST_OFF = 0.005;

/** Numbers of the output, evenly apart, as the processor gives them. A new network needs new ones. */
export const KNOWN = {
  segmentation: {
    dims: [1, 3, 320, 320],
    white: 255,
    numbers: [
      8.1102, 8.0152, 8.1729, 9.8463, 10.82, 15.05, 12.666, 9.6498, 8.4815, 6.2397, 9.6861, 10.12,
      10.237, 8.5584, 8.5953, 9.311, 11.286, 10.396, 9.0659, 7.6286, 10.906, -7.768, -9.0249, -9.6701,
      -8.7911, -9.6656, -11.568, -6.3918, -7.0661, -6.4654, -7.1322, -6.223, -6.0279, -5.9381, -7.1439, -7.0973,
      -6.3388, -5.7827, -6.0433, -6.871, -7.0601, -6.3107, -6.1897, -5.814, -6.581, -7.1307, -6.1835, -5.5265,
      -6.6855, -5.7632, -6.2589, -6.2115, -6.8231, -6.5388, -5.4743, -6.0542, -5.8182, -6.5852, -6.9129, -6.2873,
      -4.7225, -5.9897, -7.1418, -6.0063, -7.409, -8.0617, -7.6174, -8.5434, -9.2972, -9.855, -9.5823, -7.8456,
      -5.9791, -5.8429, -6.2404, -7.7545, -8.6022, -6.9611, -6.6861, -5.7009, -8.7884, -9.1608, -6.4863, -5.7901,
      -7.1403, -3.9734, -4.8857, -2.4841, -1.3919, -3.6237, -6.6741, -5.1815, -5.5357, -4.7924, -4.2672, -3.8188,
      -3.2755, -4.7812, -3.9992, -4.0977, -3.9022, -1.9652, -4.682, -4.6089, -4.6802, -4.1829, -3.7124, -7.8969,
      -7.9394, -7.1816, -7.7841, -7.1316, -6.2975, -5.7313, -6.5417, -7.2224, -9.4543, -7.2279, -6.345, -5.4146,
      -7.6552, -9.4391, -7.7771, -6.7369, -7.3479, -7.0591, -8.8119, -6.8865,
    ],
  },
  encoder: {
    dims: [1, 1, 256, 1280],
    white: 1,
    numbers: [
      -2.1187, -1.4745, -1.5111, -1.5509, -1.5548, -1.6043, -1.6437, -2.1977, -1.2429, -0.47036, -0.5834, -0.63529,
      -0.63747, -0.68899, -0.77786, -1.0995, -0.29879, 0.37643, 0.22864, 0.18861, 0.18869, 0.12522, 0.026443, -0.27282,
      0.15947, 0.36949, 0.23474, 0.21974, 0.21064, 0.14221, 0.033795, 0.028718, -0.28158, -0.076083, -0.22877, -0.24335,
      -0.24481, -0.30952, -0.41153, -0.3497, -0.32108, -0.13804, -0.30302, -0.31448, -0.31089, -0.37341, -0.49448, -0.39497,
      0.20196, 0.33835, 0.15887, 0.13851, 0.13828, 0.079511, -0.044651, 0.087011, 0.81823, 0.88209, 0.70072, 0.67961,
      0.67863, 0.62434, 0.50363, 0.66492, 1.0419, 1.0608, 0.88926, 0.874, 0.86976, 0.81046, 0.6981, 0.84626,
      0.62977, 0.61038, 0.44671, 0.43423, 0.43209, 0.36533, 0.24382, 0.33316, -0.12072, -0.12703, -0.2871, -0.30756,
      -0.30252, -0.37091, -0.49785, -0.50847, -0.62414, -0.57722, -0.70274, -0.72314, -0.7164, -0.78664, -0.92038, -1.0748,
      -0.69509, -0.54407, -0.67138, -0.71082, -0.70807, -0.76576, -0.87415, -1.1773, -1.0407, -0.69641, -0.74262, -0.81634,
      -0.8128, -0.84362, -0.88853, -1.1555, -1.3327, -1.0259, -1.0425, -1.1014, -1.1034, -1.1195, -1.1151, -1.1991,
      -1.6679, -1.4268, -1.4335, -1.4776, -1.4757, -1.49, -1.4857, -1.6232,
    ],
  },
};

const COUNT = 128;
const sample = (data) => Array.from({ length: COUNT }, (_, i) => data[Math.floor(((i + 0.5) * data.length) / COUNT)]);

/** Runs a network on the made-up picture and gives some numbers of its result. */
export async function tryOut(ort, session, name) {
  const { dims, white } = KNOWN[name];
  const length = dims.reduce((a, b) => a * b, 1);
  const data = Float32Array.from({ length }, (_, i) => (((i * 7919) % 1000) / 1000) * white);
  const input = new ort.Tensor('float32', data, dims);
  const output = (await session.run({ [session.inputNames[0]]: input }))[session.outputNames[0]];
  return sample(output.data);
}

/** How far numbers are from the known ones, as a part of their size. Not a number if some are not. */
export function howFarOff(name, numbers) {
  const { numbers: known } = KNOWN[name];
  const size = (values) => Math.sqrt(values.reduce((sum, v) => sum + v * v, 0));
  return size(known.map((v, i) => v - numbers[i])) / size(known);
}

/** Whether a session gives the right numbers. One that fails does not. */
export async function isRight(ort, session, name) {
  try {
    return howFarOff(name, await tryOut(ort, session, name)) <= MOST_OFF;
  } catch {
    return false;
  }
}
