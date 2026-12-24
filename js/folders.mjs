/** Where the models and the npm packages are: from the command line, from the environment, or beside this repository. */
import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';

export const root = resolve(import.meta.dirname, '..');
/** The options for node:util's parseArgs. */
export const folderOptions = { models: { type: 'string' }, packages: { type: 'string' } };
export const folderHelp = `  --models <folder>    homr's .onnx files (HOMR_MODELS, or ../homr-web-trial/models)
  --packages <folder>  a node_modules with onnxruntime (HOMR_PACKAGES, or ../homr-web-trial/repo/node_modules)`;

function found(folder, what) {
  if (!existsSync(folder)) throw new Error(`No ${what} in ${folder}`);
  return folder;
}

/** The path of a file in the first of the folders that has it, or in the last one. */
export const pathIn = (folders, file) =>
  folders.map((folder) => join(folder, file)).find((path, i) => existsSync(path) || i === folders.length - 1);

/** The models are in two folders: the decoder made from homr's in this repository, and homr's own files. */
export function folders({ models, packages } = {}) {
  const trial = join(root, '../homr-web-trial');
  return {
    models: [
      found(join(root, 'models'), 'decoder (tools/make_decoder_loop.py makes it)'),
      found(resolve(models ?? process.env.HOMR_MODELS ?? join(trial, 'models')), 'models'),
    ],
    packages: found(resolve(packages ?? process.env.HOMR_PACKAGES ?? join(trial, 'repo/node_modules')), 'packages'),
  };
}
