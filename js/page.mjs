/** The test page: gives pictures to the worker and shows what it found on them. */
const form = document.querySelector('form');
const files = form.querySelector('input[type=file]');
const button = form.querySelector('button');
const status = document.querySelector('[role=status]');
const download = document.querySelector('#download');
const log = document.querySelector('pre');
const result = document.querySelector('#result');
const pages = document.querySelector('#pages');

let worker;
let started;
const seconds = () => `${((performance.now() - started) / 1000).toFixed(1)} s`;

/** The picture with the edges of the sheet and the top staff of each system, as the reading gave them. */
async function draw(file, { turned, lines, straightened }) {
  const picture = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const [width, height] = turned % 2 ? [picture.height, picture.width] : [picture.width, picture.height];
  const scale = Math.min(1, 1200 / width);
  const canvas = document.createElement('canvas');
  canvas.width = width * scale;
  canvas.height = height * scale;
  const context = canvas.getContext('2d');
  context.save();
  context.translate(canvas.width / 2, canvas.height / 2);
  context.rotate((turned * Math.PI) / 2);
  context.scale(scale, scale);
  context.drawImage(picture, -picture.width / 2, -picture.height / 2);
  context.restore();
  picture.close();
  context.lineWidth = 3;
  context.font = '20px sans-serif';
  context.strokeStyle = context.fillStyle = 'crimson';
  for (const { left, right, top, bottom, measure } of lines) {
    const [x, y] = [left * canvas.width, top * canvas.height];
    context.strokeRect(x, y, (right - left) * canvas.width, (bottom - top) * canvas.height);
    context.fillText(String(measure + 1), x, y - 4);
  }
  if (straightened) {
    context.strokeStyle = 'royalblue';
    context.beginPath();
    for (const [x, y] of straightened) context.lineTo(x * scale, y * scale);
    context.closePath();
    context.stroke();
  }
  pages.append(canvas);
}

function finished() {
  button.disabled = false;
}

const answers = {
  status: ({ text }) => {
    status.textContent = text;
  },
  progress: ({ page, stage, done, total }) => {
    status.textContent = `Page ${page} of ${files.files.length}: ${stage} ${done + 1} of ${total}, ${seconds()}`;
  },
  download: ({ done, total }) => {
    download.textContent = done < total ? `Downloading ${(done / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB` : '';
  },
  page: ({ page, result: found }) => {
    const stages = Object.entries(found.seconds).map(([stage, s]) => `${stage} ${s.toFixed(1)} s`);
    const what = found.staves ? `${found.staves} staffs, ${found.lines.length} systems` : 'no staffs, skipped';
    log.textContent += `Page ${page}: ${[what, ...stages].join(', ')}\n`;
    draw(files.files[page - 1], found);
  },
  done: ({ musicXml }) => {
    status.textContent = `Done in ${seconds()}`;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([musicXml], { type: 'application/vnd.recordare.musicxml+xml' }));
    link.download = `${files.files[0].name.replace(/\.\w+$/, '')}.musicxml`;
    link.textContent = `${link.download}: ${musicXml.split('<note').length - 1} notes`;
    result.replaceChildren(link);
    finished();
  },
  error: ({ message, kind }) => {
    status.textContent = `Failed: ${message}`;
    if (kind === 'stopped') {
      worker.terminate();
      worker = undefined;
    }
    finished();
  },
};

function createWorker() {
  const created = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
  created.addEventListener('message', ({ data }) => answers[data.type](data));
  // The worker could not start at all.
  created.addEventListener('error', ({ message }) => answers.error({ message, kind: 'stopped' }));
  return created;
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  button.disabled = true;
  log.textContent = '';
  result.replaceChildren();
  pages.replaceChildren();
  started = performance.now();
  worker ??= createWorker();
  const { straighten, gpu } = form.elements;
  worker.postMessage({ files: [...files.files], straighten: straighten.checked, gpu: gpu.checked, strips: false });
});
