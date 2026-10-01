/** Native 1080p H.264 film; exact timeline frames from the production site. */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { FILM_DURATION, FILM_FPS, FILM_CAPTIONS, FILM_VIDEO } from '../src/filmTimeline.js';
import { FILM_REVIEW_TIMES } from './film-review.mjs';
import { launchFilmBrowser, verifyFilmRenderer } from './film-browser.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const args = process.argv.slice(2);
const gpu = args.at(-1) === '--gpu';
if (gpu) args.pop();
assert.ok(args.length <= 1 && args.every((arg) => !arg.startsWith('--')), 'Usage: node scripts/render-film.mjs [output.mp4] [--gpu]');
const output = path.resolve(root, args[0] || `public${FILM_VIDEO}`);
const viewport = { width: 1920, height: 1080 };
await mkdir(path.dirname(output), { recursive: true });
await mkdir(path.join(root, 'keyframes'), { recursive: true });
const encoderArgs = gpu
  ? ['-c:v', 'h264_nvenc', '-gpu', '0', '-preset', 'p6', '-tune', 'hq', '-rc', 'vbr', '-cq', '19', '-b:v', '0']
  : ['-c:v', 'libx264', '-preset', 'medium', '-crf', '19'];
const browser = await launchFilmBrowser(gpu);
let encoder;
try {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('http://127.0.0.1:4173/?frame&export&film');
  await page.waitForFunction(() => Boolean(window.perceptionFilm), null, { timeout: 60000 });
  await page.evaluate(() => document.fonts.ready);
  await verifyFilmRenderer(page, gpu);
  const nativePixels = await page.evaluate(() => window.perceptionFilm.renderFrame(0).hudPixels);
  assert.deepEqual(nativePixels, viewport, 'Export must render at native resolution, not upscale');
  encoder = spawn('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-n', '-f', 'image2pipe', '-framerate', String(FILM_FPS), '-vcodec', 'png', '-i', 'pipe:0', ...encoderArgs, '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', output], { stdio: ['pipe', 'inherit', 'inherit'] });
  const completion = once(encoder, 'close');
  const reviewFrames = new Set(FILM_REVIEW_TIMES.map((seconds) => Math.round(seconds * FILM_FPS)));
  const renderStart = performance.now();
  for (let index = 0; index < FILM_DURATION * FILM_FPS; index++) {
    if (errors.length) throw new Error(errors.join('\n'));
    const result = await page.evaluate((seconds) => window.perceptionFilm.renderFrame(seconds), index / FILM_FPS);
    const png = Buffer.from(result.png.split(',')[1], 'base64');
    if (!encoder.stdin.write(png)) await once(encoder.stdin, 'drain');
    if (reviewFrames.has(index)) await writeFile(path.join(root, 'keyframes', `film-${(index / FILM_FPS).toFixed(1)}s.png`), png);
    if (index % FILM_FPS === 0) console.log(`Rendered ${index / FILM_FPS}s / ${FILM_DURATION}s`);
  }
  encoder.stdin.end();
  const [code] = await completion;
  if (code !== 0) throw new Error(`ffmpeg exited with code ${code}`);
  const timestamp = (seconds) => {
    const millis = Math.round(seconds * 1000);
    return `00:${String(Math.floor(millis / 60000)).padStart(2, '0')}:${String(Math.floor(millis / 1000) % 60).padStart(2, '0')}.${String(millis % 1000).padStart(3, '0')}`;
  };
  const captions = 'WEBVTT\n\n' + FILM_CAPTIONS.map((cue) => `${timestamp(cue.start)} --> ${timestamp(cue.end)}\n${cue.text}\n`).join('\n');
  await writeFile(output.replace(/\.mp4$/, '.vtt'), captions);
  console.log(`Saved ${output}; rendered and encoded in ${((performance.now() - renderStart) / 1000).toFixed(1)}s`);
} finally {
  if (encoder && encoder.exitCode === null) encoder.kill('SIGTERM');
  await browser.close();
}
