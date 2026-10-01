import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import { FILM_DURATION, FILM_ENDING, FILM_CAPTIONS, FILM_CUES, FILM_SCRIPT, CAPTION_ROLL_SECONDS, MOTION_START } from '../src/filmTimeline.js';
import { FILM_REVIEW_TIMES } from './film-review.mjs';
import { launchFilmBrowser, verifyFilmRenderer } from './film-browser.mjs';

const args = process.argv.slice(2);
assert.ok(args.length === 0 || (args.length === 1 && args[0] === '--gpu'), 'Usage: node scripts/check-film.mjs [--gpu]');
const gpu = args[0] === '--gpu';
await mkdir(new URL('../keyframes/', import.meta.url), { recursive: true });
const browser = await launchFilmBrowser(gpu);
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  // Chromium requests an implicit favicon even for the clean render page.
  await page.route('**/favicon.ico', (route) => route.fulfill({ status: 204 }));
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
  await page.goto('http://127.0.0.1:4173/?frame&export&film');
  await page.waitForFunction(() => Boolean(window.perceptionFilm), null, { timeout: 60000 });
  await page.evaluate(() => document.fonts.ready);
  await verifyFilmRenderer(page, gpu);
  const render = (seconds) => page.evaluate((time) => window.perceptionFilm.renderFrame(time), seconds);
  const assertSamePixels = async (first, second, message) => {
    const digest = (png) => createHash('sha256').update(png).digest('hex');
    if (digest(first) === digest(second)) return;
    assert.ok(gpu, message);
    // Fresh versus cached shadows can differ by one 8-bit RGB level at edge
    // pixels on hardware. Missing layers differ by much more; software is exact.
    const maxDifference = await page.evaluate(async ({ first, second }) => {
      const pixels = async (url) => {
        const image = new Image();
        image.src = url;
        await image.decode();
        const canvas = document.createElement('canvas');
        canvas.width = image.width;
        canvas.height = image.height;
        const context = canvas.getContext('2d');
        context.drawImage(image, 0, 0);
        return context.getImageData(0, 0, canvas.width, canvas.height).data;
      };
      const [a, b] = await Promise.all([pixels(first), pixels(second)]);
      let maximum = 0;
      for (let i = 0; i < a.length; i++) maximum = Math.max(maximum, Math.abs(a[i] - b[i]));
      return maximum;
    }, { first, second });
    assert.ok(maxDifference <= 1, `${message}; maximum channel difference ${maxDifference}`);
  };
  if (gpu) {
    await page.setViewportSize({ width: 1920, height: 1080 });
    await page.waitForFunction(() => document.querySelector('canvas').width === 1920);
    // Single repeated seeks missed intermittent missing layers on hardware GL.
    for (const time of [FILM_CUES.findTarget.start, FILM_CUES.surfacePoint.start, MOTION_START + 1]) {
      const expectedPng = (await render(time)).png;
      for (let attempt = 0; attempt < 100; attempt++) {
        const actualPng = (await render(time)).png;
        await assertSamePixels(expectedPng, actualPng, `Hardware capture must retain every scene layer at ${time}s (attempt ${attempt})`);
      }
      console.log(`Checked 100 stable native-1080p GPU captures at ${time}s (one RGB level tolerance)`);
    }
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.waitForFunction(() => document.querySelector('canvas').width === 1280);
  }
  const captionCache = (await render(0)).captionPixels;
  assert.equal(captionCache.width, 1280);
  assert.equal(captionCache.height, 96);
  assert.equal(captionCache.textures, FILM_CAPTIONS.length);
  const captionTransition = FILM_CUES.trackTarget.start;
  const transitionSamples = [captionTransition, captionTransition + CAPTION_ROLL_SECONDS / 2, captionTransition + CAPTION_ROLL_SECONDS];
  for (const time of [...FILM_REVIEW_TIMES, ...transitionSamples]) {
    const result = await render(time);
    assert.deepEqual(result.captionPixels, captionCache, 'Caption motion and cue changes must not rerasterize text');
    assert.equal(result.state.time, time);
    await writeFile(new URL(`../keyframes/film-${time.toFixed(3)}s.png`, import.meta.url), Buffer.from(result.png.split(',')[1], 'base64'));
    console.log(`Reviewed ${time}s: ${result.state.shot}`);
  }
  const seekSamples = [...FILM_CAPTIONS.map(({ start, end }) => (start + end) / 2), ...transitionSamples];
  for (const time of seekSamples) {
    const first = await render(time);
    await render(FILM_DURATION - 0.5);
    await render(1);
    const repeated = await render(time);
    await assertSamePixels(first.png, repeated.png, `Seeking must reproduce the same pixels at ${time}s`);
  }
  const captionRegion = (seconds) => page.evaluate((time) => {
    window.perceptionFilm.renderFrame(time);
    const crop = document.createElement('canvas');
    crop.width = 1280;
    crop.height = 170;
    crop.getContext('2d').drawImage(document.querySelector('canvas'), 0, 550, 1280, 170, 0, 0, 1280, 170);
    return crop.toDataURL('image/png');
  }, seconds);
  assert.equal(await captionRegion(captionTransition - 0.000001), await captionRegion(captionTransition), 'Caption promotion must start from the exact preview pixels, not jump');
  // This camera and scene are static across the final caption fade. A text-free strip
  // must stay pixel-identical instead of flashing when the subtitle vanishes.
  const subtitleBackdrop = (seconds) => page.evaluate((time) => {
    window.perceptionFilm.renderFrame(time);
    const crop = document.createElement('canvas');
    crop.width = 80;
    crop.height = 100;
    crop.getContext('2d').drawImage(document.querySelector('canvas'), 0, 620, 80, 100, 0, 0, 80, 100);
    return crop.toDataURL('image/png');
  }, seconds);
  assert.equal(await subtitleBackdrop((FILM_ENDING.captionFadeStart + FILM_ENDING.captionEnd) / 2), await subtitleBackdrop(FILM_ENDING.captionEnd + 0.2), 'Subtitle backdrop must persist after the caption fades');
  const holdStart = FILM_ENDING.captionEnd;
  const heldEnding = await render(holdStart);
  assert.equal((await render(holdStart + FILM_ENDING.holdSeconds / 2)).png, heldEnding.png, 'The final scene must hold after the caption fades');
  assert.equal((await render(holdStart + FILM_ENDING.holdSeconds)).png, heldEnding.png, 'The scene fade must wait until the one-second hold finishes');
  assert.equal((await render(FILM_DURATION)).state.ending, 1);
  await page.setViewportSize({ width: 1600, height: 900 });
  await page.waitForFunction(() => document.querySelector('canvas').width === 1600);
  const enlarged = await render(6);
  assert.deepEqual(enlarged.hudPixels, { width: 1600, height: 900 });
  assert.equal(enlarged.captionPixels.width, 1600);
  assert.equal(enlarged.captionPixels.height, 120);
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.waitForFunction(() => document.querySelector('canvas').width === 1280);
  assert.deepEqual((await render(6)).hudPixels, { width: 1280, height: 720 });
  assert.deepEqual(errors, []);
  const retina = await browser.newPage({ viewport: { width: 800, height: 450 }, deviceScaleFactor: 2 });
  await retina.route('**/favicon.ico', (route) => route.fulfill({ status: 204 }));
  retina.on('pageerror', (error) => errors.push(error.message));
  retina.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
  await retina.goto('http://127.0.0.1:4173/?frame&export&film');
  await retina.waitForFunction(() => Boolean(window.perceptionFilm));
  const highDpi = await retina.evaluate(() => window.perceptionFilm.renderFrame(6));
  assert.deepEqual(highDpi.hudPixels, { width: 1600, height: 900 });
  assert.equal(highDpi.captionPixels.width, 1600);
  assert.equal(highDpi.captionPixels.height, 120);
  await writeFile(new URL('../keyframes/film-hidpi.png', import.meta.url), Buffer.from(highDpi.png.split(',')[1], 'base64'));
  await retina.close();
  assert.deepEqual(errors, []);
  await page.goto('http://127.0.0.1:4173/?film');
  await page.locator('canvas').waitFor();
  assert.equal(await page.getByRole('slider', { name: 'Timeline' }).getAttribute('max'), String(FILM_DURATION));
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await page.waitForTimeout(500);
  await page.getByRole('button', { name: 'Pause', exact: true }).click();
  const paused = await page.getByRole('slider', { name: 'Timeline' }).inputValue();
  await page.waitForTimeout(200);
  assert.equal(await page.getByRole('slider', { name: 'Timeline' }).inputValue(), paused);
  await page.getByRole('slider', { name: 'Timeline' }).fill(String(MOTION_START + 1));
  await page.getByRole('button', { name: 'Reset view' }).click();
  assert.equal(await page.getByRole('slider', { name: 'Timeline' }).inputValue(), '0');
  await page.getByRole('button', { name: 'Storyboard frames' }).click();
  assert.equal(await page.getByRole('button', { name: '01 · Two views' }).count(), 1);
  await page.getByRole('button', { name: 'Full video', exact: true }).click();
  assert.equal(await page.getByRole('slider', { name: 'Timeline' }).getAttribute('max'), String(FILM_DURATION));
  await page.getByText('Narration script', { exact: true }).click();
  assert.equal(await page.locator('details').filter({ has: page.getByText('Narration script', { exact: true }) }).locator('p').textContent(), FILM_SCRIPT);
  assert.deepEqual(errors, []);
  console.log(`Checked ${gpu ? 'hardware-stable' : 'exact'} repeated renders, film playback, pause, scrubbing, reset, and gallery switching.`);
} finally { await browser.close(); }
