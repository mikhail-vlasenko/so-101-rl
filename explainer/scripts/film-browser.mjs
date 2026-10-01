/** Shared Chromium backend for frame export and browser regression checks. */
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';

export function launchFilmBrowser(gpu) {
  const args = gpu
    ? ['--no-sandbox', '--enable-gpu', '--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist', '--disable-software-rasterizer']
    : ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
  return chromium.launch({ executablePath: '/usr/bin/chromium', headless: true, args });
}

export async function verifyFilmRenderer(page, gpu) {
  const name = await page.evaluate(() => {
    const gl = document.querySelector('canvas').getContext('webgl2');
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    return gl.getParameter(info.UNMASKED_RENDERER_WEBGL);
  });
  console.log(`WebGL renderer: ${name}`);
  if (gpu) assert.ok(/NVIDIA/i.test(name) && !/SwiftShader|llvmpipe|software/i.test(name), 'GPU export must use NVIDIA hardware rendering');
}
