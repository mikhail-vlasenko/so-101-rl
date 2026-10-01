/** Lower pause noise, normalize loudness, and copy video without re-encoding. */
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { FILM_DURATION } from '../src/filmTimeline.js';

const run = promisify(execFile);
const root = fileURLToPath(new URL('../', import.meta.url));
if (process.argv.length !== 6) {
  throw new Error('Usage: node scripts/mux-narration.mjs <silent.mp4> <narration> <output.mp4> <lead-in-seconds>');
}
const video = path.resolve(root, process.argv[2]);
const audio = path.resolve(root, process.argv[3]);
const output = path.resolve(root, process.argv[4]);
const leadIn = Number(process.argv[5]);
assert.ok(Number.isFinite(leadIn) && leadIn >= 0, 'Lead-in must be a nonnegative number');
assert.notEqual(output, video, 'Preserve the source video');
assert.notEqual(output, audio, 'Preserve the source recording');

async function duration(file) {
  const { stdout } = await run('ffprobe', ['-v', 'error', '-show_entries', 'format=duration', '-of', 'json', file]);
  const seconds = Number(JSON.parse(stdout).format.duration);
  assert.ok(Number.isFinite(seconds) && seconds > 0, `Missing duration: ${file}`);
  return seconds;
}

const [videoDuration, audioDuration] = await Promise.all([duration(video), duration(audio)]);
assert.ok(Math.abs(videoDuration - FILM_DURATION) < 1e-3, 'Source video must match the live timeline');
assert.ok(leadIn + audioDuration <= videoDuration, 'Narration must fit without cutting off its ending');

// -2 dBTP leaves headroom for the AAC encoder; verify the encoded result below.
const target = { integrated: -16, truePeak: -2, range: 11 };
const normalization = `loudnorm=I=${target.integrated}:TP=${target.truePeak}:LRA=${target.range}`;
// Soft expansion below -55 dBFS lowers room noise by at most 20 dB. Fast
// opening and a gentle release preserve consonants without hard-muting pauses.
const pauseNoiseReduction = 'agate=threshold=0.00177827941:ratio=2.5:range=0.1:attack=5:release=180:knee=2:detection=rms:link=maximum';
async function measure(file, preprocessing) {
  const filter = `${preprocessing}${normalization}:print_format=json`;
  const { stderr } = await run('ffmpeg', ['-hide_banner', '-nostdin', '-i', file, '-vn', '-af', filter, '-f', 'null', '-']);
  return JSON.parse(stderr.slice(stderr.lastIndexOf('{'), stderr.lastIndexOf('}') + 1));
}

const measured = await measure(audio, `${pauseNoiseReduction},`);
const correction = `${normalization}:measured_I=${measured.input_i}:measured_TP=${measured.input_tp}:measured_LRA=${measured.input_lra}:measured_thresh=${measured.input_thresh}:offset=${measured.target_offset}:linear=false`;
// Rebuild timestamps from the padded sample count so lead-in silence is encoded
// continuously, rather than becoming a gap before the first audible samples.
const filter = `${pauseNoiseReduction},${correction},aresample=48000,adelay=${Math.round(leadIn * 1000)}:all=1,apad,asetpts=N/SR/TB`;
await run('ffmpeg', [
  '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
  '-i', video, '-i', audio, '-map', '0:v:0', '-map', '1:a:0',
  '-c:v', 'copy', '-af', filter, '-c:a', 'aac', '-b:a', '192k',
  '-t', String(videoDuration), '-movflags', '+faststart', output,
]);
const encoded = await measure(output, '');
const { stdout: packetInfo } = await run('ffprobe', ['-v', 'error', '-select_streams', 'a:0', '-show_packets', '-show_entries', 'packet=pts_time,duration_time', '-of', 'json', output]);
const packets = JSON.parse(packetInfo).packets;
for (let index = 1; index < packets.length; index++) {
  const gap = Number(packets[index].pts_time) - Number(packets[index - 1].pts_time);
  assert.ok(gap > 0 && gap <= 1024 / 48000 + 1e-6, 'Encoded audio must contain continuous samples, including the lead-in');
}
assert.ok(Math.abs(Number(encoded.input_i) - target.integrated) <= 0.5, 'Encoded loudness is outside target tolerance');
assert.ok(Number(encoded.input_tp) <= -1, 'Encoded audio needs more true-peak headroom');
assert.ok(Math.abs(await duration(output) - videoDuration) < 1e-3, 'Muxing changed the film duration');
console.log(`Saved ${output}`);
console.log(`Encoded audio: ${encoded.input_i} LUFS, ${encoded.input_tp} dBTP; lead-in ${leadIn}s`);
