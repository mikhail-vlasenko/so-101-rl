# Perception explainer

Code-native React + Three.js dark-studio film, with an orbitable keyframe gallery
and earlier visual studies. No image-model assets. The default page opens the
captioned film paused. The live canvas preview is silent; MP4 exports can also
be silent or have narration attached separately.

## Run and review

```bash
cd explainer
npm ci
npm run dev
```

Open the URL printed by Vite. `?film` opens the film, `?keyframe=views` opens the
gallery, and `?frame` hides the preview shell. Drag to pause and orbit; playback
returns to the authored camera. Reset view resets the film; Export PNG saves
the current composition. The gallery's surface frame also has Replay orbit.

The film's “Narration script” panel is generated from its captions. To print
the same script with its word count and current duration:

```bash
npm run script
```

## Where to edit

- `src/filmTimeline.js`: the only source of narration, cue boundaries, chapters,
  animation timing and duration limit. Each caption has a stable ID. Its end is
  derived from the next cue's start. Related events reference cues or preceding
  events: cloud building follows the cloud cue, movement follows the movement
  cue, and shutter rays follow the sponge fade. Keep those links when retiming.
- `storyboard.md`: audience, visual intent and explanation boundaries, not a
  second copy of the script or a timestamp-by-timestamp shot list.
- `src/sceneConfig.js` and `src/PerceptionScene.jsx`: shared scale, rig geometry,
  materials, lighting and floor. `src/storyFrames.js` owns gallery compositions
  and reusable camera-image/ray primitives.
- `src/filmShots.js`, `src/surfaceReconstruction.js` and `src/imageCenterCue.js`:
  authored film geometry. `src/FilmScene.jsx` applies timeline timing to it.
  `src/captionLayer.js` caches native-resolution glyphs and animates caption quads.
- `src/main.jsx` and `src/style.css`: preview controls, transcript and technical
  notes. Styles and alternative sets live in `sceneStyles.js` and `sceneEnvironments.js`.

Routine script or timing changes should need only `filmTimeline.js`. Tests check
cue structure, causal ordering, geometry and smooth motion, not a copied script
or a fixed word count. Review/export sample times are derived from the timeline
in `scripts/film-review.mjs`.

## Verify

```bash
npm run test:film
npm run test:motion
npm run build
npm run preview -- --port 4173 --strictPort
```

With the production preview running, `node scripts/check-film.mjs` checks
deterministic seeking, caption continuity and caching, native text resolution,
playback controls, the persistent subtitle backdrop, and the final scene hold.
It saves review PNGs in `keyframes/`. `node scripts/check-preview.mjs` checks the
earlier motion draft.
Append `--gpu` to `check-film.mjs` to check the export's actual NVIDIA backend,
including 100 repeated native-1080p captures in each of three film stages.

## Gallery and visual studies

With the development server running, `npm run render:story` renders gallery
thumbnails. Pass frame names to render a subset, such as
`npm run render:story -- views surface refresh`. The gallery does not require
thumbnails to render its live scenes.

`?draft` opens the earlier motion study. Static style links are
`?style=studio&still`, `?style=porcelain`, and `?style=blueprint`.
These studies are separate from the film's editorial timeline.

## Export and version control

Do not export a video for routine iterations; render an MP4 only when requested.
With Chromium at `/usr/bin/chromium`, FFmpeg on PATH and the production preview
running, use `npm run render:film -- public/renders/<new-name>.mp4`. The exporter
uses timeline duration, frame rate and captions, writing a native 1080p H.264 MP4 and WebVTT
companion. It refuses to overwrite an existing video. `npm run render:motion`
exports the earlier study.

For NVIDIA hardware rendering and NVENC encoding, append `--gpu` to the film
export command. This mode prints and verifies the actual NVIDIA WebGL renderer
and fails instead of silently falling back to CPU rendering. It requires access
to the host's graphics devices and display. The headless setup follows
[Chromium's GPU guidance](https://chromium.googlesource.com/chromium/src/+/refs/heads/main/docs/gpu/using-gpu-hardware-in-headless-chrome.md).
PNG capture explicitly waits for GPU completion: without that barrier, hardware
OpenGL intermittently captured incomplete layers despite ordered timestamps.
Playback does not use this blocking capture step.

To attach a recording, run `node scripts/mux-narration.mjs <silent.mp4>
<narration> <output.mp4> <lead-in-seconds>` on one line. It gently lowers pause
noise before two-pass loudness normalization, preserves the video frames and
voice speed, pads the ending with silence, and checks the encoded loudness,
peaks and duration. It rebuilds the audio clock from the padded sample count
and checks packet continuity, so the lead-in is encoded silence rather than
a timestamp gap. The sample-clock expression follows
[FFmpeg's asetpts documentation](https://ffmpeg.org/ffmpeg-filters.html#setpts_002c-asetpts).
It refuses to overwrite files or cut off a recording that is too long.

### Audio treatment to reuse

The approved treatment used `pretty good??.flac`, trimming only the ends:
keep source seconds 3.00–54.35 (51.35 seconds), saved losslessly as
`narration-trimmed.flac`. Keep the original recording unchanged; choose new trim
boundaries and lead-in against the captions for each new take. Do not stretch
the voice or remove pauses inside the take automatically.

The reusable processing recipe is implemented in `scripts/mux-narration.mjs`:

- Gently reduce room hiss during pauses with an RMS soft gate/expander, not a
  hard mute. Its threshold, maximum attenuation, ratio, attack, release and
  knee are defined in the script's `pauseNoiseReduction` filter.
- Apply two-pass loudness normalization after noise reduction. The integrated
  loudness, true-peak headroom and loudness-range targets are defined once in
  the script's `target` object. Measure the encoded result as well.
- Encode 48 kHz AAC at 192 kb/s, add the chosen lead-in and silent tail, and copy
  video packets without re-encoding. Preserve recording speed and film duration.

Use that script for the next recording so the exact filter settings remain a
single source of truth rather than a second recipe to maintain here.

For the subsequent `v2 better.flac` take, the end-only trim is 2.55–53.10
seconds (`v2-better-trimmed.flac`, 50.55 seconds). The current film lead-in is
1.25 seconds, shifted 0.50 seconds later than the initial v9 export. Reproduce
the lossless trim with:

```bash
ffmpeg -nostdin -n -ss 2.55 -to 53.10 -i 'v2 better.flac' -c:a flac v2-better-trimmed.flac
```

The download links say “Last exported” because those artifacts may lag the live
film. Their paths live in `filmTimeline.js`; use a new path for each export.

Track authored source, scripts, docs, package manifest and lockfile. Dependencies,
build output, review PNGs, gallery thumbnails and video exports are ignored.
Render/check scripts create output directories. A fresh checkout needs no
exported assets to play the live film.
