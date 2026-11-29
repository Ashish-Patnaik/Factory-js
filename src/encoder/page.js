// encoder/page.js - browser-side media engine, running inside a headless Chromium/Chrome/Edge
// "encoder page" launched by host.js. Replaces ffmpeg in the Node port:
//   * composes every video frame on an OffscreenCanvas (classic fit/pad, 6-scene Pro Motion
//     Graphics Director for 9:16 Shorts, burned captions, avatar gif, Ken Burns slideshows,
//     9:16 video clips);
//   * encodes H.264 (yuv420p, limited range) via WebCodecs and muxes MP4 with mediabunny;
//   * encodes AAC 44.1 kHz stereo audio with procedural dark-tech BGM + transition SFX;
//   * extracts 16 kHz mono PCM for on-device ASR fallback;
//   * probes and auto-heals files for the Instagram Graph API.
import * as mb from '__MEDIABUNNY_URL__';
import { registerAacEncoder } from '__AAC_ENCODER_URL__';

const { Output, Mp4OutputFormat, BufferTarget, VideoSampleSource, AudioBufferSource,
  VideoSample, Input, ALL_FORMATS, BlobSource, UrlSource, VideoSampleSink, AudioBufferSink,
  Conversion, Quality } = mb;

function log(...a) { console.log('[enc]', ...a); }

const LIMITED_BT709 = { fullRange: false, matrix: 'bt709', primaries: 'bt709', transfer: 'bt709' };

function sampleFromCanvas(ctx, canvas, tSec, fps) {
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return new VideoSample(img.data.buffer, {
    format: 'RGBA',
    codedWidth: canvas.width,
    codedHeight: canvas.height,
    timestamp: tSec,
    duration: 1 / fps,
    colorSpace: LIMITED_BT709,
  });
}

// ---------------------------------------------------------------------------
// Helpers & Easing
// ---------------------------------------------------------------------------
const QUALITY_LADDER = [
  { max: 14, per: 0.42 }, { max: 18, per: 0.32 }, { max: 22, per: 0.25 },
  { max: 28, per: 0.19 }, { max: 34, per: 0.12 }, { max: 52, per: 0.08 },
];

function crfToBitrate(quality, w, h, fps) {
  const unit = (w * h) / (1920 * 1080);
  const per = QUALITY_LADDER.find((q) => quality <= q.max).per;
  return Math.round(Math.min(14e6, Math.max(600e3, 14e6 * unit * per * (fps / 30))));
}

export function parseBitrate(str) {
  const m = /^(\d+(?:\.\d+)?)\s*([kKmM]?)/.exec(String(str).trim());
  if (!m) return null;
  const n = parseFloat(m[1]);
  return /m/i.test(m[2]) ? n * 1e6 : /k/i.test(m[2]) ? n * 1e3 : n;
}

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const easeOutCubic = (t) => 1 - Math.pow(1 - clamp(t, 0, 1), 3);
const easeInOutCubic = (t) => {
  t = clamp(t, 0, 1);
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
};
const easeOutBack = (t, s = 1.55) => {
  t = clamp(t, 0, 1);
  return 1 + (s + 1) * Math.pow(t - 1, 3) + s * Math.pow(t - 1, 2);
};

function rrect(ctx, x, y, w, h, r) {
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function fitFontSize(ctx, text, fontTpl, startPx, maxW, minPx = 18) {
  let px = startPx;
  while (px > minPx) {
    ctx.font = fontTpl.replace('{px}', String(px));
    if (ctx.measureText(text).width <= maxW) return px;
    px -= 2;
  }
  ctx.font = fontTpl.replace('{px}', String(minPx));
  return minPx;
}

function wrapLines(ctx, text, maxW, maxLines = 3) {
  const words = String(text || '').split(/\s+/).filter(Boolean);
  const out = [];
  let cur = '';
  for (const w of words) {
    const cand = cur ? `${cur} ${w}` : w;
    if (cur && ctx.measureText(cand).width > maxW) {
      out.push(cur);
      cur = w;
      if (out.length >= maxLines) break;
    } else {
      cur = cand;
    }
  }
  if (cur && out.length < maxLines) out.push(cur);
  return out;
}

async function decodeImage(bytes, type = 'image/jpeg') {
  return createImageBitmap(new Blob([bytes], { type }));
}

const FONT_UI = '"Space Grotesk", "Inter", "Noto Sans", "Liberation Sans", sans-serif';
const FONT_MONO = '"JetBrains Mono", "DejaVu Sans Mono", "Liberation Mono", monospace';

// ---------------------------------------------------------------------------
// Procedural BGM + Transition SFX Synthesizer (Pure Float32Array @ 44.1 kHz)
// ---------------------------------------------------------------------------
function makeRng(seed = 1337) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function mixProceduralAudio(L, R, sampleRate, sb) {
  const N = L.length;
  const rand = makeRng(4242);

  // 1) Subtle dark-tech ambient pulse bed (ducked cleanly under TTS voiceover)
  if (sb.bgm) {
    const notes = [55.0, 55.0, 65.41, 55.0, 49.0, 49.0, 61.74, 55.0]; // A1 moody tech pulse
    const stepSec = 0.2586; // 116 BPM eighth notes
    let lpState = 0;
    let phase = 0;
    let padP1 = 0, padP2 = 0;
    const fadeIn = Math.min(N, Math.round(0.45 * sampleRate));
    const fadeOut = Math.min(N, Math.round(0.9 * sampleRate));

    for (let i = 0; i < N; i++) {
      const t = i / sampleRate;
      const stepIdx = Math.floor(t / stepSec);
      const local = t - stepIdx * stepSec;
      const freq = notes[stepIdx % notes.length];

      // Saw-triangle bass pulse through 1-pole resonant lowpass
      phase = (phase + freq / sampleRate) % 1;
      const saw = phase * 2 - 1;
      const env = local < 0.015 ? local / 0.015 : Math.exp(-(local - 0.015) * 10.5);
      const cutoff = (stepIdx % 4 === 0 ? 300 : 185) * (0.45 + 0.55 * env);
      const alpha = clamp((2 * Math.PI * cutoff) / (2 * Math.PI * cutoff + sampleRate), 0.002, 0.25);
      lpState += alpha * (saw - lpState);

      // Gentle dark ambient fifth pad
      padP1 += (110 / sampleRate) * Math.PI * 2;
      padP2 += (164.81 / sampleRate) * Math.PI * 2;
      const pad = (Math.sin(padP1) * 0.6 + Math.sin(padP2) * 0.4) * 0.014;

      // Soft off-beat hi-hat tick
      let hat = 0;
      if (stepIdx % 2 === 1 && local < 0.022) {
        hat = (rand() * 2 - 1) * (1 - local / 0.022) * 0.009;
      }

      let masterEnv = 1;
      if (i < fadeIn) masterEnv = i / fadeIn;
      else if (i > N - fadeOut) masterEnv = Math.max(0, (N - i) / fadeOut);

      const bassGain = stepIdx % 4 === 0 ? 0.056 : 0.036;
      const sig = (lpState * env * bassGain + pad) * masterEnv;
      L[i] += sig + hat * masterEnv;
      R[i] += sig - hat * 0.7 * masterEnv;
    }
  }

  // 2) Micro-SFX cues synced to exact storyboard cuts & beats
  if (sb.sfx && Array.isArray(sb.sfxCues)) {
    for (const cue of sb.sfxCues) {
      const startIdx = Math.max(0, Math.round(cue.t * sampleRate));
      if (startIdx >= N) continue;

      if (cue.type === 'whoosh' || cue.type === 'whoosh_heavy') {
        const heavy = cue.type === 'whoosh_heavy';
        const dur = heavy ? 0.34 : 0.21;
        const len = Math.min(N - startIdx, Math.round(dur * sampleRate));
        let lp = 0, hp = 0, subPhase = 0;
        for (let j = 0; j < len; j++) {
          const p = j / len;
          const env = Math.sin(p * Math.PI);
          const noise = rand() * 2 - 1;
          const f = heavy ? lerp(200, 1600, Math.sin(p * Math.PI)) : lerp(380, 2100, Math.sin(p * Math.PI));
          const a = clamp((2 * Math.PI * f) / (2 * Math.PI * f + sampleRate), 0.01, 0.45);
          lp += a * (noise - lp);
          hp = lp - hp * 0.85;
          let s = hp * env * (heavy ? 0.14 : 0.09);
          if (heavy && p < 0.85) {
            const subF = lerp(128, 38, p / 0.85);
            subPhase += (subF / sampleRate) * Math.PI * 2;
            s += Math.sin(subPhase) * Math.exp(-p * 5.2) * 0.18;
          }
          L[startIdx + j] += s;
          R[startIdx + j] += s;
        }
      } else if (cue.type === 'pop') {
        const pitch = cue.pitch || 520;
        const len = Math.min(N - startIdx, Math.round(0.085 * sampleRate));
        let ph = 0;
        for (let j = 0; j < len; j++) {
          const p = j / len;
          const f = lerp(pitch, pitch * 1.65, p);
          ph += (f / sampleRate) * Math.PI * 2;
          const s = Math.sin(ph) * Math.exp(-p * 6.5) * 0.095;
          L[startIdx + j] += s;
          R[startIdx + j] += s;
        }
      } else if (cue.type === 'tick') {
        const len = Math.min(N - startIdx, Math.round(0.02 * sampleRate));
        let prev = 0;
        for (let j = 0; j < len; j++) {
          const n = rand() * 2 - 1;
          const hi = n - prev * 0.9;
          prev = n;
          const s = hi * (1 - j / len) * 0.045;
          L[startIdx + j] += s;
          R[startIdx + j] += s;
        }
      } else if (cue.type === 'chime') {
        const freqs = [523.25, 659.25, 783.99];
        freqs.forEach((f, idx) => {
          const off = startIdx + Math.round(idx * 0.055 * sampleRate);
          const len = Math.min(N - off, Math.round(0.45 * sampleRate));
          for (let j = 0; j < len; j++) {
            const p = j / len;
            const env = j < 600 ? j / 600 : Math.exp(-p * 4.8);
            const s = Math.sin((j / sampleRate) * f * Math.PI * 2) * env * 0.055;
            L[off + j] += s;
            R[off + j] += s;
          }
        });
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Classic Caption + Avatar Drawing (preserved for --long / --gta / --style raw)
// ---------------------------------------------------------------------------
function strokeAndFill(ctx, text, x, y) {
  ctx.strokeText(text, x, y);
  ctx.fillText(text, x, y);
}

function drawKaraokeWord(ctx, text, cx, y, width, frac, hi) {
  const x0 = cx - width / 2;
  ctx.fillStyle = '#ffffff';
  strokeAndFill(ctx, text, cx, y);
  if (frac <= 0) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, y - 2, width * Math.min(1, frac), ctx.canvas.height);
  ctx.clip();
  ctx.fillStyle = hi;
  ctx.fillText(text, cx, y);
  ctx.restore();
}

function drawCaptions(ctx, cap, t) {
  if (!cap) return;
  const { lines, style } = cap;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  for (const line of lines) {
    if (t < line.start || t > line.end) continue;
    const fsLine = line.shrink || style.size;
    ctx.font = `${fsLine}px "${style.font}", sans-serif`;
    const lineAge = t - line.start;
    const alpha = Math.max(0, Math.min(1, Math.min(lineAge / 0.08, (line.end - t) / 0.04)));
    ctx.globalAlpha = alpha;
    const words = line.words;
    const gap = fsLine * 0.24;
    const widths = words.map((w) => ctx.measureText(w.text).width);
    const totalW = widths.reduce((a, b) => a + b, 0) + gap * (words.length - 1);
    let x = style.centerX - totalW / 2;
    const y = style.posY;
    ctx.lineJoin = 'round';
    ctx.miterLimit = 2;
    ctx.strokeStyle = '#000';
    ctx.lineWidth = style.outline * (line.shrink ? fsLine / style.size : 1);
    ctx.shadowColor = 'rgba(0,0,0,0.55)';
    ctx.shadowBlur = 0;
    ctx.shadowOffsetY = style.shadow;
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      const cx = x + widths[i] / 2;
      const active = !style.karaoke && t >= w.start && t < w.end;
      if (style.karaoke) {
        const frac = t >= w.end ? 1 : t <= w.start ? 0 : (t - w.start) / (w.end - w.start);
        drawKaraokeWord(ctx, w.text, cx, y, widths[i], frac, style.css);
      } else if (active) {
        const pop = 1 + 0.15 * Math.max(0, 1 - lineAge / 0.06);
        ctx.save();
        ctx.translate(cx, y - fsLine * 0.36);
        ctx.scale(pop, pop);
        ctx.fillStyle = style.css;
        strokeAndFill(ctx, w.text, 0, fsLine * 0.36);
        ctx.restore();
      } else {
        ctx.fillStyle = '#ffffff';
        strokeAndFill(ctx, w.text, cx, y);
      }
      x += widths[i] + gap;
    }
    ctx.shadowColor = 'transparent';
    ctx.shadowOffsetY = 0;
    ctx.globalAlpha = 1;
  }
}

function drawAvatar(ctx, av, t, width, height) {
  if (!av || !av.frames.length) return;
  const gt = av.total > 0 ? t % av.total : 0;
  let f = av.frames[av.frames.length - 1];
  for (const fr of av.frames) {
    if (fr.timestamp <= gt) f = fr; else break;
  }
  const short = Math.min(width, height);
  const aw = Math.max(16, Math.round(short * av.sizePct / 100 / 2) * 2);
  const m = Math.max(8, Math.round(short * 0.03 / 2) * 2);
  const scale = aw / f.image.displayWidth;
  const dh = Math.max(2, Math.round(f.image.displayHeight * scale / 2) * 2);
  let x = 0, y = 0;
  if (av.corner === 'bottom-right') { x = width - aw - m; y = height - dh - m; }
  else if (av.corner === 'bottom-left') { x = m; y = height - dh - m; }
  else if (av.corner === 'top-right') { x = width - aw - m; y = m; }
  else { x = m; y = m; }
  ctx.drawImage(f.image, x, y, aw, dh);
}

// ---------------------------------------------------------------------------
// PRO 9:16 NEOBRUTALIST EDITORIAL DIRECTOR (1080x1920, zero glows/gradients)
// ---------------------------------------------------------------------------
function easeOutQuart(t) {
  t = clamp(t, 0, 1);
  return 1 - Math.pow(1 - t, 4);
}

// Core Neobrutalist primitive: crisp solid fill + thick ink border + hard offset shadow
function drawBrutalBox(ctx, x, y, w, h, {
  fill = '#FFFFFF',
  ink = '#111111',
  border = 4.5,
  sx = 10,
  sy = 10,
  r = 14,
} = {}) {
  if (sx || sy) {
    ctx.fillStyle = ink;
    rrect(ctx, x + sx, y + sy, w, h, r);
    ctx.fill();
  }
  ctx.fillStyle = fill;
  rrect(ctx, x, y, w, h, r);
  ctx.fill();
  if (border > 0) {
    ctx.strokeStyle = ink;
    ctx.lineWidth = border;
    rrect(ctx, x, y, w, h, r);
    ctx.stroke();
  }
}

function drawProBackdrop(ctx, t, theme) {
  const W = 1080, H = 1920;
  // Crisp solid warm paper fill (zero gradients, zero AI glow)
  ctx.fillStyle = theme.paper || '#F7F4EC';
  ctx.fillRect(0, 0, W, H);

  // Clean architectural graph-paper grid with subtle upward drift
  const step = 64;
  const offY = (t * 14) % step;
  ctx.strokeStyle = theme.grid || '#E4DFD1';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let x = step; x < W; x += step) {
    ctx.moveTo(x, 0); ctx.lineTo(x, H);
  }
  for (let y = -step + offY; y < H; y += step) {
    ctx.moveTo(0, y); ctx.lineTo(W, y);
  }
  ctx.stroke();

  // Crisp editorial corner crosshair marks (+)
  ctx.strokeStyle = theme.ink || '#111111';
  ctx.lineWidth = 3;
  const marks = [[42, 165], [W - 42, 165], [42, 1285], [W - 42, 1285]];
  for (const [mx, my] of marks) {
    ctx.beginPath();
    ctx.moveTo(mx - 10, my); ctx.lineTo(mx + 10, my);
    ctx.moveTo(mx, my - 10); ctx.lineTo(mx, my + 10);
    ctx.stroke();
  }
}

function drawProTopChrome(ctx, t, sb, curIdx) {
  const W = 1080, theme = sb.theme, ink = theme.ink || '#111111';
  const pct = clamp(t / Math.max(sb.totalS, 0.1), 0, 1);

  // Brutalist segmented progress bar with thick ink border
  drawBrutalBox(ctx, 48, 36, W - 96, 20, { fill: '#FFFFFF', ink, border: 3.5, sx: 4, sy: 4, r: 6 });
  const fillW = Math.max(14, (W - 104) * pct);
  ctx.fillStyle = theme.accent;
  rrect(ctx, 52, 40, fillW, 12, 3);
  ctx.fill();

  // Left brand tag (solid ink pill with bright accent dot)
  drawBrutalBox(ctx, 48, 78, 250, 56, { fill: ink, ink, border: 3.5, sx: 5, sy: 5, r: 10 });
  const blink = Math.floor(t * 2.5) % 2 === 0 ? 1 : 0.45;
  ctx.globalAlpha = blink;
  ctx.fillStyle = theme.accent;
  ctx.fillRect(68, 98, 16, 16);
  ctx.globalAlpha = 1;
  ctx.font = `800 24px ${FONT_UI}`;
  ctx.fillStyle = '#FFFFFF';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(sb.brand || '@Nerdysics', 96, 107);

  // Center scene index stamp: "02 // 06"
  const idxLabel = `${String(curIdx + 1).padStart(2, '0')} // ${String(sb.scenes.length).padStart(2, '0')}`;
  drawBrutalBox(ctx, 318, 78, 134, 56, { fill: theme.accent, ink, border: 3.5, sx: 5, sy: 5, r: 10 });
  ctx.font = `800 22px ${FONT_MONO}`;
  ctx.fillStyle = ink;
  ctx.textAlign = 'center';
  ctx.fillText(idxLabel, 318 + 67, 107);

  // Right domain tag
  const dom = String(sb.domain || '').slice(0, 22);
  drawBrutalBox(ctx, W - 48 - 310, 78, 310, 56, { fill: '#FFFFFF', ink, border: 3.5, sx: 5, sy: 5, r: 10 });
  fitFontSize(ctx, dom, `700 {px}px ${FONT_MONO}`, 21, 274, 14);
  ctx.fillStyle = ink;
  ctx.textAlign = 'center';
  ctx.fillText(dom, W - 48 - 155, 107);
}

function drawProHook(ctx, sc, localT, dur, theme) {
  const cx = 540, ink = theme.ink || '#111111';
  // Snappy tactile poster card that slams into its hard offset shadow
  const cardP = easeOutQuart(localT / 0.28);
  const offset = (1 - cardP) * 18;

  ctx.save();
  // Main Neobrutalist Hero Poster Frame
  drawBrutalBox(ctx, 64 - offset, 200 - offset, 952, 1040, {
    fill: '#FFFFFF',
    ink,
    border: 5,
    sx: 14 + offset,
    sy: 14 + offset,
    r: 18,
  });

  // Top solid colored header band inside poster
  ctx.save();
  rrect(ctx, 64 - offset, 200 - offset, 952, 1040, 18);
  ctx.clip();
  ctx.fillStyle = theme.accent;
  ctx.fillRect(64 - offset, 200 - offset, 952, 106);
  ctx.strokeStyle = ink;
  ctx.lineWidth = 4.5;
  ctx.beginPath();
  ctx.moveTo(64 - offset, 306 - offset);
  ctx.lineTo(1016 - offset, 306 - offset);
  ctx.stroke();

  // Diagonal editorial caution stripes on right corner of header band
  ctx.fillStyle = ink;
  for (let i = 0; i < 4; i++) {
    ctx.beginPath();
    const sx = 860 - offset + i * 32;
    ctx.moveTo(sx, 200 - offset);
    ctx.lineTo(sx + 16, 200 - offset);
    ctx.lineTo(sx - 20, 306 - offset);
    ctx.lineTo(sx - 36, 306 - offset);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  // Category badge text inside header band
  ctx.font = `800 30px ${FONT_MONO}`;
  ctx.fillStyle = ink;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(`// ${sc.badge || 'TECH DROP'}`, 104 - offset, 253 - offset);

  // Staggered Neobrutalist Headline Lines (highlighted line sits inside a solid tilted tape block!)
  const lines = sc.lines || [{ text: 'TECH BREAKTHROUGH', highlight: true }];
  const startY = lines.length === 2 ? 595 : 530;
  const stepY = 165;

  lines.forEach((l, idx) => {
    const delay = 0.08 + idx * 0.14;
    const p = easeOutBack((localT - delay) / 0.28, 1.35);
    if (p <= 0) return;
    const ly = startY + idx * stepY - offset;

    ctx.save();
    ctx.translate(cx - offset, ly);
    ctx.scale(clamp(p, 0.2, 1.06), clamp(p, 0.2, 1.06));
    fitFontSize(ctx, l.text, '400 {px}px "Anton", "Impact", sans-serif', l.highlight ? 124 : 108, 840, 52);
    const tw = ctx.measureText(l.text).width;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    if (l.highlight) {
      ctx.rotate(-0.02); // subtle tactile sticker tilt
      drawBrutalBox(ctx, -tw / 2 - 28, -70, tw + 56, 138, {
        fill: theme.accent,
        ink,
        border: 4.5,
        sx: 9,
        sy: 9,
        r: 10,
      });
      ctx.fillStyle = ink;
      ctx.fillText(l.text, 0, 5);
    } else {
      ctx.fillStyle = ink;
      ctx.fillText(l.text, 0, 4);
    }
    ctx.restore();
  });

  // Clean bottom teaser strip inside the poster
  if (sc.subtitle) {
    const subP = easeOutQuart((localT - 0.55) / 0.3);
    if (subP > 0) {
      ctx.save();
      ctx.globalAlpha = subP;
      drawBrutalBox(ctx, 110 - offset, 1100 - offset, 860, 86, {
        fill: theme.paper,
        ink,
        border: 3.5,
        sx: 6,
        sy: 6,
        r: 10,
      });
      fitFontSize(ctx, sc.subtitle, `700 {px}px ${FONT_UI}`, 28, 800, 19);
      ctx.fillStyle = ink;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(sc.subtitle, cx - offset, 1144 - offset);
      ctx.restore();
    }
  }
  ctx.restore();
}

function drawProProof(ctx, sc, localT, dur, theme, drawLivePage) {
  const ink = theme.ink || '#111111';
  const cardX = 64, cardY = 200, cardW = 952, cardH = 1040;
  const cx = cardX + cardW / 2, cy = cardY + cardH / 2;
  const zoom = 1.0 + 0.035 * easeInOutCubic(localT / Math.max(dur, 0.1));

  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(zoom, zoom);
  ctx.translate(-cx, -cy);

  // Neobrutalist Browser Window with solid hard shadow
  drawBrutalBox(ctx, cardX, cardY, cardW, cardH, {
    fill: '#FFFFFF',
    ink,
    border: 5,
    sx: 13,
    sy: 13,
    r: 16,
  });

  ctx.save();
  rrect(ctx, cardX, cardY, cardW, cardH, 16);
  ctx.clip();

  // Flat colored Neobrutalist title bar
  ctx.fillStyle = theme.accent;
  ctx.fillRect(cardX, cardY, cardW, 78);
  ctx.strokeStyle = ink;
  ctx.lineWidth = 4.5;
  ctx.beginPath();
  ctx.moveTo(cardX, cardY + 78);
  ctx.lineTo(cardX + cardW, cardY + 78);
  ctx.stroke();

  // Geometric window buttons with black borders
  ['#FF5436', '#FFFFFF', ink].forEach((c, i) => {
    ctx.beginPath();
    ctx.arc(cardX + 40 + i * 32, cardY + 39, 10, 0, Math.PI * 2);
    ctx.fillStyle = c; ctx.fill();
    ctx.strokeStyle = ink; ctx.lineWidth = 3; ctx.stroke();
  });

  // Crisp URL bar box
  drawBrutalBox(ctx, cardX + 150, cardY + 17, 650, 44, {
    fill: '#FFFFFF', ink, border: 3, sx: 3, sy: 3, r: 8,
  });
  fitFontSize(ctx, sc.urlLabel || 'source', `700 {px}px ${FONT_MONO}`, 20, 610, 14);
  ctx.fillStyle = ink;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(sc.urlLabel || 'source', cardX + 150 + 325, cardY + 39);

  // Live webpage tiles clipped cleanly inside
  const bodyRect = { x: cardX, y: cardY + 78, w: cardW, h: cardH - 78 };
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(bodyRect.x, bodyRect.y, bodyRect.w, bodyRect.h);
  const scrollFrac = lerp(sc.scrollStartFrac ?? 0, sc.scrollEndFrac ?? 0.25, easeInOutCubic(localT / Math.max(dur, 0.1)));
  if (drawLivePage) drawLivePage(ctx, bodyRect, scrollFrac);

  // Editorial Highlighted Quote Card (arrives fast at 0.55s so sparse pages always look rich!)
  if (sc.quote && localT > 0.55) {
    const pIn = easeOutQuart((localT - 0.55) / 0.35);
    const sweep1 = easeOutQuart((localT - 0.9) / 0.65);
    const sweep2 = easeOutQuart((localT - 1.35) / 0.65);

    const qx = cardX + 42, qy = cardY + cardH - 270, qw = cardW - 84, qh = 224;
    ctx.save();
    ctx.translate(0, (1 - pIn) * 60);
    ctx.globalAlpha = pIn;

    drawBrutalBox(ctx, qx, qy, qw, qh, {
      fill: theme.paper, ink, border: 4.5, sx: 10, sy: 10, r: 12,
    });

    // Left solid color accent stripe
    ctx.fillStyle = theme.accent2;
    ctx.fillRect(qx + 3, qy + 3, 18, qh - 6);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 3.5;
    ctx.beginPath(); ctx.moveTo(qx + 21, qy); ctx.lineTo(qx + 21, qy + qh); ctx.stroke();

    ctx.font = `800 31px ${FONT_UI}`;
    const qLines = wrapLines(ctx, sc.quote, qw - 76, 3);
    const lineH = 50;
    const startY = qy + (qh - qLines.length * lineH) / 2 + 26;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';

    qLines.forEach((ln, li) => {
      const ly = startY + li * lineH;
      const lw = ctx.measureText(ln).width;
      const sw = li === 0 ? sweep1 : sweep2;
      if (sw > 0 && li < 2) {
        ctx.fillStyle = theme.accent;
        ctx.fillRect(qx + 38, ly - 22, (lw + 14) * sw, 44);
      }
      ctx.fillStyle = ink;
      ctx.fillText(ln, qx + 44, ly);
    });
    ctx.restore();
  }
  ctx.restore();

  // Corner Neobrutalist Stamp Tag
  const tagP = easeOutBack((localT - 0.7) / 0.32, 1.3);
  if (tagP > 0) {
    ctx.save();
    ctx.translate(cardX + cardW - 118, cardY + 8);
    ctx.rotate(0.04);
    ctx.scale(tagP, tagP);
    drawBrutalBox(ctx, -112, -28, 224, 56, {
      fill: theme.accent2, ink, border: 4, sx: 6, sy: 6, r: 8,
    });
    ctx.font = `800 22px ${FONT_MONO}`;
    ctx.fillStyle = '#FFFFFF';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(sc.tag || 'LIVE SOURCE', 0, 1);
    ctx.restore();
  }
  ctx.restore();
}

function drawProChart(ctx, sc, localT, dur, theme) {
  const ink = theme.ink || '#111111';
  const x = 64, y = 200, w = 952, h = 1040;
  drawBrutalBox(ctx, x, y, w, h, { fill: '#FFFFFF', ink, border: 5, sx: 13, sy: 13, r: 16 });

  // Solid header strip
  ctx.save();
  rrect(ctx, x, y, w, h, 16);
  ctx.clip();
  ctx.fillStyle = ink;
  ctx.fillRect(x, y, w, 92);
  ctx.restore();

  ctx.font = `800 25px ${FONT_MONO}`;
  ctx.fillStyle = theme.accent;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(`// ${sc.kicker || 'BENCHMARK'}`, x + 44, y + 48);

  fitFontSize(ctx, sc.heading || 'By The Numbers', `800 {px}px ${FONT_UI}`, 42, w - 88, 26);
  ctx.fillStyle = ink;
  ctx.fillText(sc.heading || 'By The Numbers', x + 44, y + 150);

  const baseY = y + 810, maxBarH = 510;
  // Crisp dashed chart gridlines
  ctx.strokeStyle = theme.grid;
  ctx.lineWidth = 2.5;
  ctx.setLineDash([8, 8]);
  for (let i = 1; i <= 4; i++) {
    const gy = baseY - (maxBarH / 4) * i;
    ctx.beginPath(); ctx.moveTo(x + 56, gy); ctx.lineTo(x + w - 56, gy); ctx.stroke();
  }
  ctx.setLineDash([]);
  // Solid baseline axis
  ctx.strokeStyle = ink;
  ctx.lineWidth = 4.5;
  ctx.beginPath(); ctx.moveTo(x + 48, baseY); ctx.lineTo(x + w - 48, baseY); ctx.stroke();

  // Left Baseline Bar
  const p1 = easeOutBack((localT - 0.35) / 0.55, 1.15);
  const b1H = Math.max(34, 72 * clamp(p1, 0, 1.05));
  const b1X = x + 150, bW = 240;
  drawBrutalBox(ctx, b1X, baseY - b1H, bW, b1H, {
    fill: theme.paper, ink, border: 4.5, sx: 9, sy: 0, r: 8,
  });

  ctx.font = '400 54px "Anton", "Impact", sans-serif';
  ctx.fillStyle = ink;
  ctx.textAlign = 'center';
  ctx.fillText(sc.leftVal || '1.0x', b1X + bW / 2, baseY - b1H - 34);
  ctx.font = `800 28px ${FONT_UI}`;
  ctx.fillStyle = theme.muted;
  ctx.fillText(sc.leftLabel || 'Baseline', b1X + bW / 2, baseY + 52);

  // Right Highlight Bar + Rolling Counter
  const p2 = easeOutQuart((localT - 1.55) / 1.15);
  const b2H = Math.max(0, maxBarH * p2);
  const b2X = x + w - 150 - bW;
  if (b2H > 6) {
    drawBrutalBox(ctx, b2X, baseY - b2H, bW, b2H, {
      fill: theme.accent, ink, border: 4.5, sx: 10, sy: 0, r: 8,
    });
    const targetN = Number(sc.rightValNum) || 10;
    const curN = targetN * p2;
    const formatted = targetN % 1 === 0 ? Math.round(curN) : curN.toFixed(1);
    const disp = p2 >= 0.99 && sc.rightDisplay ? sc.rightDisplay : `${formatted}${sc.rightUnit || ''}`;

    ctx.save();
    ctx.translate(b2X + bW / 2, baseY - b2H - 48);
    drawBrutalBox(ctx, -118, -42, 236, 78, { fill: ink, ink, border: 0, sx: 6, sy: 6, r: 10 });
    fitFontSize(ctx, disp, '400 {px}px "Anton", "Impact", sans-serif', 58, 210, 34);
    ctx.fillStyle = theme.accent;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(disp, 0, 1);
    ctx.restore();
  }

  fitFontSize(ctx, sc.rightLabel || 'Highlight', `800 {px}px ${FONT_UI}`, 28, 300, 20);
  ctx.fillStyle = ink;
  ctx.textAlign = 'center';
  ctx.fillText(sc.rightLabel || 'Highlight', b2X + bW / 2, baseY + 52);

  if (sc.footnote) {
    const fp = easeOutBack((localT - 2.9) / 0.35, 1.2);
    if (fp > 0) {
      ctx.save();
      ctx.translate(x + w / 2, y + h - 54);
      ctx.scale(fp, fp);
      drawBrutalBox(ctx, -390, -30, 780, 60, { fill: theme.paper, ink, border: 3.5, sx: 6, sy: 6, r: 10 });
      fitFontSize(ctx, sc.footnote, `700 {px}px ${FONT_UI}`, 23, 730, 16);
      ctx.fillStyle = ink;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(sc.footnote, 0, 1);
      ctx.restore();
    }
  }
}

function drawProStat(ctx, sc, localT, dur, theme) {
  const ink = theme.ink || '#111111';
  const x = 64, y = 200, w = 952, h = 1040;
  const cx = x + w / 2, cy = y + 470;
  drawBrutalBox(ctx, x, y, w, h, { fill: '#FFFFFF', ink, border: 5, sx: 13, sy: 13, r: 16 });

  ctx.save();
  rrect(ctx, x, y, w, h, 16);
  ctx.clip();
  ctx.fillStyle = ink;
  ctx.fillRect(x, y, w, 92);
  ctx.restore();

  ctx.font = `800 25px ${FONT_MONO}`;
  ctx.fillStyle = theme.accent;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(`// ${sc.kicker || 'KEY METRIC'}`, cx, y + 48);

  // Solid Neobrutalist Circular Stamp
  const stampP = easeOutBack((localT - 0.1) / 0.4, 1.25);
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(stampP, stampP);
  // Hard offset circle shadow
  ctx.beginPath(); ctx.arc(12, 12, 215, 0, Math.PI * 2);
  ctx.fillStyle = ink; ctx.fill();
  // Accent circle fill + thick border
  ctx.beginPath(); ctx.arc(0, 0, 215, 0, Math.PI * 2);
  ctx.fillStyle = theme.accent; ctx.fill();
  ctx.lineWidth = 6; ctx.strokeStyle = ink; ctx.stroke();

  const valP = easeOutQuart((localT - 0.15) / 1.0);
  const raw = (Number(sc.valueNum) || 0) * valP;
  const fmt = (Number(sc.valueNum) || 0) % 1 === 0 ? Math.round(raw) : raw.toFixed(1);
  const text = valP >= 0.99 ? sc.display : (sc.isDollar ? `$${fmt}` : `${fmt}${sc.unit || ''}`);
  fitFontSize(ctx, text, '400 {px}px "Anton", "Impact", sans-serif', 132, 360, 62);
  ctx.fillStyle = ink;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 0, 6);
  ctx.restore();

  fitFontSize(ctx, sc.label || '', `800 {px}px ${FONT_UI}`, 40, w - 110, 24);
  ctx.fillStyle = ink;
  ctx.textAlign = 'center';
  ctx.fillText(sc.label || '', cx, y + 805);

  if (sc.sub) {
    ctx.font = `600 27px ${FONT_UI}`;
    ctx.fillStyle = theme.muted;
    const subLines = wrapLines(ctx, sc.sub, w - 130, 2);
    subLines.forEach((ln, i) => ctx.fillText(ln, cx, y + 872 + i * 40));
  }
}

function drawProFlow(ctx, sc, localT, dur, theme) {
  const ink = theme.ink || '#111111';
  const x = 64, y = 200, w = 952, h = 1040;
  const cx = x + w / 2;
  drawBrutalBox(ctx, x, y, w, h, { fill: '#FFFFFF', ink, border: 5, sx: 13, sy: 13, r: 16 });

  ctx.save();
  rrect(ctx, x, y, w, h, 16);
  ctx.clip();
  ctx.fillStyle = ink;
  ctx.fillRect(x, y, w, 88);
  ctx.restore();

  ctx.font = `800 25px ${FONT_MONO}`;
  ctx.fillStyle = theme.accent;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(`// ${sc.kicker || 'HOW IT WORKS'}`, cx, y + 46);

  const fills = ['#FFFFFF', theme.accent, theme.accent2];
  const textColors = [ink, ink, '#FFFFFF'];
  const subColors = [theme.muted, ink, 'rgba(255,255,255,0.88)'];
  const delays = [0.2, 1.5, 2.9];
  const ys = [y + 245, y + 545, y + 845];
  const nodes = (sc.nodes || []).slice(0, 3);

  // Crisp solid black arrows between boxes
  for (let i = 0; i < nodes.length - 1; i++) {
    const startY = ys[i] + 78, endY = ys[i + 1] - 78;
    const arrowP = easeOutQuart((localT - (delays[i + 1] - 0.42)) / 0.42);
    if (arrowP <= 0) continue;
    const curEnd = lerp(startY, endY, arrowP);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 5;
    ctx.beginPath(); ctx.moveTo(cx, startY); ctx.lineTo(cx, curEnd); ctx.stroke();
    if (arrowP > 0.7) {
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.moveTo(cx, curEnd + 10);
      ctx.lineTo(cx - 14, curEnd - 12);
      ctx.lineTo(cx + 14, curEnd - 12);
      ctx.closePath(); ctx.fill();
    }
  }

  nodes.forEach((nd, i) => {
    const p = easeOutBack((localT - delays[i]) / 0.35, 1.25);
    if (p <= 0) return;
    const isCurrent = localT >= delays[i] && (i === nodes.length - 1 || localT < delays[i + 1]);
    ctx.save();
    ctx.translate(cx, ys[i]);
    ctx.scale(p, p);
    const nw = 810, nh = 152;
    drawBrutalBox(ctx, -nw / 2, -nh / 2, nw, nh, {
      fill: fills[i],
      ink,
      border: 4.5,
      sx: isCurrent ? 11 : 7,
      sy: isCurrent ? 11 : 7,
      r: 12,
    });

    // Step badge
    drawBrutalBox(ctx, -nw / 2 + 24, -44, 136, 44, {
      fill: i === 2 ? ink : ink, ink, border: 0, sx: 0, sy: 0, r: 8,
    });
    ctx.font = `800 19px ${FONT_MONO}`;
    ctx.fillStyle = i === 1 ? theme.accent : '#FFFFFF';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(nd.badge || `STEP 0${i + 1}`, -nw / 2 + 24 + 68, -22);

    ctx.textAlign = 'left';
    fitFontSize(ctx, nd.title || '', `800 {px}px ${FONT_UI}`, 34, nw - 210, 22);
    ctx.fillStyle = textColors[i];
    ctx.fillText(nd.title || '', -nw / 2 + 184, -22);

    fitFontSize(ctx, nd.sub || '', `600 {px}px ${FONT_UI}`, 24, nw - 210, 17);
    ctx.fillStyle = subColors[i];
    ctx.fillText(nd.sub || '', -nw / 2 + 184, 30);
    ctx.restore();
  });
}

function drawProTerminal(ctx, sc, localT, dur, theme) {
  const ink = theme.ink || '#111111';
  const x = 64, y = 200, w = 952, h = 1040;
  const cx = x + w / 2;

  // High-contrast dark ink terminal body with thick black frame & solid shadow
  drawBrutalBox(ctx, x, y, w, h, { fill: '#121212', ink, border: 5, sx: 14, sy: 14, r: 16 });

  ctx.save();
  rrect(ctx, x, y, w, h, 16);
  ctx.clip();

  // Bright Neobrutalist Accent Header Bar
  ctx.fillStyle = theme.accent;
  ctx.fillRect(x, y, w, 78);
  ctx.strokeStyle = ink;
  ctx.lineWidth = 4.5;
  ctx.beginPath(); ctx.moveTo(x, y + 78); ctx.lineTo(x + w, y + 78); ctx.stroke();

  ['#FF5436', '#FFFFFF', ink].forEach((c, i) => {
    ctx.beginPath();
    ctx.arc(x + 42 + i * 32, y + 39, 10, 0, Math.PI * 2);
    ctx.fillStyle = c; ctx.fill();
    ctx.strokeStyle = ink; ctx.lineWidth = 3; ctx.stroke();
  });
  ctx.font = `800 22px ${FONT_MONO}`;
  ctx.fillStyle = ink;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(sc.title || 'zsh — code', cx, y + 39);

  const lines = (sc.lines || []).slice(0, 6);
  const perLine = Math.max(0.55, (dur - 0.8) / Math.max(lines.length, 1));
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';

  let lineY = y + 150;
  lines.forEach((raw, i) => {
    const startAt = 0.22 + i * perLine * 0.78;
    if (localT < startAt) return;
    const p = clamp((localT - startAt) / Math.min(0.85, perLine * 0.65), 0, 1);
    const shown = raw.slice(0, Math.max(1, Math.floor(raw.length * p)));
    const isLast = i === lines.length - 1;

    if (isLast && p >= 0.9) {
      ctx.fillStyle = theme.accent;
      rrect(ctx, x + 38, lineY - 34, w - 76, 68, 10);
      ctx.fill();
    }

    fitFontSize(ctx, raw, `700 {px}px ${FONT_MONO}`, 29, w - 124, 19);
    const isCmd = /^(\$|npm|npx|git|curl|pip|cargo|ollama|docker|node|python)/i.test(raw);
    ctx.fillStyle = isLast ? ink : isCmd ? theme.accent : '#F4F4F5';
    ctx.fillText(shown, x + 54, lineY);

    const isActiveLine = isLast || localT < 0.22 + (i + 1) * perLine * 0.78;
    if (isActiveLine && Math.floor(localT * 3.5) % 2 === 0) {
      const tw = ctx.measureText(shown).width;
      ctx.fillStyle = isLast ? ink : theme.accent;
      ctx.fillRect(x + 54 + tw + 8, lineY - 17, 15, 34);
    }
    lineY += 128;
  });
  ctx.restore();
}

function drawProVisual(ctx, sc, localT, dur, theme, heroBmp) {
  const ink = theme.ink || '#111111';
  const x = 64, y = 200, w = 952, h = 1040;
  drawBrutalBox(ctx, x, y, w, h, { fill: '#FFFFFF', ink, border: 5, sx: 13, sy: 13, r: 16 });

  ctx.save();
  rrect(ctx, x, y, w, h, 16);
  ctx.clip();
  ctx.fillStyle = theme.accent;
  ctx.fillRect(x, y, w, 78);
  ctx.strokeStyle = ink;
  ctx.lineWidth = 4.5;
  ctx.beginPath(); ctx.moveTo(x, y + 78); ctx.lineTo(x + w, y + 78); ctx.stroke();
  ctx.restore();

  ctx.font = `800 23px ${FONT_MONO}`;
  ctx.fillStyle = ink;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(`// ${sc.kicker || 'VISUAL SPOTLIGHT'}`, x + 36, y + 39);

  if (heroBmp) {
    const bx = x + 32, by = y + 106, bw = w - 64, bh = h - 240;
    drawBrutalBox(ctx, bx, by, bw, bh, { fill: ink, ink, border: 4, sx: 8, sy: 8, r: 12 });
    ctx.save();
    rrect(ctx, bx, by, bw, bh, 12);
    ctx.clip();
    const kb = 1.0 + 0.08 * easeInOutCubic(localT / Math.max(dur, 0.1));
    const s = Math.max(bw / heroBmp.width, bh / heroBmp.height) * kb;
    const dw = heroBmp.width * s, dh = heroBmp.height * s;
    ctx.drawImage(heroBmp, bx + (bw - dw) / 2, by + (bh - dh) / 2, dw, dh);
    ctx.restore();
  }

  if (sc.caption) {
    fitFontSize(ctx, sc.caption, `800 {px}px ${FONT_UI}`, 34, w - 88, 22);
    ctx.fillStyle = ink;
    ctx.textAlign = 'center';
    ctx.fillText(sc.caption, x + w / 2, y + h - 62);
  }
}

function drawProCloser(ctx, sc, localT, dur, theme) {
  const cx = 540, ink = theme.ink || '#111111';
  const cardP = easeOutBack(localT / 0.36, 1.2);
  ctx.save();
  ctx.translate(cx, 545);
  ctx.scale(cardP, cardP);

  const cw = 920, ch = 510;
  drawBrutalBox(ctx, -cw / 2, -ch / 2, cw, ch, {
    fill: '#FFFFFF', ink, border: 5, sx: 14, sy: 14, r: 18,
  });

  // Top solid ink label ribbon
  ctx.save();
  rrect(ctx, -cw / 2, -ch / 2, cw, ch, 18);
  ctx.clip();
  ctx.fillStyle = ink;
  ctx.fillRect(-cw / 2, -ch / 2, cw, 86);
  ctx.restore();

  ctx.font = `800 24px ${FONT_MONO}`;
  ctx.fillStyle = theme.accent;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(`// ${String(sc.brand || '@NERDYSICS').replace(/^@/, '').toUpperCase()} TAKEAWAY`, 0, -ch / 2 + 43);

  fitFontSize(ctx, sc.line1 || 'Build smarter.', `900 {px}px ${FONT_UI}`, 52, cw - 90, 30);
  ctx.fillStyle = ink;
  ctx.fillText(sc.line1 || 'Build smarter.', 0, -32);

  // Highlighted punchline inside flat accent tape
  const l2 = sc.line2 || '';
  if (l2) {
    fitFontSize(ctx, l2, `900 {px}px ${FONT_UI}`, 48, cw - 120, 26);
    const w2 = ctx.measureText(l2).width;
    ctx.fillStyle = theme.accent;
    ctx.fillRect(-w2 / 2 - 18, 16, w2 + 36, 66);
    ctx.fillStyle = ink;
    ctx.fillText(l2, 0, 50);
  }

  if (sc.sub) {
    fitFontSize(ctx, sc.sub, `700 {px}px ${FONT_MONO}`, 24, cw - 110, 17);
    ctx.fillStyle = theme.muted;
    ctx.fillText(sc.sub, 0, 152);
  }
  ctx.restore();

  const ctaDelay = Math.min(1.9, Math.max(0.9, dur * 0.36));
  const ctaP = easeOutBack((localT - ctaDelay) / 0.38, 1.25);
  if (ctaP > 0) {
    ctx.save();
    ctx.translate(cx, 1030);
    ctx.scale(ctaP, ctaP);

    drawBrutalBox(ctx, -415, -104, 830, 122, {
      fill: theme.accent, ink, border: 4.5, sx: 10, sy: 10, r: 14,
    });
    ctx.font = `800 21px ${FONT_MONO}`;
    ctx.fillStyle = ink;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('DROP YOUR TAKE IN COMMENTS', 0, -68);

    fitFontSize(ctx, sc.question || 'What do you think?', `800 {px}px ${FONT_UI}`, 34, 760, 22);
    ctx.fillStyle = ink;
    ctx.fillText(sc.question || 'What do you think?', 0, -20);

    // Solid Ink Follow Button
    drawBrutalBox(ctx, -285, 42, 570, 78, {
      fill: ink, ink, border: 4, sx: 8, sy: 8, r: 12,
    });
    ctx.font = `900 29px ${FONT_UI}`;
    ctx.fillStyle = theme.accent;
    ctx.fillText(`FOLLOW  ${String(sc.brand || '@NERDYSICS').toUpperCase()}  +`, 0, 82);
    ctx.restore();
  }
}

// Crisp Neobrutalist Block Captions (ZERO blurry glow, high-contrast editorial typography)
function drawProCaptions(ctx, cap, t, theme) {
  if (!cap?.lines?.length) return;
  const line = cap.lines.find((l) => t >= l.start && t <= l.end);
  if (!line) return;

  const W = 1080, ink = theme.ink || '#111111';
  const baseSize = 84;
  ctx.font = `400 ${baseSize}px "${cap.style?.font || 'Anton'}", "Impact", sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  const gap = 36; // generous gap so active bordered block never touches adjacent words
  const widths = line.words.map((w) => ctx.measureText(w.text).width);
  let totalW = widths.reduce((a, b) => a + b, 0) + gap * (line.words.length - 1);
  const maxW = 840;
  const scale = totalW > maxW ? maxW / totalW : 1;
  const fs = Math.round(baseSize * scale);
  ctx.font = `400 ${fs}px "${cap.style?.font || 'Anton'}", "Impact", sans-serif`;
  const scaledWidths = line.words.map((w) => ctx.measureText(w.text).width);
  const scaledGap = Math.round(gap * scale);
  totalW = scaledWidths.reduce((a, b) => a + b, 0) + scaledGap * (line.words.length - 1);

  const lineAge = t - line.start;
  const alpha = clamp(Math.min(lineAge / 0.06, (line.end - t) / 0.04), 0, 1);
  const y = 1485;
  let x = W / 2 - totalW / 2;

  ctx.save();
  ctx.globalAlpha = alpha;

  for (let i = 0; i < line.words.length; i++) {
    const w = line.words[i];
    const ww = scaledWidths[i];
    const cx = x + ww / 2;
    const active = t >= w.start && t <= w.end;
    const wAge = Math.max(0, t - w.start);

    if (active) {
      const pop = 1 + 0.1 * Math.max(0, 1 - wAge / 0.08);
      ctx.save();
      ctx.translate(cx, y);
      ctx.scale(pop, pop);
      drawBrutalBox(ctx, -ww / 2 - 20, -fs * 0.62, ww + 40, fs * 1.24, {
        fill: theme.accent,
        ink,
        border: 4.5,
        sx: 7,
        sy: 7,
        r: 10,
      });
      ctx.fillStyle = ink;
      ctx.fillText(w.text, 0, 4);
      ctx.restore();
    } else {
      // Crisp hard-shadow editorial ink text on warm paper (zero blurry glow!)
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(w.text, cx + 4, y + 7);
      ctx.fillStyle = ink;
      ctx.fillText(w.text, cx, y + 4);
    }
    x += ww + scaledGap;
  }
  ctx.restore();
}

function renderProScene(ctx, sc, localT, dur, theme, drawLivePage, heroBmp) {
  if (sc.type === 'hook') return drawProHook(ctx, sc, localT, dur, theme);
  if (sc.type === 'proof') return drawProProof(ctx, sc, localT, dur, theme, drawLivePage);
  if (sc.type === 'chart') return drawProChart(ctx, sc, localT, dur, theme);
  if (sc.type === 'stat') return drawProStat(ctx, sc, localT, dur, theme);
  if (sc.type === 'flow') return drawProFlow(ctx, sc, localT, dur, theme);
  if (sc.type === 'terminal') return drawProTerminal(ctx, sc, localT, dur, theme);
  if (sc.type === 'visual') return drawProVisual(ctx, sc, localT, dur, theme, heroBmp);
  return drawProCloser(ctx, sc, localT, dur, theme);
}

function renderProFrame(ctx, session, t, drawLivePage) {
  const sb = session.storyboard;
  const theme = sb.theme;
  const scenes = sb.scenes;
  const idx = Math.max(0, scenes.findIndex((s) => t >= s.start && t < s.end));
  const curIdx = idx === -1 ? scenes.length - 1 : idx;
  const cur = scenes[curIdx];
  const localT = Math.max(0, t - cur.start);
  const transDur = 0.26; // crisp mechanical slide-snap cut

  ctx.save();
  ctx.scale(session.width / 1080, session.height / 1920);
  drawProBackdrop(ctx, t, theme);

  if (curIdx > 0 && localT < transDur) {
    const p = easeOutQuart(localT / transDur);
    const prev = scenes[curIdx - 1];
    // Outgoing scene snaps cleanly off to the left
    ctx.save();
    ctx.translate(-p * 1080, 0);
    renderProScene(ctx, prev, prev.end - prev.start, prev.end - prev.start, theme, drawLivePage, session.heroBmp);
    ctx.restore();

    // Incoming scene snaps cleanly in from the right
    ctx.save();
    ctx.translate((1 - p) * 1080, 0);
    renderProScene(ctx, cur, localT, cur.end - cur.start, theme, drawLivePage, session.heroBmp);
    ctx.restore();
  } else {
    renderProScene(ctx, cur, localT, cur.end - cur.start, theme, drawLivePage, session.heroBmp);
  }

  drawProTopChrome(ctx, t, sb, curIdx);
  drawProCaptions(ctx, session.captions, t, theme);
  ctx.restore();

  drawAvatar(ctx, session.avatar, t, session.width, session.height);
}

// ---------------------------------------------------------------------------
// Encoder Session
// ---------------------------------------------------------------------------
class Session {
  constructor() {
    this.output = null;
    this.vSrc = null;
    this.aSrc = null;
    this.frames = 0;
    this.fps = 30;
    this.width = 0;
    this.height = 0;
    this.captions = null;
    this.avatar = null;
    this.storyboard = null;
    this.heroBmp = null;
    this.audio = { rate: 0, chunks: [] };
    this.bgAudio = null;
    this.audioDelay = 0;
    this.t0 = 0;
    this.bytes = null;
    this.pullPos = 0;
  }

  async init({ width, height, fps, quality, bitrate }) {
    this.width = width;
    this.height = height;
    this.fps = fps;
    const rate = bitrate ?? crfToBitrate(quality, width, height, fps);
    this.output = new Output({ format: new Mp4OutputFormat({ fastStart: 'in-memory' }), target: new BufferTarget() });
    this.canvas = new OffscreenCanvas(width, height);
    this.ctx = this.canvas.getContext('2d', { alpha: false });
    this.ctx.imageSmoothingQuality = 'high';
    this.vSrc = new VideoSampleSource({
      codec: 'avc',
      keyFrameInterval: 2,
      quality: new Quality({ bitrate: rate }),
      latencyMode: 'quality',
    });
    this.output.addVideoTrack(this.vSrc, { frameRate: fps });
    this.bitrate = rate;
    this.aSrc = new AudioBufferSource({ codec: 'aac', bitrate: 128000 });
    this.output.addAudioTrack(this.aSrc);
  }

  async beginAudio({ sampleRate, audioDelay, totalDuration }) {
    this.audioDelay = audioDelay ?? 0;
    this.totalDuration = totalDuration ?? 0;
    this.audio = { rate: sampleRate, chunks: [] };
  }

  async pushAudio(pcm) { this.audio.chunks.push(pcm); }

  buildAudioBuffer() {
    const chunks = this.audio.chunks;
    const n = chunks.reduce((a, c) => a + c.length, 0);
    const src = new Float32Array(n);
    let o = 0;
    for (const c of chunks) { src.set(c, o); o += c.length; }
    const OUT = 44100;
    const rate = this.audio.rate || 24000;
    const delay = Math.round((this.audioDelay || 0) * OUT);
    const need = Math.max(delay + Math.ceil(src.length / rate * OUT), Math.ceil((this.totalDuration || 0) * OUT), 1);
    const out = new Float32Array(need);
    for (let i = 0; i < src.length; i++) {
      const x = i / rate * OUT;
      const i0 = Math.floor(x);
      if (delay + i0 + 1 >= need) break;
      const frac = x - i0;
      out[delay + i0] += src[i] * (1 - frac);
      out[delay + i0 + 1] += src[i] * frac;
    }

    const buf = new AudioBuffer({ numberOfChannels: 2, length: out.length, sampleRate: OUT });
    const L = new Float32Array(out);
    const R = new Float32Array(out);

    const bg = this.bgAudio;
    if (bg && bg.gain > 0) {
      const g = bg.gain;
      for (let i = 0; i < need; i++) {
        if (i < bg.left.length) L[i] += bg.left[i] * g;
        if (i < bg.right.length) R[i] += bg.right[i] * g;
      }
    }

    // Mix procedural dark-tech BGM + transition SFX when Pro storyboard is active
    if (this.storyboard && (this.storyboard.bgm || this.storyboard.sfx)) {
      mixProceduralAudio(L, R, OUT, this.storyboard);
    }

    // Clean soft limiter so voice + SFX + BGM never clip
    for (let i = 0; i < need; i++) {
      L[i] = clamp(L[i], -0.96, 0.96);
      R[i] = clamp(R[i], -0.96, 0.96);
    }
    buf.getChannelData(0).set(L);
    buf.getChannelData(1).set(R);
    return buf;
  }

  async start() {
    await this.output.start();
    this.t0 = performance.now();
  }

  async addFrame(bytes, t) {
    const bmp = await decodeImage(bytes);
    const ctx = this.ctx;
    if (this.storyboard) {
      renderProFrame(ctx, this, t, (c, rect) => {
        const s = Math.max(rect.w / bmp.width, rect.h / bmp.height);
        const dw = bmp.width * s, dh = bmp.height * s;
        c.drawImage(bmp, rect.x + (rect.w - dw) / 2, rect.y, dw, dh);
      });
      bmp.close();
    } else {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, this.width, this.height);
      const s = Math.min(this.width / bmp.width, this.height / bmp.height);
      const dw = Math.max(2, Math.round(bmp.width * s));
      const dh = Math.max(2, Math.round(bmp.height * s));
      ctx.drawImage(bmp, (this.width - dw) / 2, (this.height - dh) / 2, dw, dh);
      bmp.close();
      drawCaptions(ctx, this.captions, t);
      drawAvatar(ctx, this.avatar, t, this.width, this.height);
    }
    const sample = sampleFromCanvas(ctx, this.canvas, t, this.fps);
    await this.vSrc.add(sample);
    sample.close();
    this.frames++;
  }

  async attachAudio() {
    const buf = this.buildAudioBuffer();
    await this.aSrc.add(buf);
    await this.aSrc.close();
  }

  async finish() {
    await this.attachAudio();
    await this.vSrc.close();
    await this.output.finalize();
    this.bytes = new Uint8Array(this.output.target.buffer);
    this.pullPos = 0;
    return { frames: this.frames, ms: performance.now() - this.t0, bytes: this.bytes.byteLength };
  }
}

// ---------------------------------------------------------------------------
// Slideshow (--image)
// ---------------------------------------------------------------------------
let SS_W = 2880, SS_H = 1620;
const COVER_KEEP = 0.60;
const MOTIONS = ['in', 'out', 'panright', 'panleft', 'in', 'out', 'panright', 'out'];

function fitSlideCanvas(bmp, fitMode = null) {
  const c = new OffscreenCanvas(SS_W, SS_H);
  const ctx = c.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  if (fitMode === 'exact') {
    const s = Math.max(SS_W / bmp.width, SS_H / bmp.height);
    ctx.drawImage(bmp, (SS_W - bmp.width * s) / 2, (SS_H - bmp.height * s) / 2, bmp.width * s, bmp.height * s);
    return c;
  }
  const ar = bmp.width / bmp.height;
  const target = SS_W / SS_H;
  const okAr = ar >= 1 / 8 && ar <= 8;
  const coverOk = okAr && ((ar >= target && target / ar >= COVER_KEEP) || (ar < target && ar / target >= COVER_KEEP));
  if (coverOk) {
    const s = Math.max(SS_W / bmp.width, SS_H / bmp.height);
    const dw = bmp.width * s, dh = bmp.height * s;
    ctx.drawImage(bmp, (SS_W - dw) / 2, (SS_H - dh) * 0.42, dw, dh);
    return c;
  }
  ctx.filter = `blur(${Math.round(SS_W / 48)}px) brightness(0.55)`;
  const s = Math.max(SS_W / bmp.width, SS_H / bmp.height);
  ctx.drawImage(bmp, (SS_W - bmp.width * s) / 2, (SS_H - bmp.height * s) / 2, bmp.width * s, bmp.height * s);
  ctx.filter = 'none';
  let fw = Math.min(SS_W, Math.max(Math.round(SS_H * ar), 1));
  let fh = Math.min(SS_H, Math.max(Math.round(SS_W / ar), 1));
  if (fw > SS_W * 0.62 || fh > SS_H * 0.92) {
    const scale = Math.min((SS_W * 0.62) / fw, (SS_H * 0.92) / fh, 1.0);
    fw = Math.max(Math.floor(fw * scale / 2) * 2, 16);
    fh = Math.max(Math.floor(fh * scale / 2) * 2, 16);
  }
  ctx.drawImage(bmp, (SS_W - fw) / 2, (SS_H - fh) / 2, fw, fh);
  return c;
}

function kbMotion(kind, on, D, amp = 0.14) {
  const d1 = Math.max(D - 1, 1);
  if (kind === 'in') return { z: 1 + amp * on / d1, fx: 0.5, fy: 0.5 };
  if (kind === 'out') return { z: Math.max(1 + amp - amp * on / d1, 1), fx: 0.5, fy: 0.5 };
  if (kind === 'panright') return { z: 1.12, fx: on / d1, fy: 0.5 };
  return { z: 1.12, fx: 1 - on / d1, fy: 0.5 };
}

// ---------------------------------------------------------------------------
// Top-level API used by host.js
// ---------------------------------------------------------------------------
let session = null;
let aacReady = false;

async function ensureAacFallback() {
  if (aacReady) return;
  aacReady = true;
  try {
    if (!(await mb.canEncodeAudio('aac'))) {
      registerAacEncoder();
      log('native AAC unavailable - registered the WASM AAC encoder extension');
    }
  } catch (e) {
    log('AAC capability check failed:', e?.message ?? e);
  }
}

export const api = {
  async init(opts) {
    await ensureAacFallback();
    session = new Session();
    await session.init(opts);
    log(`session: ${opts.width}x${opts.height} @${opts.fps}fps`);
  },
  async setFont(bytes, family = 'Anton', descriptors = {}) {
    const ff = new FontFace(family, bytes, descriptors);
    await ff.load();
    document.fonts.add(ff);
    log(`${family} font registered`);
  },
  async setCaptions(data) {
    if (!data) return;
    session.captions = data;
    session.captions.style.css = data.style.color;
    log(`captions: ${data.lines.length} line(s), style ${data.style.karaoke ? 'karaoke' : 'pop'}`);
  },
  async setAvatar(bytes, corner, sizePct) {
    if (!bytes?.byteLength) return;
    const dec = new ImageDecoder({ data: bytes, type: 'image/gif' });
    await dec.tracks.ready;
    const track = dec.tracks.selectedTrack;
    const frames = [];
    let total = 0;
    const count = Math.min(track.frameCount || 1, 4000);
    for (let i = 0; i < count; i++) {
      const { image } = await dec.decode({ frameIndex: i });
      const dur = (image.duration ?? 100000) / 1e6;
      frames.push({ image, timestamp: total, duration: dur });
      total += dur;
      if (total > 600) break;
    }
    session.avatar = { frames, total, corner, sizePct };
    log(`avatar gif: ${frames.length} frame(s), ${total.toFixed(2)}s loop`);
  },
  async setStoryboard(storyboard, heroImageB64 = null) {
    session.storyboard = storyboard;
    if (heroImageB64) {
      try {
        const bytes = Uint8Array.from(atob(heroImageB64), (c) => c.charCodeAt(0));
        session.heroBmp = await decodeImage(bytes, 'image/jpeg');
      } catch {
        session.heroBmp = null;
      }
    }
    log(`pro storyboard: ${storyboard?.scenes?.length ?? 0} scenes, theme ${storyboard?.themeKey}, bgm=${storyboard?.bgm}, sfx=${storyboard?.sfx}`);
  },
  async beginAudio(opts) { await session.beginAudio(opts); },
  async pushAudio(pcm) { await session.pushAudio(pcm); },
  async start() { await session.start(); },

  async addFrames(batch) {
    for (const f of batch) {
      const bytes = Uint8Array.from(atob(f.b64), (c) => c.charCodeAt(0));
      await session.addFrame(bytes, f.t);
    }
    return session.frames;
  },

  async prepareTiles(jpegs, step) {
    const tiles = [];
    for (const b64 of jpegs) {
      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      tiles.push(await decodeImage(bytes));
    }
    session.tiles = tiles;
    session.tileStep = step;
    log(`tiles: ${tiles.length} snapshot(s), step ${step}px`);
    return tiles.length;
  },

  async renderTiledChunk({ frames }) {
    const tiles = session.tiles;
    if (!tiles?.length || !session.tileStep) throw new Error('no tile snapshot prepared');
    const ctx = session.ctx;
    const W = session.width, H = session.height;
    const first = tiles[0];

    if (session.storyboard) {
      // Pro Motion Graphics Director: draw real tiles inside Scene 2/5's floating browser card
      const totalTileH = tiles.reduce((acc, tile) => acc + tile.height, 0);
      for (const [, , t] of frames) {
        renderProFrame(ctx, session, t, (c, rect, scrollFrac) => {
          const s = rect.w / first.width;
          const maxScrollPx = Math.max(0, totalTileH - rect.h / s);
          const yPx = clamp(scrollFrac, 0, 1) * maxScrollPx;
          let acc = 0;
          c.save();
          c.beginPath();
          c.rect(rect.x, rect.y, rect.w, rect.h);
          c.clip();
          for (const tile of tiles) {
            const dy = rect.y + (acc - yPx) * s;
            const dh = tile.height * s;
            if (dy + dh >= rect.y && dy <= rect.y + rect.h) {
              c.drawImage(tile, rect.x, dy, rect.w, dh);
            }
            acc += tile.height;
          }
          c.restore();
        });
        const sample = sampleFromCanvas(ctx, session.canvas, t, session.fps);
        await session.vSrc.add(sample);
        sample.close();
        session.frames++;
      }
      return session.frames;
    }

    // Classic raw tile scroll (--long / --style raw)
    const s = Math.min(W / first.width, H / first.height);
    const dw = Math.max(2, Math.round(first.width * s));
    const dh = Math.max(2, Math.round(first.height * s));
    const dx = (W - dw) / 2, dy = (H - dh) / 2;
    const ratio = first.height / session.tileStep;
    for (const [k, off, t] of frames) {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, W, H);
      ctx.save();
      ctx.beginPath();
      ctx.rect(dx, dy, dw, dh);
      ctx.clip();
      const offB = off * ratio;
      ctx.drawImage(tiles[Math.min(k, tiles.length - 1)], dx, dy - offB * s, dw, dh);
      const nxt = tiles[k + 1];
      if (nxt) ctx.drawImage(nxt, dx, dy + (first.height - offB) * s, dw, dh);
      ctx.restore();
      drawCaptions(ctx, session.captions, t);
      drawAvatar(ctx, session.avatar, t, W, H);
      const sample = sampleFromCanvas(ctx, session.canvas, t, session.fps);
      await session.vSrc.add(sample);
      sample.close();
      session.frames++;
    }
    return session.frames;
  },

  async debugTiledFrame({ k, off, probes }) {
    const tiles = session.tiles;
    if (!tiles?.length || !session.tileStep) throw new Error('no tile snapshot prepared');
    const ctx = session.ctx;
    const W = session.width, H = session.height;
    const first = tiles[0];
    const s = Math.min(W / first.width, H / first.height);
    const dw = Math.max(2, Math.round(first.width * s));
    const dh = Math.max(2, Math.round(first.height * s));
    const dx = (W - dw) / 2, dy = (H - dh) / 2;
    const ratio = first.height / session.tileStep;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);
    const out = { canvasW: W, canvasH: H, tileW: first.width, tileH: first.height, bg: '#ffffff' };
    ctx.save();
    ctx.beginPath();
    ctx.rect(dx, dy, dw, dh);
    ctx.clip();
    const offB = off * ratio;
    ctx.drawImage(tiles[Math.min(k, tiles.length - 1)], dx, dy - offB * s, dw, dh);
    const nxt = tiles[k + 1];
    if (nxt) ctx.drawImage(nxt, dx, dy + (first.height - offB) * s, dw, dh);
    ctx.restore();
    for (const [x, y] of probes) {
      const d = ctx.getImageData(Math.round(dx + x * s), Math.round(dy + y * s), 1, 1).data;
      out[`${x},${y}`] = '#' + [d[0], d[1], d[2]].map((v) => v.toString(16).padStart(2, '0')).join('');
    }
    return out;
  },

  async prepareSlides(jpegs, fitMode = null) {
    const outW = session.width, outH = session.height;
    if (outW > outH) { SS_W = 2880; SS_H = Math.max(2, Math.round(2880 * outH / outW)); }
    else { SS_H = 2880; SS_W = Math.max(2, Math.round(2880 * outW / outH)); }
    const slides = [];
    for (const b64 of jpegs) {
      try {
        const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        const bmp = await decodeImage(bytes);
        slides.push(fitSlideCanvas(bmp, fitMode));
        bmp.close();
      } catch (e) {
        log('skipping unreadable slide:', e?.message ?? e);
      }
    }
    session.slides = slides;
    return slides.length;
  },

  async renderSlides({ order, slideSeconds, fps, fade, total, kenburns, width, height, quality, bitrate }) {
    const n = order.length;
    const D = Math.max(2, Math.round(slideSeconds * fps));
    const t0 = performance.now();
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d', { alpha: false });
    ctx.imageSmoothingQuality = 'high';
    const out = new Output({ format: new Mp4OutputFormat({ fastStart: 'in-memory' }), target: new BufferTarget() });
    const rate = bitrate ?? crfToBitrate(quality, width, height, fps);
    const vSrc = new VideoSampleSource({ codec: 'avc', keyFrameInterval: 2, quality: new Quality({ bitrate: rate }), latencyMode: 'quality' });
    out.addVideoTrack(vSrc, { frameRate: fps });
    const aSrc = new AudioBufferSource({ codec: 'aac', bitrate: 128000 });
    out.addAudioTrack(aSrc);
    session.output2 = out;
    session.vSrc2 = vSrc;
    session.aSrc2 = aSrc;
    await out.start();

    const perSlide = D / fps;
    const crossOff = perSlide - fade;
    const drawSlide = (idx, on, alpha = 1) => {
      const slide = session.slides[order[idx] % session.slides.length];
      const kind = kenburns ? MOTIONS[idx % MOTIONS.length] : null;
      const m = kind ? kbMotion(kind, on, D) : { z: 1, fx: 0.5, fy: 0.5 };
      const sw = SS_W / m.z, sh = SS_H / m.z;
      const sx = (SS_W - sw) * m.fx, sy = (SS_H - sh) * m.fy;
      if (alpha < 1) ctx.globalAlpha = alpha;
      ctx.drawImage(slide, sx, sy, sw, sh, 0, 0, width, height);
      if (alpha < 1) ctx.globalAlpha = 1;
    };

    const totalFrames = Math.round(total * fps);
    for (let f = 0; f < totalFrames; f++) {
      const t = f / fps;
      let idx = 0, local = t;
      for (let k = 1; k < n; k++) {
        const off = k * crossOff;
        if (t >= off + fade) { idx = k; local = t - off - fade; }
        else if (t >= off) {
          const frac = (t - off) / fade;
          drawSlide(k - 1, D - 1 - Math.round((1 - frac) * fade * fps), 1);
          drawSlide(k, Math.round(frac * fade * fps), frac);
          idx = -1;
          break;
        }
      }
      if (idx >= 0) drawSlide(idx, Math.round(local * fps), 1);
      drawCaptions(ctx, session.captions, t);
      drawAvatar(ctx, session.avatar, t, width, height);
      const sample = sampleFromCanvas(ctx, canvas, t, fps);
      await vSrc.add(sample);
      sample.close();
      if (f > 0 && f % 150 === 0) log(`slideshow frame ${f}/${totalFrames}`);
    }
    session.slidesFrames = totalFrames;
    session.pullPos = 0;
    return { frames: totalFrames, ms: performance.now() - t0 };
  },

  async extractAudio16k({ url, startSec, endSec }) {
    const input = new Input({ formats: ALL_FORMATS, source: new UrlSource(url) });
    try {
      const aTrack = await input.getPrimaryAudioTrack();
      if (!aTrack) return { samples: 0, sampleRate: 16000 };
      const TARGET = 16000;
      const dur = Math.max(0.5, endSec - startSec);
      const totalOut = Math.ceil(dur * TARGET);
      const pcm16 = new Int16Array(totalOut);
      const sink = new AudioBufferSink(aTrack);
      for await (const { buffer, timestamp } of sink.buffers(startSec, endSec)) {
        const rate = buffer.sampleRate;
        const ch0 = buffer.getChannelData(0);
        const ch1 = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : null;
        const outStart = Math.max(0, Math.floor((timestamp - startSec) * TARGET));
        const outEnd = Math.min(totalOut, Math.floor((timestamp + buffer.duration - startSec) * TARGET));
        for (let o = outStart; o < outEnd; o++) {
          const tInBuf = (o / TARGET) - (timestamp - startSec);
          const sIdx = Math.max(0, Math.min(ch0.length - 1, Math.floor(tInBuf * rate)));
          const val = ch1 ? (ch0[sIdx] + ch1[sIdx]) * 0.5 : ch0[sIdx];
          pcm16[o] = Math.max(-32768, Math.min(32767, Math.round(val * 32767)));
        }
      }
      session ??= new Session();
      session.extractedAudio = new Uint8Array(pcm16.buffer);
      session.extractedPos = 0;
      return { samples: totalOut, bytes: session.extractedAudio.byteLength, sampleRate: TARGET };
    } finally {
      try { await input.cancel?.(); } catch { /* ignore */ }
    }
  },

  async pullExtractedAudio(chunkSize = 4 * 1024 * 1024) {
    const b = session?.extractedAudio;
    if (!b) return { b64: '', done: true };
    const pos = session.extractedPos ?? 0;
    const end = Math.min(pos + chunkSize, b.length);
    let bin = '';
    for (let i = pos; i < end; i += 0x8000) {
      bin += String.fromCharCode.apply(null, b.subarray(i, Math.min(i + 0x8000, end)));
    }
    session.extractedPos = end;
    if (end >= b.length) session.extractedAudio = null;
    return { b64: btoa(bin), done: end >= b.length };
  },

  async renderVideoClip({
    videoUrl, audioUrl = null, startSec, endSec, fps, width, height,
    quality, bitrate, fit = 'crop', gameAudioGain = 0.12,
  }) {
    const t0 = performance.now();
    const videoInput = new Input({ formats: ALL_FORMATS, source: new UrlSource(videoUrl) });
    let audioInput = null;
    try {
      const videoTrack = await videoInput.getPrimaryVideoTrack();
      if (!videoTrack) throw new Error('source video has no decodable video track');
      const srcDur = await videoInput.computeDuration();
      const s0 = Math.max(0, Math.min(startSec, Math.max(0, srcDur - 1)));
      const s1 = Math.max(s0 + 0.5, Math.min(endSec, srcDur));
      const clipDur = s1 - s0;
      const totalFrames = Math.max(1, Math.round(clipDur * fps));
      const srcW = videoTrack.displayWidth ?? videoTrack.codedWidth;
      const srcH = videoTrack.displayHeight ?? videoTrack.codedHeight;

      session.bgAudio = null;
      if (gameAudioGain > 0) {
        try {
          let aTrack = null;
          if (audioUrl) {
            audioInput = new Input({ formats: ALL_FORMATS, source: new UrlSource(audioUrl) });
            aTrack = await audioInput.getPrimaryAudioTrack().catch(() => null);
          } else {
            aTrack = await videoInput.getPrimaryAudioTrack().catch(() => null);
          }
          if (aTrack) {
            const OUT = 44100;
            const need = Math.ceil(clipDur * OUT);
            const left = new Float32Array(need);
            const right = new Float32Array(need);
            const aSink = new AudioBufferSink(aTrack);
            for await (const { buffer, timestamp } of aSink.buffers(s0, s1)) {
              const rate = buffer.sampleRate;
              const ch0 = buffer.getChannelData(0);
              const ch1 = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : ch0;
              const baseOut = Math.round((timestamp - s0) * OUT);
              for (let i = 0; i < ch0.length; i++) {
                const pos = baseOut + Math.round((i / rate) * OUT);
                if (pos >= 0 && pos < need) { left[pos] = ch0[i]; right[pos] = ch1[i]; }
              }
            }
            session.bgAudio = { left, right, gain: gameAudioGain };
            log(`clip game audio extracted (${clipDur.toFixed(1)}s @ gain ${gameAudioGain})`);
          }
        } catch (e) {
          log('game audio mix skipped:', e?.message ?? e);
        }
      }

      const canvas = new OffscreenCanvas(width, height);
      const ctx = canvas.getContext('2d', { alpha: false });
      ctx.imageSmoothingQuality = 'high';
      const rawCanvas = new OffscreenCanvas(width, height);
      const rawCtx = rawCanvas.getContext('2d', { alpha: false });
      rawCtx.imageSmoothingQuality = 'high';

      const out = new Output({ format: new Mp4OutputFormat({ fastStart: 'in-memory' }), target: new BufferTarget() });
      const rate = bitrate ?? crfToBitrate(quality, width, height, fps);
      const vSrc = new VideoSampleSource({
        codec: 'avc', keyFrameInterval: 2, quality: new Quality({ bitrate: rate }), latencyMode: 'quality',
      });
      out.addVideoTrack(vSrc, { frameRate: fps });
      const aSrc = new AudioBufferSource({ codec: 'aac', bitrate: 128000 });
      out.addAudioTrack(aSrc);
      session.output2 = out;
      session.vSrc2 = vSrc;
      session.aSrc2 = aSrc;
      await out.start();

      const coverScale = Math.max(width / srcW, height / srcH);
      const coverW = srcW * coverScale, coverH = srcH * coverScale;
      const coverX = (width - coverW) / 2, coverY = (height - coverH) / 2;

      const fgScale = Math.min(width / srcW, height / srcH) * (fit === 'zoom' ? 1.38 : 1.0);
      const fgW = srcW * fgScale, fgH = srcH * fgScale;
      const fgX = (width - fgW) / 2, fgY = Math.round((height - fgH) * 0.44);

      const drawFramed = (sample) => {
        if (fit === 'crop') {
          rawCtx.fillStyle = '#000000';
          rawCtx.fillRect(0, 0, width, height);
          sample.draw(rawCtx, coverX, coverY, coverW, coverH);
        } else {
          rawCtx.save();
          rawCtx.filter = 'blur(28px) brightness(0.42)';
          sample.draw(rawCtx, coverX, coverY, coverW, coverH);
          rawCtx.restore();
          rawCtx.save();
          rawCtx.shadowColor = 'rgba(0,0,0,0.65)';
          rawCtx.shadowBlur = 28;
          rawCtx.fillStyle = '#000000';
          rawCtx.fillRect(Math.max(0, fgX), fgY, Math.min(width, fgW), fgH);
          rawCtx.restore();
          rawCtx.save();
          rawCtx.beginPath();
          rawCtx.rect(0, fgY, width, fgH);
          rawCtx.clip();
          sample.draw(rawCtx, fgX, fgY, fgW, fgH);
          rawCtx.restore();
        }
      };

      const maxSrcT = Math.max(s0, srcDur - 0.04);
      const timestamps = Array.from({ length: totalFrames }, (_, f) => Math.min(s0 + f / fps, maxSrcT));
      const vSink = new VideoSampleSink(videoTrack);
      let f = 0, hasFrame = false;
      for await (const sample of vSink.samplesAtTimestamps(timestamps)) {
        if (sample) {
          try { drawFramed(sample); hasFrame = true; }
          finally { try { sample.close(); } catch { /* ignore */ } }
        } else if (!hasFrame) {
          rawCtx.fillStyle = '#000000';
          rawCtx.fillRect(0, 0, width, height);
        }
        const outT = f / fps;
        ctx.drawImage(rawCanvas, 0, 0);
        drawCaptions(ctx, session.captions, outT);
        drawAvatar(ctx, session.avatar, outT, width, height);
        const outSample = sampleFromCanvas(ctx, canvas, outT, fps);
        await vSrc.add(outSample);
        outSample.close();
        f++;
        if (f % 150 === 0 || f === totalFrames) log(`clip frame ${f}/${totalFrames}`);
      }
      session.slidesFrames = f;
      session.pullPos = 0;
      return { frames: f, ms: performance.now() - t0 };
    } finally {
      try { await videoInput.cancel?.(); } catch { /* ignore */ }
      try { await audioInput?.cancel?.(); } catch { /* ignore */ }
    }
  },

  async finish() {
    if (session.output2) {
      const buf = session.buildAudioBuffer();
      await session.aSrc2.add(buf);
      await session.aSrc2.close();
      await session.vSrc2.close();
      await session.output2.finalize();
      session.bytes = new Uint8Array(session.output2.target.buffer);
      session.pullPos = 0;
      return { frames: session.slidesFrames, bytes: session.bytes.byteLength };
    }
    const info = await session.finish();
    return { frames: info.frames, bytes: session.bytes.byteLength };
  },

  async pullBytes(chunkSize = 4 * 1024 * 1024) {
    const b = session.bytes;
    if (!b) throw new Error('nothing finalized yet');
    const pos = session.pullPos ?? 0;
    const end = Math.min(pos + chunkSize, b.length);
    let bin = '';
    for (let i = pos; i < end; i += 0x8000) {
      bin += String.fromCharCode.apply(null, b.subarray(i, Math.min(i + 0x8000, end)));
    }
    session.pullPos = end;
    return { b64: btoa(bin), done: end >= b.length, total: b.length };
  },

  measureText(text, sizePx) {
    measureCtx ??= new OffscreenCanvas(8, 8).getContext('2d');
    measureCtx.font = `${sizePx}px "Anton", sans-serif`;
    return measureCtx.measureText(text).width;
  },

  async debugFrame(t) {
    const ctx = session.ctx;
    ctx.fillStyle = '#202020';
    ctx.fillRect(0, 0, session.width, session.height);
    drawCaptions(ctx, session.captions, t);
    drawAvatar(ctx, session.avatar, t, session.width, session.height);
    const blob = await session.canvas.convertToBlob({ type: 'image/png' });
    const buf = new Uint8Array(await blob.arrayBuffer());
    let bin = '';
    for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode.apply(null, buf.subarray(i, Math.min(i + 0x8000, buf.length)));
    return btoa(bin);
  },

  async heal(bytes, { maxDuration }) {
    const input = new Input({ formats: ALL_FORMATS, source: new BlobSource(new Blob([bytes])) });
    const video = await input.getPrimaryVideoTrack().catch(() => null);
    const audio = await input.getPrimaryAudioTrack().catch(() => null);
    const dur = input.format.duration ?? 0;
    const stats = video ? await video.computePacketStats(100) : null;
    const out = {
      duration: dur, hasAudio: !!audio, audioCodec: audio?.codec ?? null,
      audioSampleRate: audio?.sampleRate ?? null, videoCodec: video?.codec ?? null,
      width: video?.codedWidth ?? 0, height: video?.codedHeight ?? 0,
      fps: stats?.averagePacketRate ?? 0, needsTrim: dur > maxDuration, needsAudio: !audio,
    };
    await input.cancel();
    if (!out.needsTrim) return { ...out, fixed: null };
    if (out.needsAudio) return { ...out, fixed: null, blocked: 'missing audio track (reels need an audio stream)' };
    const src = new Input({ formats: ALL_FORMATS, source: new BlobSource(new Blob([bytes])) });
    const output = new Output({ format: new Mp4OutputFormat({ fastStart: 'in-memory' }), target: new BufferTarget() });
    const conv = await Conversion.init({ input: src, output, trim: { start: 0, end: maxDuration } });
    await conv.execute();
    out.fixed = new Uint8Array(output.target.buffer);
    return out;
  },
};

let measureCtx = null;
