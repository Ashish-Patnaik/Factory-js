// storyboard.js - 100% programmatic 9:16 visual director (zero extra AI API calls).
// Turns the existing script, title, ASR word timings, and live DOM assets into a
// 5-6 scene motion-graphics timeline with auto-theming, real stat/comparison charts,
// 3-node flow diagrams, real code terminals, hero image cutaways, and procedural SFX cues.

export const THEMES = {
  amber: {
    key: 'amber',
    paper: '#F7F4EC',
    grid: '#E4DFD1',
    ink: '#111111',
    cardBg: '#FFFFFF',
    accent: '#FFE500',   // Electric Yellow
    accent2: '#FF5436',  // Editorial Coral-Red
    muted: '#52525B',
    pillText: '#111111',
  },
  cyan: {
    key: 'cyan',
    paper: '#F2F6FA',
    grid: '#DCE5EE',
    ink: '#111111',
    cardBg: '#FFFFFF',
    accent: '#4CE8FF',   // Signal Cyan
    accent2: '#FF6B00',  // Punchy Orange
    muted: '#475569',
    pillText: '#111111',
  },
  emerald: {
    key: 'emerald',
    paper: '#F4F7F0',
    grid: '#DDE6D5',
    ink: '#111111',
    cardBg: '#FFFFFF',
    accent: '#C8FF00',   // Acid Lime
    accent2: '#2563EB',  // Cobalt Blue
    muted: '#4B5563',
    pillText: '#111111',
  },
  violet: {
    key: 'violet',
    paper: '#F6F3FA',
    grid: '#E3DCF0',
    ink: '#111111',
    cardBg: '#FFFFFF',
    accent: '#C4B5FD',   // Editorial Lilac
    accent2: '#FF3B8B',  // Hot Pink
    muted: '#52525B',
    pillText: '#111111',
  },
};

const STOP = new Set(
  'a an the and or but if of in on at to for with by from is are was were be been being ' +
  'this that these those it its they them their we our you your i my me he she his her ' +
  'just really actually very so too also into out up down over under about through than ' +
  'then now here there when where why how what which who can could will would should do ' +
  'does did have has had get gets got make makes made'.split(' '),
);

function hostOf(url) {
  try {
    return new URL(url).hostname.replace(/^www\./i, '');
  } catch {
    return 'nerdysics.dev';
  }
}

export function pickThemeAndBadge({ url = '', title = '', script = '', entertainment = false }) {
  const domain = hostOf(url);
  const hay = `${domain} ${title} ${script.slice(0, 400)}`.toLowerCase();

  if (entertainment) {
    return { themeKey: 'violet', theme: THEMES.violet, badge: 'ENTERTAINMENT', domain };
  }
  if (/(\$|cost|bill|price|budget|fortune|token|benchmark|\d+x\b|faster|slower|burn)/i.test(hay)) {
    const badge = /cost|bill|\$|fortune|price/i.test(hay) ? 'AI COST ALERT' : 'SPEED BENCHMARK';
    return { themeKey: 'amber', theme: THEMES.amber, badge, domain };
  }
  if (/(github\.com|linux|kernel|rust|wasm|webassembly|terminal|cli\b|open.?source|docker|git\b|emulator|kernel|compiler)/i.test(hay)) {
    const badge = domain.includes('github.com')
      ? 'GITHUB TRENDING'
      : /linux|kernel|wasm/i.test(hay)
        ? 'SYSTEMS DEEP DIVE'
        : 'OPEN SOURCE';
    return { themeKey: 'emerald', theme: THEMES.emerald, badge, domain };
  }
  if (/(\bai\b|llm|claude|openai|anthropic|gemini|deepmind|model|agent|robot|neural|huggingface|paper)/i.test(hay)) {
    const badge = domain.includes('huggingface') ? 'AI RESEARCH' : 'AI BREAKTHROUGH';
    return { themeKey: 'cyan', theme: THEMES.cyan, badge, domain };
  }
  return {
    themeKey: 'violet',
    theme: THEMES.violet,
    badge: /browser|engine|css|web|react|js/i.test(hay) ? 'WEB DEV DROP' : 'TECH DEEP DIVE',
    domain,
  };
}

// Split script into sentences and attach exact [start, end] timestamps from ASR words[].
function buildSentenceTimings(script, words, totalS) {
  const raw = String(script ?? '')
    .replace(/\s+/g, ' ')
    .trim()
    .match(/[^.!?]+[.!?]+|[^.!?]+$/g) ?? [];
  const sentences = raw.map((s) => s.trim()).filter(Boolean);
  if (!sentences.length) {
    return [{ text: 'Tech deep dive.', start: 0, end: totalS, wordStart: 0, wordEnd: 0 }];
  }

  const wordList = Array.isArray(words) && words.length ? words : null;
  if (!wordList) {
    // Proportional fallback when --no-asr is active
    const counts = sentences.map((s) => Math.max(1, s.split(/\s+/).length));
    const sum = counts.reduce((a, b) => a + b, 0);
    let cur = 0;
    return sentences.map((text, i) => {
      const dur = (totalS * counts[i]) / sum;
      const out = { text, start: cur, end: cur + dur, wordStart: 0, wordEnd: 0 };
      cur += dur;
      return out;
    });
  }

  // Map each sentence's word count sequentially onto aligned script words
  let wIdx = 0;
  const out = [];
  for (let i = 0; i < sentences.length; i++) {
    const count = sentences[i].split(/\s+/).filter((t) => /[a-zA-Z0-9]/.test(t)).length;
    const sIdx = Math.min(wIdx, wordList.length - 1);
    const eIdx = i === sentences.length - 1
      ? wordList.length - 1
      : Math.min(wordList.length - 1, Math.max(sIdx, wIdx + count - 1));
    const start = i === 0 ? 0 : wordList[sIdx].start;
    const end = i === sentences.length - 1 ? totalS : Math.max(start + 0.4, wordList[eIdx].end);
    out.push({ text: sentences[i], start, end, wordStart: sIdx, wordEnd: eIdx });
    wIdx = Math.min(wordList.length, wIdx + Math.max(1, count));
  }
  return out;
}

// Wrap a title/sentence into 2–3 bold punchy uppercase lines for the 0–2.7s Kinetic Hook.
function buildHookLines(title, fallbackSentence) {
  let src = String(title || fallbackSentence || 'NEW TECH DROP')
    .replace(/#shorts?/gi, '')
    .replace(/[|•—–].*$/, '') // strip trailing site names like " | HackerNoon"
    .replace(/[^\w\s$%?!.'+-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  const words = src.split(' ').filter(Boolean).slice(0, 9);
  if (!words.length) return [{ text: 'TECH BREAKTHROUGH', highlight: true }];

  // Pack into 2–3 balanced short lines (<= 14 chars ideal per line)
  const lines = [];
  let cur = '';
  for (const w of words) {
    const cand = cur ? `${cur} ${w}` : w;
    if (cur && cand.length > 13 && lines.length < 2) {
      lines.push(cur.toUpperCase());
      cur = w;
    } else {
      cur = cand;
    }
  }
  if (cur) lines.push(cur.toUpperCase());
  const finalLines = lines.slice(0, 3);

  // Highlight whichever line has a number/metric, otherwise highlight the middle punchline
  let hiIdx = finalLines.findIndex((l) => /(\d|\$|%|X\b)/i.test(l));
  if (hiIdx === -1) hiIdx = finalLines.length >= 2 ? 1 : 0;

  return finalLines.map((text, i) => ({ text, highlight: i === hiIdx }));
}

// Scan script for real concrete metrics/numbers (e.g., "15x", "95%", "$0", "0.4s", "7 months").
function detectMetricVisual(script, sentences) {
  const re = /(?:(\$\s*\d+(?:[.,]\d+)?\s*[kmb]?)|(\d+(?:[.,]\d+)?)\s*(x|%|ms|sec|secs|seconds|s|gb|mb|tb|k|m|b|months|month|years|year|days|hours|times)\b)/gi;
  let best = null;

  for (const sent of sentences) {
    for (const m of sent.text.matchAll(re)) {
      const full = m[0].replace(/\s+/g, '');
      const isDollar = Boolean(m[1]);
      const rawNum = parseFloat((m[1] || m[2] || '0').replace(/[^0-9.]/g, ''));
      if (!Number.isFinite(rawNum)) continue;
      const unit = isDollar ? '$' : String(m[3] || '').toLowerCase();
      // Score multipliers/percentages/dollars highest
      let score = 1;
      if (unit === 'x' || unit === 'times') score = 5;
      else if (unit === '%' || isDollar) score = 4;
      else if (unit === 'ms' || unit === 's' || unit === 'sec' || unit === 'seconds') score = 3;
      if (rawNum === 0 && !isDollar) score -= 1;

      const idx = m.index ?? 0;
      const before = sent.text.slice(Math.max(0, idx - 32), idx).trim();
      const after = sent.text.slice(idx + m[0].length, idx + m[0].length + 34).trim();
      const snippet = `${before} ${m[0]} ${after}`.replace(/\s+/g, ' ').trim();

      if (!best || score > best.score) {
        best = {
          score,
          display: isDollar ? full.toUpperCase() : `${rawNum}${unit === 'times' ? 'x' : unit}`,
          value: rawNum,
          unit: isDollar ? '$' : (unit === 'times' ? 'x' : unit),
          isDollar,
          sentence: sent.text,
          snippet,
          time: (sent.start + sent.end) / 2,
          isComparison: /(\d+x\b|faster|slower|more|less|cheaper|higher|lower|vs\b|versus|instead|compared)/i.test(sent.text),
        };
      }
    }
  }
  return best;
}

function compactPhrase(sentence, maxWords = 5) {
  const cleaned = String(sentence ?? '')
    .replace(/[.!?]+$/, '')
    .replace(/\s+/g, ' ')
    .trim();
  const words = cleaned.split(' ').filter(Boolean);
  if (words.length <= maxWords) return cleaned;
  // Keep leading meaningful words for a punchy card header
  const meaningful = words.filter((w, i) => i === 0 || !STOP.has(w.toLowerCase().replace(/[^a-z]/g, '')));
  return (meaningful.length >= 3 ? meaningful : words).slice(0, maxWords).join(' ');
}

function splitTwoLines(text, maxCharsPerLine = 26) {
  const words = String(text ?? '').replace(/\s+/g, ' ').trim().split(' ').filter(Boolean);
  if (!words.length) return ['Smart engineering wins.', ''];
  let l1 = '', l2 = '';
  for (const w of words) {
    if (!l2 && (l1 ? `${l1} ${w}` : w).length <= maxCharsPerLine) {
      l1 = l1 ? `${l1} ${w}` : w;
    } else if ((l2 ? `${l2} ${w}` : w).length <= maxCharsPerLine + 4) {
      l2 = l2 ? `${l2} ${w}` : w;
    } else break;
  }
  return [l1 || words.slice(0, 4).join(' '), l2];
}

// Snap a target timestamp softly to the nearest sentence boundary (within ±1.25s) so cuts feel musical.
function snapToSentence(targetT, sentences, minT, maxT) {
  let best = targetT;
  let bestDist = 1.25;
  for (const s of sentences) {
    const d = Math.abs(s.start - targetT);
    if (d < bestDist && s.start >= minT && s.start <= maxT) {
      best = s.start;
      bestDist = d;
    }
  }
  return Math.max(minT, Math.min(maxT, best));
}

function buildFlowNodes(sentences, startT, endT) {
  const mid = sentences.filter((s) => s.end > startT && s.start < endT);
  const pool = mid.length >= 3 ? mid : sentences.slice(1, -1);
  const picks = [];
  if (pool.length >= 3) {
    picks.push(pool[0], pool[Math.floor(pool.length / 2)], pool[pool.length - 1]);
  } else {
    const fallback = [...pool, ...sentences];
    for (let i = 0; i < 3; i++) picks.push(fallback[i % fallback.length]);
  }
  const badges = ['STEP 01', 'STEP 02', 'IMPACT'];
  return picks.slice(0, 3).map((s, i) => ({
    badge: badges[i],
    title: compactPhrase(s.text, 5),
    sub: s.text.length > 52 ? s.text.slice(0, 49).trim() + '...' : s.text,
  }));
}

export function buildStoryboard({
  url = '',
  title = '',
  script = '',
  words = [],
  totalS = 40,
  domAssets = {},
  brand = '@Nerdysics',
  entertainment = false,
  bgm = true,
  sfx = true,
} = {}) {
  const dur = Math.max(6, Number(totalS) || 35);
  const { themeKey, theme, badge, domain } = pickThemeAndBadge({
    url,
    title: title || domAssets.title || '',
    script,
    entertainment,
  });
  const sentences = buildSentenceTimings(script, words, dur);

  // 1. Scene boundaries
  const hookEnd = dur < 14
    ? Math.min(2.4, dur * 0.25)
    : snapToSentence(2.7, sentences, 2.0, 3.4);

  const closerDur = dur < 16 ? Math.min(4.0, dur * 0.3) : Math.min(6.6, Math.max(4.8, dur * 0.16));
  const closerStart = snapToSentence(dur - closerDur, sentences, hookEnd + 3.0, dur - 3.6);

  const midSpan = Math.max(3.0, closerStart - hookEnd);
  const midCount = midSpan >= 22 ? 4 : midSpan >= 14 ? 3 : midSpan >= 8 ? 2 : 1;
  const cuts = [hookEnd];
  for (let i = 1; i < midCount; i++) {
    const raw = hookEnd + (midSpan * i) / midCount;
    const prev = cuts[cuts.length - 1];
    cuts.push(snapToSentence(raw, sentences, prev + 3.2, closerStart - 3.2));
  }
  cuts.push(closerStart);

  const metric = detectMetricVisual(script, sentences);
  const hasCode = Array.isArray(domAssets.codeLines) && domAssets.codeLines.length >= 2;
  const hasHero = Boolean(domAssets.hasHeroImage);
  const quotes = [
    domAssets.quote || sentences[1]?.text || domAssets.subtitle || '',
    domAssets.quote2 || sentences[Math.min(sentences.length - 2, 3)]?.text || domAssets.title || '',
  ].map((q) => String(q ?? '').replace(/\s+/g, ' ').trim());

  const scenes = [];

  // Scene 1: Kinetic Hook Opener
  const hookLines = buildHookLines(title || domAssets.title, sentences[0]?.text);
  const hookSub = compactPhrase(domAssets.subtitle || sentences[0]?.text || '', 9);
  scenes.push({
    id: 'hook',
    type: 'hook',
    start: 0,
    end: hookEnd,
    badge,
    lines: hookLines,
    subtitle: hookSub.length > 58 ? hookSub.slice(0, 55) + '...' : hookSub,
  });

  // Middle Scenes (2..N-1) — dynamically composed from real page/script assets
  let usedChart = false;
  let usedFlow = false;
  let usedTerminal = false;
  let usedHero = false;

  for (let i = 0; i < midCount; i++) {
    const s0 = cuts[i];
    const s1 = cuts[i + 1];

    if (i === 0) {
      // Scene 2: Real Webpage Framed Proof Card + Neon Highlighter Sweep
      scenes.push({
        id: `proof_${i}`,
        type: 'proof',
        start: s0,
        end: s1,
        urlLabel: url ? url.replace(/^https?:\/\/(www\.)?/i, '').slice(0, 44) : domain,
        tag: 'LIVE SOURCE',
        quote: quotes[0].slice(0, 125),
        scrollStartFrac: 0.0,
        scrollEndFrac: 0.28,
      });
      continue;
    }

    if (!usedChart && metric && i === 1) {
      usedChart = true;
      if (metric.isComparison && metric.value >= 2 && metric.value <= 500) {
        scenes.push({
          id: 'chart',
          type: 'chart',
          start: s0,
          end: s1,
          kicker: 'REAL BENCHMARK',
          heading: compactPhrase(metric.sentence, 6),
          leftLabel: 'Baseline',
          leftVal: metric.unit === '%' ? '0%' : '1.0x',
          rightLabel: compactPhrase(title || 'New Setup', 3),
          rightValNum: metric.value,
          rightUnit: metric.unit,
          rightDisplay: metric.display,
          footnote: compactPhrase(metric.snippet, 8),
        });
      } else {
        scenes.push({
          id: 'stat',
          type: 'stat',
          start: s0,
          end: s1,
          kicker: 'KEY NUMBER',
          valueNum: metric.value,
          unit: metric.unit,
          isDollar: metric.isDollar,
          display: metric.display,
          label: compactPhrase(metric.sentence, 6),
          sub: metric.sentence.length > 84 ? metric.sentence.slice(0, 81) + '...' : metric.sentence,
        });
      }
      continue;
    }

    if (!usedTerminal && hasCode && (i === 2 || (!metric && i === 1))) {
      usedTerminal = true;
      scenes.push({
        id: 'terminal',
        type: 'terminal',
        start: s0,
        end: s1,
        title: `zsh — ${domain}`,
        lines: domAssets.codeLines.slice(0, 6),
      });
      continue;
    }

    if (!usedHero && hasHero && (i >= 2 || (!metric && !hasCode))) {
      usedHero = true;
      const midSent = sentences.find((s) => s.start >= s0 - 0.5) ?? sentences[Math.floor(sentences.length / 2)];
      scenes.push({
        id: 'visual',
        type: 'visual',
        start: s0,
        end: s1,
        kicker: domain.toUpperCase(),
        caption: compactPhrase(midSent?.text || title || domain, 8),
      });
      continue;
    }

    if (!usedFlow) {
      usedFlow = true;
      scenes.push({
        id: 'flow',
        type: 'flow',
        start: s0,
        end: s1,
        kicker: 'HOW IT WORKS',
        nodes: buildFlowNodes(sentences, s0, s1),
      });
      continue;
    }

    // Fallback: 2nd cleanly-scrolled real webpage section further down the article
    scenes.push({
      id: `proof_${i}`,
      type: 'proof',
      start: s0,
      end: s1,
      urlLabel: url ? url.replace(/^https?:\/\/(www\.)?/i, '').slice(0, 44) : domain,
      tag: 'KEY RECEIPT',
      quote: quotes[1].slice(0, 125),
      scrollStartFrac: 0.32,
      scrollEndFrac: 0.65,
    });
  }

  // Final Scene: Nerdysics Takeaway + Comment-Bait Question + Follow Pill
  const lastSent = sentences[sentences.length - 1]?.text ?? 'What do you think?';
  const prevSent = sentences.length >= 2 ? sentences[sentences.length - 2].text : (title || lastSent);
  const hasQuestion = /\?/.test(lastSent);
  const [tkLine1, tkLine2] = splitTwoLines(compactPhrase(hasQuestion ? prevSent : lastSent, 9), 24);
  const questionText = hasQuestion
    ? (lastSent.length > 52 ? compactPhrase(lastSent, 8) + '?' : lastSent)
    : 'Would you actually use this?';

  scenes.push({
    id: 'closer',
    type: 'closer',
    start: closerStart,
    end: dur,
    brand,
    line1: tkLine1,
    line2: tkLine2 || 'Built for modern devs.',
    sub: compactPhrase(title || domain, 7),
    question: questionText,
  });

  // Programmatic SFX cue sheet synced to every scene cut & internal animation beat
  const sfxCues = [];
  if (sfx) {
    scenes.forEach((sc, idx) => {
      sfxCues.push({ t: Math.max(0.03, sc.start), type: idx === 0 || sc.type === 'closer' ? 'whoosh_heavy' : 'whoosh' });
      if (sc.type === 'proof') {
        sfxCues.push({ t: sc.start + 1.6, type: 'pop', pitch: 500 });
      } else if (sc.type === 'chart') {
        sfxCues.push({ t: sc.start + 0.5, type: 'pop', pitch: 420 });
        sfxCues.push({ t: sc.start + 2.0, type: 'pop', pitch: 640 });
      } else if (sc.type === 'stat') {
        sfxCues.push({ t: sc.start + 0.45, type: 'pop', pitch: 580 });
      } else if (sc.type === 'flow') {
        sfxCues.push({ t: sc.start + 0.3, type: 'pop', pitch: 460 });
        sfxCues.push({ t: sc.start + 1.8, type: 'pop', pitch: 560 });
        sfxCues.push({ t: sc.start + 3.4, type: 'pop', pitch: 700 });
      } else if (sc.type === 'terminal') {
        for (let k = 0; k < 6; k++) {
          sfxCues.push({ t: sc.start + 0.35 + k * 0.42, type: 'tick' });
        }
        sfxCues.push({ t: sc.start + Math.min(4.0, (sc.end - sc.start) * 0.72), type: 'pop', pitch: 740 });
      } else if (sc.type === 'closer') {
        sfxCues.push({ t: sc.start + Math.min(2.2, (sc.end - sc.start) * 0.42), type: 'chime' });
      }
    });
  }

  return {
    version: 1,
    totalS: dur,
    brand,
    domain,
    themeKey,
    theme,
    bgm: Boolean(bgm),
    sfx: Boolean(sfx),
    scenes,
    sfxCues,
  };
}