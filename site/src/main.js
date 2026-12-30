import '@fontsource/fredericka-the-great/400.css';
import '@fontsource/special-elite/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';

import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import manifest from './frames-manifest.json';
import './style.css';

gsap.registerPlugin(ScrollTrigger);

const header = document.getElementById('site-header');
const updateHeader = () => {
  header?.classList.toggle('is-scrolled', window.scrollY > 40);
};
window.addEventListener('scroll', updateHeader, { passive: true });
updateHeader();

const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

if (!prefersReduced) {
  initScrollFilm();
}

function chooseSet() {
  const isMobile =
    window.matchMedia('(orientation: portrait) and (max-width: 900px)').matches ||
    window.matchMedia('(max-width: 720px)').matches;
  return isMobile
    ? { name: 'mobile', count: manifest.mobile.count, base: './frames/mobile' }
    : { name: 'desktop', count: manifest.desktop.count, base: './frames/desktop' };
}

function frameUrl(base, index1Based) {
  return `${base}/${String(index1Based).padStart(4, '0')}.webp`;
}

function initScrollFilm() {
  const filmSection = document.getElementById('top');
  const canvas = document.getElementById('film-canvas');
  const progressBar = document.getElementById('film-progress-bar');
  const loadIndicator = document.getElementById('load-indicator');
  const loadBar = document.getElementById('load-indicator-bar');
  const chapters = Array.from(document.querySelectorAll('.film-chapters .chapter'));

  if (!filmSection || !canvas) return;
  const ctx = canvas.getContext('2d', { alpha: true });
  if (!ctx) return;

  const set = chooseSet();
  const total = set.count;
  const images = new Array(total).fill(null);
  let loadedCount = 0;

  let targetFrame = 0;
  let smoothFrame = 0;
  let lastDrawnIdx = -1;
  let lastMobileKey = '';
  let rafId = null;
  let cssWidth = window.innerWidth;
  let cssHeight = window.innerHeight;

  function resizeCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    cssWidth = window.innerWidth;
    cssHeight = window.innerHeight;
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    lastDrawnIdx = -1;
    lastMobileKey = '';
    drawNearest(Math.round(smoothFrame));
  }

  function findNearestLoaded(idx) {
    if (images[idx]) return idx;
    for (let d = 1; d < total; d++) {
      if (idx - d >= 0 && images[idx - d]) return idx - d;
      if (idx + d < total && images[idx + d]) return idx + d;
    }
    return -1;
  }

  // Smooth mobile-only 60fps choreography (scale + horizontal/vertical slide) so the
  // berry feels big, fluid, and dances alongside the text like desktop mode.
  // Desktop mode remains 100% untouched.
  const MOBILE_FRAMING_KEYS = [
    // [progress, scale, anchorX, anchorY]
    [0.00, 1.82, 0.56, 0.430],
    [0.12, 1.74, 0.52, 0.430],
    [0.23, 1.62, 0.48, 0.415],
    [0.32, 1.36, 0.44, 0.405],
    [0.40, 1.24, 0.42, 0.395],
    [0.46, 1.48, 0.47, 0.425],
    [0.50, 1.78, 0.50, 0.450],
    [0.58, 1.74, 0.50, 0.455],
    [0.67, 1.68, 0.50, 0.460],
    [0.75, 1.64, 0.50, 0.460],
    [0.83, 1.20, 0.50, 0.445],
    [0.90, 1.00, 0.50, 0.445],
    [1.00, 1.42, 0.50, 0.465],
  ];

  function mobileFraming(progress) {
    const p = Math.max(0, Math.min(1, progress));
    for (let i = 0; i < MOBILE_FRAMING_KEYS.length - 1; i++) {
      const [p0, s0, x0, y0] = MOBILE_FRAMING_KEYS[i];
      const [p1, s1, x1, y1] = MOBILE_FRAMING_KEYS[i + 1];
      if (p <= p1) {
        const t = (p - p0) / Math.max(1e-6, p1 - p0);
        const e = t * t * (3 - 2 * t);
        return {
          scale: s0 + (s1 - s0) * e,
          anchorX: x0 + (x1 - x0) * e,
          anchorY: y0 + (y1 - y0) * e,
        };
      }
    }
    const last = MOBILE_FRAMING_KEYS[MOBILE_FRAMING_KEYS.length - 1];
    return { scale: last[1], anchorX: last[2], anchorY: last[3] };
  }

  function drawNearest(idx) {
    const useIdx = findNearestLoaded(Math.max(0, Math.min(total - 1, idx)));
    if (useIdx < 0) return;

    const progress = total > 1 ? smoothFrame / (total - 1) : 0;
    const isMobile = set.name === 'mobile';
    const mobileKey = isMobile ? `${useIdx}:${progress.toFixed(4)}` : '';
    if (isMobile ? mobileKey === lastMobileKey : useIdx === lastDrawnIdx) return;

    const img = images[useIdx];
    if (!img.naturalWidth || !img.naturalHeight) return;
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    const imgAspect = img.naturalWidth / img.naturalHeight;
    const viewAspect = cssWidth / cssHeight;
    let baseW;
    let baseH;
    if (viewAspect > imgAspect) {
      baseH = cssHeight;
      baseW = baseH * imgAspect;
    } else {
      baseW = cssWidth;
      baseH = baseW / imgAspect;
    }

    if (isMobile) {
      const { scale, anchorX, anchorY } = mobileFraming(progress);
      const drawW = baseW * scale;
      const drawH = baseH * scale;
      // Slide & zoom smoothly at 60fps around the strawberry's natural vertical center
      const dx = cssWidth * anchorX - drawW * 0.5;
      const dy = cssHeight * anchorY - drawH * 0.36;
      ctx.drawImage(img, dx, dy, drawW, drawH);
      lastMobileKey = mobileKey;
    } else {
      const dx = (cssWidth - baseW) * 0.5;
      const dy = (cssHeight - baseH) * 0.5;
      ctx.drawImage(img, dx, dy, baseW, baseH);
    }
    lastDrawnIdx = useIdx;
  }

  function setChapterForProgress(p) {
    let active = 0;
    if (p >= 0.75) active = 3;
    else if (p >= 0.50) active = 2;
    else if (p >= 0.25) active = 1;

    chapters.forEach((el, i) => {
      el.classList.toggle('is-active', i === active);
    });
    if (progressBar) {
      progressBar.style.width = `${(p * 100).toFixed(2)}%`;
    }
  }

  function tick() {
    const diff = targetFrame - smoothFrame;
    if (Math.abs(diff) < 0.02) {
      smoothFrame = targetFrame;
    } else {
      smoothFrame += diff * 0.16;
    }
    drawNearest(Math.round(smoothFrame));

    if (Math.abs(targetFrame - smoothFrame) >= 0.02) {
      rafId = requestAnimationFrame(tick);
    } else {
      rafId = null;
    }
  }

  function scheduleTick() {
    if (rafId === null) {
      rafId = requestAnimationFrame(tick);
    }
  }

  // Progressive frame order: frame 1 immediately -> every 8th frame -> remainder
  const queue = [];
  const seen = new Set();
  const push = (i) => {
    if (i >= 0 && i < total && !seen.has(i)) {
      seen.add(i);
      queue.push(i);
    }
  };
  push(0);
  for (let i = 0; i < total; i += 8) push(i);
  for (let i = 0; i < total; i++) push(i);

  function loadOne(idx) {
    return new Promise((resolve) => {
      const img = new Image();
      img.decoding = 'async';
      img.src = frameUrl(set.base, idx + 1);
      img.onload = () => {
        images[idx] = img;
        loadedCount += 1;
        if (loadBar) {
          loadBar.style.width = `${Math.round((loadedCount / total) * 100)}%`;
        }
        if (loadedCount === total && loadIndicator) {
          loadIndicator.classList.add('is-done');
        }
        if (idx === 0 || lastDrawnIdx === -1 || Math.abs(idx - Math.round(smoothFrame)) < 8) {
          lastDrawnIdx = -1;
          lastMobileKey = '';
          drawNearest(Math.round(smoothFrame));
        }
        resolve();
      };
      img.onerror = () => resolve();
    });
  }

  (async () => {
    const first = queue.shift();
    if (first !== undefined) {
      await loadOne(first);
    }
    const concurrency = 6;
    let cursor = 0;
    async function worker() {
      while (cursor < queue.length) {
        const nextIdx = queue[cursor++];
        await loadOne(nextIdx);
      }
    }
    await Promise.all(Array.from({ length: concurrency }, worker));
  })();

  ScrollTrigger.create({
    trigger: filmSection,
    start: 'top top',
    end: 'bottom bottom',
    scrub: false,
    onUpdate: (self) => {
      const p = self.progress;
      targetFrame = p * (total - 1);
      setChapterForProgress(p);
      scheduleTick();
    },
  });

  window.addEventListener('resize', resizeCanvas);
  window.addEventListener('orientationchange', () => {
    setTimeout(resizeCanvas, 120);
  });

  resizeCanvas();
  setChapterForProgress(0);
}
