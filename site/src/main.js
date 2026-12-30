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

  function drawNearest(idx) {
    const useIdx = findNearestLoaded(Math.max(0, Math.min(total - 1, idx)));
    if (useIdx < 0) return;
    if (useIdx === lastDrawnIdx) return;

    const img = images[useIdx];
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    // Contain scaling preserves the carefully composed studio margins & transparent alpha!
    const imgAspect = img.naturalWidth / img.naturalHeight;
    const viewAspect = cssWidth / cssHeight;
    let drawW;
    let drawH;
    if (viewAspect > imgAspect) {
      drawH = cssHeight;
      drawW = drawH * imgAspect;
    } else {
      drawW = cssWidth;
      drawH = drawW / imgAspect;
    }
    const dx = (cssWidth - drawW) * 0.5;
    const dy = (cssHeight - drawH) * 0.5;
    ctx.drawImage(img, dx, dy, drawW, drawH);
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
    if (Math.abs(diff) < 0.04) {
      smoothFrame = targetFrame;
    } else {
      smoothFrame += diff * 0.16;
    }
    drawNearest(Math.round(smoothFrame));

    if (Math.abs(targetFrame - smoothFrame) >= 0.04) {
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
        // Immediately paint first frame or refine current view
        if (idx === 0 || lastDrawnIdx === -1 || Math.abs(idx - Math.round(smoothFrame)) < 8) {
          lastDrawnIdx = -1;
          drawNearest(Math.round(smoothFrame));
        }
        resolve();
      };
      img.onerror = () => resolve();
    });
  }

  // Kick frame 1 at once, then stream remaining frames with bounded concurrency (6)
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
