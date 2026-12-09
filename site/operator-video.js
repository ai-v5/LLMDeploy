(() => {
  const gallery = document.querySelector('.architecture-gallery');
  if (!gallery) return;

  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

  function formatTime(seconds) {
    const wholeSeconds = Math.floor(seconds);
    return `${Math.floor(wholeSeconds / 60)}:${String(wholeSeconds % 60).padStart(2, '0')}`;
  }

  const players = [...gallery.querySelectorAll('[data-operator-video]')].map(figure => {
    const player = figure.querySelector('.operator-player');
    const video = figure.querySelector('video');
    const controls = player.querySelector('.video-controls');
    const playButton = controls.querySelector('[data-video-play]');
    const playLabel = playButton.textContent;
    const progress = controls.querySelector('[data-video-progress]');
    const playbackTime = controls.querySelector('.playback-time');
    const fullscreen = controls.querySelector('[data-video-fullscreen]');
    const fullscreenLabel = fullscreen.textContent;
    const chapters = figure.querySelector('.video-chapters');
    const steps = [...chapters.querySelectorAll('[data-seek]')];
    const starts = steps.map(button => Number(button.dataset.seek));
    let selected = 0;
    let pending = null;
    let shown = false;

    function highlight(time) {
      const index = starts.findLastIndex(start => start <= time + 0.025);
      if (index < 0 || index === selected) return;
      steps[selected].removeAttribute('aria-current');
      steps[index].setAttribute('aria-current', 'step');
      selected = index;
    }

    function syncProgress() {
      const duration = Number.isFinite(video.duration) ? video.duration : 0;
      const time = pending ?? video.currentTime;
      progress.disabled = !duration;
      progress.max = duration;
      progress.value = time;
      const display = `${formatTime(time)} / ${formatTime(duration)}`;
      if (display !== playbackTime.textContent) playbackTime.textContent = display;
      progress.setAttribute('aria-valuetext', display);
      highlight(time);
    }

    function seek(time) {
      if (video.readyState === 0) {
        pending = time;
        if (video.paused && video.networkState !== HTMLMediaElement.NETWORK_LOADING) video.load();
      } else {
        video.currentTime = time;
      }
      syncProgress();
    }

    function play() {
      // Autoplay can be denied by browser or user settings. The play button remains available.
      video.play().catch(() => {});
    }

    playButton.addEventListener('click', () => {
      if (video.paused || video.ended) play();
      else video.pause();
    });
    for (const event of ['play', 'pause', 'ended']) {
      video.addEventListener(event, () => {
        playButton.textContent = video.paused || video.ended ? playLabel : playButton.dataset.pauseLabel;
      });
    }
    progress.addEventListener('input', () => seek(progress.valueAsNumber));
    chapters.addEventListener('click', event => {
      const button = event.target.closest('[data-seek]');
      if (button) seek(Number(button.dataset.seek));
    });
    video.addEventListener('loadedmetadata', () => {
      if (pending !== null) {
        video.currentTime = pending;
        pending = null;
      }
      syncProgress();
    });
    for (const event of ['durationchange', 'timeupdate', 'seeking']) {
      video.addEventListener(event, syncProgress);
    }
    fullscreen.hidden = !document.fullscreenEnabled;
    fullscreen.addEventListener('click', () => {
      const transition = document.fullscreenElement === player ? document.exitFullscreen() : player.requestFullscreen();
      transition.catch(() => {});
    });
    player.addEventListener('fullscreenchange', () => {
      fullscreen.textContent = document.fullscreenElement === player ? fullscreen.dataset.exitLabel : fullscreenLabel;
    });

    function syncVisibility() {
      if (figure.getClientRects().length === 0) {
        if (!video.paused) video.pause();
        return;
      }
      if (shown) return;
      shown = true;
      video.preload = 'metadata';
      if (!reducedMotion.matches) play();
    }

    video.controls = false;
    controls.hidden = false;
    chapters.hidden = false;
    return syncVisibility;
  });

  function syncPlayers() {
    players.forEach(syncVisibility => syncVisibility());
  }

  gallery.querySelector('.architecture-options').addEventListener('change', syncPlayers);
  const panel = gallery.closest('.deployment-panel');
  if (panel) new MutationObserver(syncPlayers).observe(panel, {attributes: true, attributeFilter: ['hidden']});
  syncPlayers();
})();
