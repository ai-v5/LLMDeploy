(() => {
  const gallery = document.querySelector('.architecture-gallery');
  if (!gallery) return;

  const videos = [...gallery.querySelectorAll('[data-operator-video]')].map(figure => {
    const video = figure.querySelector('video');
    const chapters = figure.querySelector('.video-chapters');
    const steps = [...chapters.querySelectorAll('[data-seek]')];
    const starts = steps.map(button => Number(button.dataset.seek));
    let selected = 0;
    let pending = null;

    function highlight(time) {
      const index = starts.findLastIndex(start => start <= time + 0.025);
      if (index < 0 || index === selected) return;
      steps[selected].removeAttribute('aria-current');
      steps[index].setAttribute('aria-current', 'step');
      selected = index;
    }

    chapters.addEventListener('click', event => {
      const button = event.target.closest('[data-seek]');
      if (!button) return;
      const time = Number(button.dataset.seek);
      if (video.readyState === 0) {
        const startLoading = pending === null;
        pending = time;
        if (startLoading) {
          video.preload = 'metadata';
          video.load();
        }
      } else {
        video.currentTime = time;
      }
      highlight(time);
    });
    video.addEventListener('loadedmetadata', () => {
      if (pending === null) return;
      video.currentTime = pending;
      pending = null;
    });
    for (const type of ['timeupdate', 'seeking']) {
      video.addEventListener(type, () => {
        if (pending === null) highlight(video.currentTime);
      });
    }
    chapters.hidden = false;
    return video;
  });

  function pauseHidden() {
    videos.forEach(video => {
      if (!video.paused && video.getClientRects().length === 0) video.pause();
    });
  }

  gallery.addEventListener('change', pauseHidden);
  const panel = gallery.closest('.deployment-panel');
  if (panel) new MutationObserver(pauseHidden).observe(panel, {attributes: true, attributeFilter: ['hidden']});
})();
