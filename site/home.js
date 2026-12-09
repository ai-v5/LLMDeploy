(() => {
  const navigation = document.querySelector('[data-deployment-tabs]');
  const tabs = [...navigation.querySelectorAll('a')];
  const panels = tabs.map(tab => document.getElementById(tab.hash.slice(1)));
  const languages = [...document.querySelectorAll('.language-switch a')];
  navigation.setAttribute('role', 'tablist');
  tabs.forEach((tab, index) => {
    tab.removeAttribute('aria-current');
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', panels[index].id);
    panels[index].setAttribute('role', 'tabpanel');
    panels[index].setAttribute('aria-labelledby', tab.id);
    panels[index].tabIndex = 0;
  });

  function activate(index) {
    tabs.forEach((tab, position) => {
      const active = position === index;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      panels[position].hidden = !active;
    });
    languages.forEach(link => {
      const url = new URL(link.href);
      url.hash = index === 0 ? '' : tabs[index].hash;
      link.href = url.href;
    });
  }

  function activateHash() {
    const target = document.getElementById(location.hash.slice(1));
    const index = panels.findIndex(panel => panel === target || panel.contains(target));
    if (index >= 0 || !location.hash) activate(Math.max(0, index));
  }

  navigation.addEventListener('click', event => {
    const index = tabs.indexOf(event.target.closest('a'));
    if (index < 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (location.hash !== tabs[index].hash) history.pushState(null, '', tabs[index].hash);
    activate(index);
  });

  navigation.addEventListener('keydown', event => {
    const index = tabs.indexOf(event.target);
    if (index < 0) return;
    const direction = {ArrowRight: 1, ArrowLeft: -1}[event.key];
    if (direction) {
      tabs[(index + direction + tabs.length) % tabs.length].focus();
    } else if (event.key === 'Home' || event.key === 'End') {
      tabs[event.key === 'Home' ? 0 : tabs.length - 1].focus();
    } else if (event.key === ' ') {
      tabs[index].click();
    } else {
      return;
    }
    event.preventDefault();
  });

  activate(0);
  activateHash();
  window.addEventListener('hashchange', activateHash);
})();
