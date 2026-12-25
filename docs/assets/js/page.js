(() => {
  'use strict';
  const $ = (q, el = document) => el.querySelector(q);
  const all = (q, el = document) => Array.from(el.querySelectorAll(q));
  const on = (query, action) => $(query).addEventListener('click', action);
  const useIcon = (el, name) => $('use', el).setAttribute('href', '#ico-' + name);
  const descriptions = {
    a:'The simulated bar rotates above the green target. In the decoded prediction, the bar takes on a more angular shape.',
    b:'The gray tee starts below and to the right of the target. Its outline changes in the decoded prediction.',
    c:'The square moves toward the target in the simulator. The decoder gives it a cross-shaped outline.',
    d:'The bar ends to the right of the target in the simulator. The decoded object moves toward the lower left.'
  };

  // Keep each player independent while reusing the same labelled source cells.
  function player(root) {
    const find = q => $(q, root);
    const options = all('.conditions button', root);
    const play = find('.start'), slider = find('input'), out = find('.position');
    const zoom = root.closest('dialog');
    if (zoom) {
      const loupe = document.createElement('div');
      loupe.className = 'loupe';
      for (const label of ['Simulator','Decoder','Goal']) {
        const box = document.createElement('div');
        const strong = document.createElement('strong');
        strong.textContent = label;
        const link = document.createElement('a');
        link.target = '_blank';
        link.rel = 'noopener';
        link.title = 'Open original PNG in a new tab';
        link.append(new Image(226,226));
        box.append(strong,link);
        loupe.append(box);
      }
      const frames = document.createElement('div');
      frames.className = 'frame-options';
      frames.setAttribute('role','group');
      frames.setAttribute('aria-label','Choose source frame');
      for (let i=0; i<6; i++) {
        const b = document.createElement('button');
        b.onclick = () => seek(i);
        frames.append(b);
      }
      find('.controls').before(loupe,frames);
    }
    let key, numbers, position = 0, timer;
    function stop() {
      clearInterval(timer);
      timer = null;
      useIcon(play, position === 5 ? 'reset' : 'play');
      play.setAttribute('aria-label', position === 5 ? 'Replay selected frames' : 'Play selected frames');
    }
    function render(i) {
      position = Math.min(Math.max(i, 0), 5);
      const frame = numbers[position];
      const name = 'Frame ' + frame + ' / ' + numbers[5];
      out.textContent = name;
      slider.value = position;
      slider.setAttribute('aria-valuetext', name);
      slider.style.setProperty('--played', (position * 20) + '%');
      find('.previous').disabled = position === 0;
      find('.next').disabled = position === 5;
      all('.source', root).forEach(el => el.classList.toggle('active', +el.dataset.pos === position));
      all('.ticks span', root).forEach((el, n) => el.classList.toggle('active', n === position+1));
      if (zoom) {
        const rows = all('.pair-row', root);
        const cells = [findCell(rows[0],position),findCell(rows[1],position),find('.dest img')];
        all('.loupe img', root).forEach((img,n) => {
          img.src = cells[n].src;
          img.parentElement.href = img.src;
          img.alt = cells[n].alt + ', open original PNG';
        });
        all('.frame-options button',root).forEach((b,n) => {
          b.textContent = numbers[n];
          b.setAttribute('aria-label','Frame '+numbers[n]);
          b.setAttribute('aria-pressed',String(n === position));
        });
      }
      if (position === 5 || !timer) stop();
    }
    function findCell(row, pos) {return all('.source img',row)[pos]}
    function load(id, i=0) {
      stop();
      key = id;
      const current = options.find(el => el.dataset.key === id);
      const {shape, outcome, frames} = current.dataset;
      const condition = current.textContent.trim();
      const what = shape === 'I' ? 'I shape' : shape;
      if (zoom) $('#sample-description').textContent = descriptions[key];
      numbers = frames.split(',').map(Number);
      for (const b of options) b.setAttribute('aria-pressed', b === current ? 'true' : 'false');
      const status = find('.case-status');
      $('strong', status).textContent = what;
      status.lastChild.textContent = ' ' + outcome;
      useIcon(status, outcome === 'Success' ? 'ok' : 'fail');
      all('.pair-row:not(.ticks)', root).forEach((row, j) => {
        all('img',row).forEach((img,n) => {
          const url = 'assets/media/' + key + '-' + (j ? 'd' : 's') + (n === 6 ? 'g' : n) + '.png';
          const desc = n === 6 ? 'Goal' : (j ? 'Decoder' : 'Simulator')+' frame '+numbers[n];
          if (img.getAttribute('src') !== url) img.src = url;
          img.alt = what + ', ' + condition + ' · ' + desc;
        });
      });
      numbers.forEach((n,k) => find('.ticks').children[k+1].textContent = n);
      render(i);
    }
    options.forEach(b => b.addEventListener('click', () => load(b.dataset.key)));
    function seek(i) {stop(); render(i)}
    slider.addEventListener('input', () => seek(+slider.value));
    find('.previous').onclick = () => seek(position-1);
    find('.next').onclick = () => seek(position+1);
    find('.restart').onclick = () => seek(0);
    for (const el of all('.source',root)) el.onclick = () => seek(+el.dataset.pos);
    play.onclick = () => {
      if (timer) return stop();
      if (position === 5) render(0);
      useIcon(play, 'pause');
      play.setAttribute('aria-label','Pause selected frames');
      timer = setInterval(() => render(position+1), 800);
    };
    root.addEventListener('keydown', event => {
      if (event.target === slider || !['ArrowRight','ArrowLeft'].includes(event.key)) return;
      event.preventDefault();
      seek(position + (event.key === 'ArrowRight' ? 1 : -1));
    });
    find('.enlarge').onclick = () => openExample(key, position);
    load('a');
    return {stop, load};
  }
  const film = $('#film'), video = $('video',film), inspect = $('#inspect');
  const original = $('.lead-fig .player');
  const copy = original.cloneNode(true);
  $('#inspect-view').append(copy);
  const main = player(original), expanded = player(copy);
  function openExample(key, pos=0) {
    main.stop();
    expanded.load(key, pos);
    inspect.showModal();
  }
  document.querySelectorAll('.stage').forEach(a => a.addEventListener('click', event => {
    if (!inspect.showModal) return;
    event.preventDefault();
    openExample(a.dataset.scene,0);
  }));
  window.addEventListener('pagehide', () => {main.stop(); expanded.stop(); video.pause()});
  all('dialog').forEach(d => {
    $('.close',d).onclick = () => d.close();
    d.addEventListener('click', e => {
      if (e.target !== d) return;
      const r = d.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) d.close();
    });
  });
  inspect.addEventListener('close', expanded.stop);
  film.addEventListener('close', () => video.pause());
  on('#watch', event => {
    if (!film.showModal) return;
    event.preventDefault();
    main.stop();
    film.showModal();
    if (video.ended) video.currentTime = 0;
    video.play().catch(() => {});
  });
  // The film plays every source frame of each 12 fps rollout without holds.
  const movieCases = all('.lead-fig .conditions button');
  const movieCounts = movieCases.map(b => +b.dataset.count);
  const movieStarts = movieCounts.map((_, i) => movieCounts.slice(0, i).reduce((a, b) => a + b, 0));
  const movieFrames = movieCounts.reduce((a, b) => a + b, 0);
  let previousLabel;
  function timeLabel(t) {
    const index = Math.min(movieFrames - 1, Math.floor(t * 12 + 1e-4));
    if (previousLabel === index) return;
    previousLabel = index;
    let c = 0;
    while (c < movieCases.length - 1 && index >= movieStarts[c] + movieCounts[c]) c++;
    const local = index - movieStarts[c];
    $('#film-readout').textContent = movieCases[c].getAttribute('aria-label') + ' · Frame ' + local;
  }
  function onFrame(_, frame) {
    timeLabel(frame.mediaTime);
    video.requestVideoFrameCallback(onFrame);
  }
  timeLabel(0);
  if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(onFrame);
  else video.addEventListener('timeupdate', () => timeLabel(video.currentTime));
  for (const e of ['seeked','pause','ended']) video.addEventListener(e, () => timeLabel(video.currentTime));
  // The native track loader can deny file:// sidecar reads. Use the same cues offline.
  if ('VTTCue' in window) {
    const captions = video.addTextTrack('captions','English','en');
    for (const [i, text] of ['I shape · Blur · Episode success','Small tee · Light salt-and-pepper noise · Episode success','Square · Heavy salt-and-pepper noise · Episode success','I shape · Low light · Episode failure'].entries()){
      const cue = new VTTCue(movieStarts[i]/12, (movieStarts[i]+movieCounts[i])/12, text);
      cue.line = 0;
      captions.addCue(cue);
    }
    captions.mode = 'hidden';
  }
  video.addEventListener('error', () => {
    $('#film-readout').hidden = true;
    if ($('#movie-failed')) return;
    const msg = document.createElement('p');
    msg.id = 'movie-failed';
    msg.textContent = 'Video unavailable. The transcript and the four frame sequences in the gallery cover all four examples.';
    video.after(msg);
  });

  const filters = all('.filters select');
  const gallery = all('#gallery-items article');
  function filter() {
    let count = 0;
    for (const card of gallery) {
      card.hidden = filters.some(f => f.value && f.value !== card.dataset[f.id.slice(7)]);
      if (!card.hidden) count++;
    }
    $('#match-count').textContent = count ? count + (count === 1 ? ' example' : ' examples') : 'No verified example matches these filters. Clear the filters to see all four tasks.';
  }
  gallery.forEach(card => {
    $('.open-case',card).onclick = () => openExample(card.dataset.case,3);
    $('.sample',card).onclick = () => openExample(card.dataset.case,3);
  });
  filters.forEach(f => f.addEventListener('change', filter));
  on('#clear-filters', () => {filters.forEach(f => f.value = '');filter()});
  filter();

  const input = $('#uncertainty');
  function setWeight() {
    const r = Number(input.value), w = Math.exp(-r*r/2), x = 240 + 50*r, y = 190-162*w;
    $('#ratio').textContent = r.toFixed(2);
    $('#ug-value').textContent = 'Weight ' + w.toFixed(4) + (w >= 0.05 ? ' · Kept' : ' · Filtered');
    input.setAttribute('aria-valuetext', r.toFixed(2) + ', ' + $('#ug-value').textContent);
    $('#ug-dot').setAttribute('cx',x);
    $('#ug-dot').setAttribute('cy',y);
    $('#ug-v').setAttribute('d','M' + x + ' ' + y + 'V190');
  }
  input.addEventListener('input',setWeight);
  setWeight();
  const graph = $('.ug-plot');
  graph.addEventListener('click', e => {
    const point = new DOMPoint(e.clientX,e.clientY).matrixTransform(graph.getScreenCTM().inverse());
    input.value = (point.x-240)/50;
    setWeight();
  });
  const protectedText = $('.kp-note').textContent;
  all('.kp-toggle button').forEach(b => b.onclick = () => {
    const task = b.dataset.layer === 'task';
    all('.kp-toggle button').forEach(el => el.setAttribute('aria-pressed',String(el===b)));
    $('.kp-term').hidden = task;
    $('.kp-note').textContent = task ? 'Without the protection term, the gradient comes entirely from the weighted prediction loss on recent feedback.' : protectedText;
  });

  const toggle = $('#nav-toggle');
  const menu = $('#chapters');
  const links = all('a',menu);
  function openNav(value) {
    toggle.setAttribute('aria-expanded',String(value));
    useIcon(toggle,value ? 'x' : 'menu');
  }
  toggle.onclick = () => openNav(toggle.getAttribute('aria-expanded') !== 'true');
  document.addEventListener('click', e => {
    if (!toggle.contains(e.target)) openNav(false);
  });
  document.addEventListener('keydown', e => {
    if(e.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') {openNav(false);toggle.focus()}
  });
  const anchors = links.map(l => $(l.hash));
  function scrollMark() {
    const active = anchors.reduce((candidate,el,i) => el.getBoundingClientRect().top <= 115 ? i : candidate,0);
    links.forEach((link,i) => {
      if(i === active) link.setAttribute('aria-current','location');
      else link.removeAttribute('aria-current');
    });
  }
  document.documentElement.classList.add('enhanced');
  window.addEventListener('scroll',scrollMark,{passive:true});
  scrollMark();
})();
