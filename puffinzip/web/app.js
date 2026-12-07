/* PuffinZip - the page in the browser.
 *
 * Plain JavaScript, no libraries, nothing loaded from elsewhere.  The page asks the PuffinZip program that
 * served it (see puffinzip/webui.py) what it holds and what it is doing, and draws that.  Everything that
 * comes from outside - file names above all - is put into the page as text, never as HTML.
 */
'use strict';
(function () {
  // The secret that every request to PuffinZip must carry.  It arrives in the link that opens the page (see
  // signIn) and is kept in the browser's storage for this address and port, where the page of another
  // program cannot read it.  It is deliberately not a cookie: the browser would send a cookie to every
  // program on this computer, whatever its port.
  let TOKEN = null;

  // A secret consists of letters, digits, "-" and "_".  Anything else is not one - and some of it could not
  // even be sent, which would look as if PuffinZip had stopped.
  const plausible = (value) => typeof value === 'string' && /^[A-Za-z0-9_-]{20,200}$/.test(value);

  function keptToken() {
    try {
      const kept = localStorage.getItem('pz.token');
      return plausible(kept) ? kept : null;
    } catch (err) { return null; }
  }

  function keepToken(token) {
    try { localStorage.setItem('pz.token', token); } catch (err) { /* private mode: it lasts until the tab is closed */ }
  }

  const KINDS = ['compress', 'unpack', 'compare', 'evolve'];
  const TABS = ['compress', 'unpack', 'compare', 'evolve', 'models', 'files', 'help'];
  const BLOCK = 64 * 1024 * 1024;   // (codec.DEFAULT_BLOCK_SIZE: larger files are worked on in parallel)

  // ---------------------------------------------------------------- small tools

  const $ = (id) => document.getElementById(id);

  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    setAll(el, attrs);
    return add(el, kids);
  }

  function svg(tag, attrs, ...kids) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    setAll(el, attrs);
    return add(el, kids);
  }

  function setAll(el, attrs) {
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === false || value === null || value === undefined) continue;
      if (key === 'text') el.textContent = value;
      else if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
      else el.setAttribute(key, value === true ? '' : value);
    }
  }

  function add(el, kids) {
    for (const kid of kids.flat(3)) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }

  const CONTROLS = 'a[href], button, input, select, textarea, [tabindex]';

  /** What tells a control apart from the others in its part of the page: its key, or its kind and label. */
  const nameOf = (node) => node.dataset.k || node.tagName + '|' + (node.getAttribute('aria-label') || node.textContent);

  /** For a control of a list - its key is "what it does:which item", like "remove:<id of a file>" - what it does. */
  const jobOfKey = (node) => { const k = node.dataset.k || ''; return k.indexOf(':') > 0 ? k.slice(0, k.indexOf(':') + 1) : null; };

  /**
   * Rebuild the content of `el` only when the data it shows has changed.  If the keyboard was on a control
   * in there, it is put on the control that takes its place: the page rebuilds parts of itself whenever new
   * numbers arrive, and that must not throw somebody who works with the keyboard back to the top.
   *
   * In a list the keyboard stays with its item, wherever the item is now: a list changes when something is
   * added elsewhere, and "Delete" must not come to rest on another item's button.  Only when the item is gone
   * does the keyboard go to the item that took its place (or, when the list is empty, to the tab).
   */
  function put(el, data, build) {
    const key = JSON.stringify(data === undefined ? null : data);
    if (el._key === key) return;
    el._key = key;
    const made = build();
    const held = document.activeElement && document.activeElement !== el && el.contains(document.activeElement)
      ? document.activeElement : null;
    const name = held ? nameOf(held) : null;
    const job = held ? jobOfKey(held) : null;
    const alike = (node) => (job ? jobOfKey(node) === job : nameOf(node) === name);
    let nth = 0;
    if (held) {
      for (const node of el.querySelectorAll(CONTROLS)) {
        if (node === held) break;
        if (alike(node)) nth += 1;
      }
    }
    el.replaceChildren(...[].concat(made === null || made === undefined || made === false ? [] : made).flat(3)
      .filter((x) => x !== null && x !== undefined && x !== false));
    if (held) {
      const all = [...el.querySelectorAll(CONTROLS)];
      const same = job ? all.filter((node) => nameOf(node) === name) : [];
      const others = all.filter(alike);
      const panel = el.closest('[role="tabpanel"]');
      const next = same[0] || others[Math.min(nth, others.length - 1)] ||
        (job && panel ? document.getElementById(panel.getAttribute('aria-labelledby')) : null);
      if (next) next.focus({ preventScroll: true });
    }
  }

  const num = (n) => Math.round(n).toLocaleString('en-US');

  /** The exact number under a rounded size - nothing where the size is printed exactly already. */
  const exactly = (n) => (n < 1024 ? '' : num(n) + ' bytes');

  function bytes(n) {
    if (n < 1024) return num(n) + (n === 1 ? ' byte' : ' bytes');
    let v = n;
    for (const unit of ['KB', 'MB', 'GB', 'TB']) {
      v /= 1024;
      if (v < 1024 || unit === 'TB') return (v < 10 ? v.toFixed(2) : v < 100 ? v.toFixed(1) : v.toFixed(0)) + ' ' + unit;
    }
    return '';
  }

  const pct = (v, digits) => v.toFixed(digits === undefined ? 1 : digits) + ' %';

  function secs(s) {
    if (s < 0.05) return 'under 0.1 s';
    if (s < 9.95) return s.toFixed(1) + ' s';
    // round first, split afterwards - the other way round gives "3 min 60 s"
    const whole = Math.round(s);
    if (whole < 90) return whole + ' s';
    if (whole < 3600) return Math.floor(whole / 60) + ' min ' + String(whole % 60).padStart(2, '0') + ' s';
    const minutes = Math.round(s / 60);
    return Math.floor(minutes / 60) + ' h ' + String(minutes % 60).padStart(2, '0') + ' min';
  }

  function about(s) {
    if (s < 50) return Math.max(5, Math.round(s / 5) * 5) + ' seconds';
    if (s < 100) return 'a minute';
    if (s < 3600) return Math.round(s / 60) + ' minutes';
    const hours = s / 3600;
    return (hours < 10 ? hours.toFixed(1) : Math.round(hours)) + ' hours';
  }

  function clock(s) {
    s = Math.max(0, Math.round(s));
    const hh = Math.floor(s / 3600);
    const mm = Math.floor((s % 3600) / 60);
    const ss = String(s % 60).padStart(2, '0');
    return hh ? hh + ':' + String(mm).padStart(2, '0') + ':' + ss : mm + ':' + ss;
  }

  const active = (job) => !!job && (job.state === 'queued' || job.state === 'running');

  /** "a, b and c" - or "a, b and 3 more" when there are more than `most`. */
  function listOf(names, most) {
    if (most && names.length > most) return names.slice(0, most).join(', ') + ' and ' + (names.length - most) + ' more';
    return names.length > 1 ? names.slice(0, -1).join(', ') + ' and ' + names[names.length - 1] : names.join('');
  }

  // ---------------------------------------------------------------- talking to PuffinZip

  async function api(method, path, body, raw) {
    const used = TOKEN;
    try {
      return await call(method, path, body, raw, used);
    } catch (err) {
      // Refused: PuffinZip may have been started again, and another tab opened its new link since then.
      // Then the secret that tab kept is the one to use.  (A refused request has changed nothing.)
      const kept = keptToken();
      if (err.status !== 401 || !kept || kept === used) throw err;
      TOKEN = kept;
      return call(method, path, body, raw, kept);
    }
  }

  async function call(method, path, body, raw, token) {
    const headers = {};
    if (token) headers['X-PuffinZip-Token'] = token;
    if (body !== undefined && !raw) headers['Content-Type'] = 'application/json';
    let resp;
    try {
      resp = await fetch(path, {
        method, headers, cache: 'no-store', credentials: 'omit',
        body: body === undefined ? undefined : raw ? body : JSON.stringify(body),
      });
    } catch (err) {
      const lost = new Error('The page cannot reach PuffinZip.');
      lost.lost = true;
      throw lost;
    }
    let data = null;
    try { data = await resp.json(); } catch (err) { /* no JSON: handled below */ }
    if (!resp.ok) {
      const failed = new Error((data && data.error) || 'The request failed (' + resp.status + ').');
      failed.status = resp.status;
      throw failed;
    }
    return data;
  }

  function sendFile(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/files?name=' + encodeURIComponent(file.name));
      if (TOKEN) xhr.setRequestHeader('X-PuffinZip-Token', TOKEN);
      xhr.responseType = 'json';
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
      xhr.onload = () => {
        if (xhr.status === 201 && xhr.response) resolve(xhr.response);
        else reject(new Error((xhr.response && xhr.response.error) || file.name + ' could not be read (' + xhr.status + ').'));
      };
      xhr.onerror = () => reject(new Error(file.name + ' could not be sent: either PuffinZip is not running any more, ' +
        'or the file cannot be read (a folder cannot be given to this page: choose the files inside it, or pack ' +
        'the folder into one file first).'));
      xhr.send(file);
    });
  }

  // ---------------------------------------------------------------- what the page remembers

  function recall(key, fallback) {
    try {
      const value = JSON.parse(localStorage.getItem(key));
      return value === null || value === undefined ? fallback : value;
    } catch (err) { return fallback; }
  }

  function remember() {
    try {
      localStorage.setItem('pz.sel', JSON.stringify(S.sel));
      localStorage.setItem('pz.current', JSON.stringify(S.current));
      localStorage.setItem('pz.archivers', JSON.stringify(S.archivers));
    } catch (err) { /* private mode: nothing is remembered, nothing breaks */ }
  }

  const S = {
    state: null,                     // what PuffinZip reported last
    details: {},                     // job id -> the job with its results
    sel: Object.assign({ compress: null, unpack: null, compare: [], evolve: [] }, recall('pz.sel', {})),
    current: Object.assign({ compress: null, unpack: null, compare: null, evolve: null }, recall('pz.current', {})),
    archivers: recall('pz.archivers', []),   // the archive programs ticked on the Compare tab (their keys)
    sending: { compress: [], unpack: [], compare: [], evolve: [] },
    table: {},                       // figure id -> shown as a table?
    tab: 'compress',
    modelShown: null,                // details of a model, on the Models tab
    trouble: null,                   // 'lost', 'locked' or 'quit'
  };
  if (!Array.isArray(S.sel.compare)) S.sel.compare = [];
  if (!Array.isArray(S.sel.evolve)) S.sel.evolve = [];
  if (!Array.isArray(S.archivers)) S.archivers = [];

  const fileById = (id) => (S.state && id ? S.state.files.find((f) => f.id === id) : null) || null;
  const filesOf = (ids) => ids.map(fileById).filter(Boolean);

  // ---------------------------------------------------------------- messages

  function say(message, kind, sticky) {
    // While the page is cut off from PuffinZip, the message that says so stays: nothing else can work then,
    // and whatever fails is a consequence of it.
    if (!sticky && S.trouble) return;
    const el = $('banner');
    el.className = 'banner' + (kind === 'info' ? ' info' : '');
    el.replaceChildren(h('div', { class: 'grow', text: message }));
    // a message about the state of the page stays until that state ends; any other can be closed
    if (!sticky) el.append(h('button', { class: 'btn quiet small x', type: 'button', 'aria-label': 'Close this message', text: '✕', onclick: unsay }));
    el.hidden = false;
    el._sticky = !!sticky;
  }

  function unsay() { $('banner').hidden = true; }

  function trouble(kind) {
    if (S.trouble === kind) return;
    S.trouble = kind;
    // without the secret there is nothing to show and nothing that could work: only the message stays
    document.body.classList.toggle('locked', kind === 'locked');
    if (!kind) { if ($('banner')._sticky) unsay(); return; }
    const text = {
      lost: 'The page cannot reach PuffinZip - was it stopped? Start it again with "puffinzip web" in the terminal and open the link that it prints.',
      locked: 'This page is not connected to PuffinZip. Open the link that PuffinZip printed in the terminal when it was started - ' +
        'the complete link, with everything after the question mark. (The link is new at every start, so a page or a bookmark from an earlier start stops working.)',
      quit: 'PuffinZip has been stopped. You can close this tab. To use it again, run "puffinzip web" in the terminal.',
    }[kind];
    say(text, kind === 'quit' ? 'info' : 'error', true);
    if (kind === 'locked') {
      const pill = $('engine');
      pill.textContent = 'not connected';
      pill.className = 'pill broken';
      pill.title = '';
    }
  }

  async function attempt(action) {
    try { return await action(); } catch (err) {
      if (err.lost) trouble('lost'); else if (err.status === 401) trouble('locked'); else say(err.message);
      return undefined;
    }
  }

  /**
   * Find the secret: in the link that opened the page, or kept from an earlier visit.  A secret is only
   * adopted (and kept) once PuffinZip has accepted it, so a link with a wrong one does no harm.
   */
  async function signIn() {
    const given = new URLSearchParams(location.search);
    // take the secret out of the address bar and the history at once
    if (location.search) history.replaceState(null, '', location.pathname + location.hash);
    const candidates = [];
    if (given.get('key')) {
      // PuffinZip started the browser itself, with a key that works once: exchange it for the secret
      try {
        candidates.push((await call('POST', '/api/session', { key: given.get('key') }, false, null)).token);
      } catch (err) { /* used already, or too old: a secret from before may still be good */ }
    }
    candidates.push(given.get('token'), keptToken());
    for (const candidate of candidates.filter(plausible)) {
      try {
        await call('GET', '/api/state', undefined, false, candidate);
      } catch (err) {
        if (err.status === 401) continue;            // not the secret of this run
        TOKEN = candidate;                           // PuffinZip cannot be reached: refresh() says so and tries again
        return;
      }
      TOKEN = candidate;
      keepToken(candidate);
      return;
    }
  }

  // Another tab opened a newer link: this one can go on with the secret that tab has kept.
  addEventListener('storage', (event) => {
    if (event.key === 'pz.token' && plausible(event.newValue) && S.trouble === 'locked') {
      TOKEN = event.newValue;
      refresh();
    }
  });

  // ---------------------------------------------------------------- keeping up to date

  let timer = null;
  let refreshing = false;
  let again = false;

  /** Fetch the jobs that are shown; true if one of them finished since the state was read. */
  async function fetchDetails() {
    const state = S.state;
    const wanted = [...new Set(KINDS.map((k) => S.current[k]).filter(Boolean))];
    await Promise.all(wanted.map(async (id) => {
      const brief = state.jobs.find((j) => j.id === id);
      const have = S.details[id];
      if (!have || active(brief) || active(have) || have.state !== brief.state) {
        S.details[id] = await api('GET', '/api/jobs/' + id);
      }
    }));
    return wanted.some((id) => {
      const brief = state.jobs.find((j) => j.id === id);
      return !!brief && !!S.details[id] && brief.state !== S.details[id].state;
    });
  }

  async function refresh() {
    if (refreshing) { again = true; return; }
    refreshing = true;
    clearTimeout(timer);
    try {
      S.state = await api('GET', '/api/state');
      if (S.trouble !== 'quit') trouble(null);
      settle();
      if (await fetchDetails()) {
        // a job finished between the two requests: its result names files the older state does not list yet
        S.state = await api('GET', '/api/state');
        settle();
        await fetchDetails();
      }
      render();
    } catch (err) {
      if (S.trouble !== 'quit') trouble(err.status === 401 ? 'locked' : err.lost ? 'lost' : null);
      if (!err.lost && err.status !== 401 && err.status !== 404) say(err.message);
    }
    refreshing = false;
    if (S.trouble === 'quit' || S.trouble === 'locked') return;      // nothing more can come (see 'storage' above)
    if (again) { again = false; refresh(); return; }
    const busy = S.state && (S.state.jobs.some(active) || !S.state.engine.ready);
    timer = setTimeout(refresh, S.trouble ? 3000 : busy ? 600 : 4000);
  }

  /** Bring what the page remembers in line with what PuffinZip holds. */
  function settle() {
    const state = S.state;
    const have = new Set(state.files.map((f) => f.id));
    for (const kind of ['compress', 'unpack']) if (S.sel[kind] && !have.has(S.sel[kind])) S.sel[kind] = null;
    for (const kind of ['compare', 'evolve']) S.sel[kind] = S.sel[kind].filter((id) => have.has(id));
    for (const kind of KINDS) {
      const mine = state.jobs.filter((j) => j.kind === kind);
      if (!S.current[kind] || !mine.some((j) => j.id === S.current[kind])) {
        S.current[kind] = mine.length ? mine[mine.length - 1].id : null;
      }
    }
    for (const id of Object.keys(S.details)) if (!state.jobs.some((j) => j.id === id)) delete S.details[id];
    remember();
  }

  const jobOf = (kind) => (S.current[kind] && S.details[S.current[kind]]) || null;

  async function startJob(kind, body) {
    const job = await attempt(() => api('POST', '/api/jobs', Object.assign({ kind }, body)));
    if (!job) return;
    S.current[kind] = job.id;
    S.details[job.id] = job;
    remember();
    render();
    refresh();
  }

  async function stopJob(job) {
    await attempt(() => api('POST', '/api/jobs/' + job.id + '/cancel'));
    refresh();
  }

  // ---------------------------------------------------------------- a key that is held down
  //
  // A key that is held down repeats.  On a button that would press it again and again - and where a button
  // removes its row and the keyboard moves on to the next row's button, holding Enter a moment too long would
  // empty the list.  So a repeated Enter or Space presses nothing, and a question that Enter would answer
  // ("Delete the model?") is asked only when the key that pressed the button has been let go.
  const PRESSED = 'button, a[href], summary, [role="button"]';
  let keyDown = false;                 // Enter or Space is down, as far as the page can tell
  let keySeen = 0;
  const letGo = [];
  function keyUp() {
    keyDown = false;
    for (const go of letGo.splice(0)) go();
  }
  addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    keyDown = true;
    keySeen = Date.now();
    if (e.repeat && e.target instanceof Element && e.target.closest(PRESSED)) {
      e.preventDefault();
      e.stopPropagation();
    }
  }, true);
  addEventListener('keyup', (e) => { if (e.key === 'Enter' || e.key === ' ') keyUp(); }, true);
  addEventListener('blur', keyUp);

  /** Wait until the key that pressed a button has been let go.  `event` is the click: one made with the mouse
   *  waits for nothing. */
  function keyReleased(event) {
    if (!keyDown || (event && event.detail > 0)) return Promise.resolve();
    return new Promise((go) => {
      letGo.push(go);
      const watch = setInterval(() => {            // (a key-up that never reached the page must not block for good:
        if (!keyDown) clearInterval(watch);        //  a key that is really down keeps repeating)
        else if (Date.now() - keySeen > 2000) { clearInterval(watch); keyUp(); }
      }, 250);
    });
  }

  // ---------------------------------------------------------------- choosing files

  function setupDrop(el) {
    const kind = el.dataset.kind;
    const many = !!el.dataset.multiple;
    const input = h('input', { type: 'file', hidden: true, multiple: many, tabindex: '-1' });
    el.after(input);
    el.addEventListener('click', () => input.click());
    el.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
    input.addEventListener('change', () => { take(kind, many, [...input.files]); input.value = ''; });
    el.addEventListener('dragenter', (e) => { e.preventDefault(); el.classList.add('over'); });
    el.addEventListener('dragover', (e) => { e.preventDefault(); el.classList.add('over'); });
    el.addEventListener('dragleave', () => el.classList.remove('over'));
    el.addEventListener('drop', (e) => {
      e.preventDefault();
      el.classList.remove('over');
      const files = [];
      let folders = 0;
      const items = e.dataTransfer.items ? [...e.dataTransfer.items] : [];
      if (items.length) {
        for (const item of items) {
          if (item.kind !== 'file') continue;
          const entry = item.webkitGetAsEntry ? item.webkitGetAsEntry() : null;
          if (entry && entry.isDirectory) { folders += 1; continue; }
          const file = item.getAsFile();
          if (file) files.push(file);
        }
      } else {
        files.push(...e.dataTransfer.files);
      }
      if (folders) say('A folder cannot be given to this page: choose the files inside it, or pack the folder into one file first (for example with tar).');
      take(kind, many, files);
    });
  }

  async function take(kind, many, files) {
    if (!files.length || !S.state) return;
    if (!many && files.length > 1) {
      say('This works on one file at a time - taking the first one, ' + files[0].name + '.', 'info');
      files = files.slice(0, 1);
    }
    const limit = S.state.limits.max_upload;
    const most = kind === 'compare' ? S.state.limits.max_compare_files : S.state.limits.max_evolve_files;
    for (const file of files) {
      if (many && S.sel[kind].length + S.sending[kind].length >= most) {
        say('At most ' + most + ' files can be used at once here.');
        break;
      }
      if (file.size > limit) {
        say(file.name + ' is ' + bytes(file.size) + ', more than this page accepts (' + bytes(limit) +
          '). The limit can be raised: start PuffinZip with --max-upload-mb.');
        continue;
      }
      const pending = { name: file.name, size: file.size, fraction: 0 };
      S.sending[kind].push(pending);
      render();
      try {
        const entry = await sendFile(file, (f) => { pending.fraction = f; render(); });
        S.state.files.push(Object.assign({ busy: false }, entry));
        if (many) {
          S.sel[kind].push(entry.id);
        } else {
          const before = S.sel[kind];
          S.sel[kind] = entry.id;
          discard(before);
        }
      } catch (err) {
        say(err.message);
      }
      S.sending[kind].splice(S.sending[kind].indexOf(pending), 1);
      remember();
      render();
    }
    refresh();
  }

  /** Remove a file that was given to the page, unless something still uses it. */
  function discard(id) {
    const file = fileById(id);
    if (!file || file.kind !== 'upload' || file.busy) return;
    if (S.sel.compress === id || S.sel.unpack === id || S.sel.compare.includes(id) || S.sel.evolve.includes(id)) return;
    api('DELETE', '/api/files/' + id).then(refresh, () => {});
  }

  function unselect(kind, id) {
    if (Array.isArray(S.sel[kind])) S.sel[kind] = S.sel[kind].filter((x) => x !== id);
    else S.sel[kind] = null;
    discard(id);
    remember();
    render();
  }

  function fileRow(file, extra, onRemove) {
    return h('div', { class: 'file-row' },
      h('div', { class: 'grow' },
        h('span', { class: 'name', title: file.name, text: file.name }),
        h('span', { class: 'meta', text: bytes(file.size) + (extra ? ' · ' + extra : '') })),
      onRemove && h('button', {
        class: 'btn quiet small', type: 'button', 'data-k': 'unselect:' + file.id, 'aria-label': 'Remove ' + file.name,
        title: 'Remove', text: '✕', onclick: onRemove,
      }));
  }

  function sendingRows(kind) {
    return S.sending[kind].map((p) => h('div', { class: 'file-row sending' },
      h('div', { class: 'grow' },
        h('span', { class: 'name', text: p.name }),
        h('span', { class: 'meta', text: 'reading… ' + Math.round(100 * p.fraction) + ' %' }))));
  }

  function chosen(el, kind, describe) {
    const ids = Array.isArray(S.sel[kind]) ? S.sel[kind] : S.sel[kind] ? [S.sel[kind]] : [];
    const files = filesOf(ids);
    put(el, [files, S.sending[kind]], () => [
      ...files.map((f) => fileRow(f, describe ? describe(f) : '', f.busy ? null : () => unselect(kind, f.id))),
      ...sendingRows(kind),
    ]);
    return files;
  }

  // ---------------------------------------------------------------- progress of a job

  function progress(el, job, stopLabel, stoppedText) {
    if (!active(job)) {
      el._job = null;
      put(el, job ? [job.id, job.state, job.error, stoppedText] : null, () => {
        if (job && job.state === 'error') {
          return h('div', { class: 'problem', role: 'alert' }, h('strong', { text: 'That did not work. ' }), job.error || '');
        }
        if (job && job.state === 'cancelled') return h('div', { class: 'empty', text: stoppedText || 'Stopped.' });
        return null;
      });
      return;
    }
    if (el._job !== job.id) {
      el._job = job.id;
      el._key = null;
      const stop = h('button', { class: 'btn small', type: 'button', text: stopLabel || 'Stop' });
      stop.addEventListener('click', () => { stop.disabled = true; stopJob(job); });
      el.replaceChildren(h('div', { class: 'progress' },
        h('div', { class: 'line' }, h('span', { class: 'stage' }), h('span', { class: 'numbers' })),
        h('div', { class: 'meter', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100' }, h('div', { class: 'fill' })),
        stop));
    }
    const stage = el.querySelector('.stage');
    const numbers = el.querySelector('.numbers');
    const meter = el.querySelector('.meter');
    const fill = el.querySelector('.fill');
    const stop = el.querySelector('button');
    stop.textContent = stopLabel || 'Stop';
    if (job.state === 'queued') {
      stage.textContent = 'Waiting for the job before it to finish';
      numbers.textContent = '';
      meter.classList.add('unknown');
      meter.removeAttribute('aria-valuenow');
      fill.style.removeProperty('width');
      return;
    }
    const share = job.overall !== null && job.overall !== undefined ? job.overall : job.fraction;
    stage.textContent = (job.steps > 1 ? 'Step ' + Math.min(job.step, job.steps) + ' of ' + job.steps + ': ' : '') +
      (job.stopping ? 'Stopping…' : job.stage || 'Starting…');
    const parts = [];
    if (share !== null && share !== undefined) parts.push(Math.floor(100 * share) + ' %');
    if (job.eta !== null && job.eta !== undefined && !job.stopping) parts.push(job.eta < 1 ? 'almost done' : 'about ' + secs(job.eta) + ' left');
    else parts.push(secs(job.elapsed) + ' so far');
    numbers.textContent = parts.join(' · ');
    if (share === null || share === undefined) {
      meter.classList.add('unknown');
      meter.removeAttribute('aria-valuenow');
      fill.style.removeProperty('width');
    } else {
      meter.classList.remove('unknown');
      meter.setAttribute('aria-valuenow', String(Math.floor(100 * share)));
      fill.style.width = (100 * share).toFixed(1) + '%';
    }
    stop.disabled = !!job.stopping;
  }

  // ---------------------------------------------------------------- figures

  const tip = $('tip');

  function showTip(x, y, parts) {
    tip.replaceChildren(
      h('div', { class: 'tip-value', text: parts.value }),
      h('div', { class: 'tip-name' }, h('span', { class: 'tip-key' + (parts.accent ? ' accent' : '') }), parts.name),
      parts.more && h('div', { class: 'tip-more', text: parts.more }));
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    let left = x + 14;
    let top = y + 14;
    if (left + box.width > innerWidth - 8) left = Math.max(8, x - box.width - 14);
    if (top + box.height > innerHeight - 8) top = Math.max(8, y - box.height - 14);
    tip.style.left = left + 'px';
    tip.style.top = top + 'px';
  }

  function hideTip() { tip.hidden = true; }

  function withTip(el, parts) {
    el.addEventListener('pointermove', (e) => showTip(e.clientX, e.clientY, parts));
    el.addEventListener('pointerleave', hideTip);
    el.addEventListener('focus', () => { const r = el.getBoundingClientRect(); showTip(r.left + r.width / 2, r.bottom - 8, parts); });
    el.addEventListener('blur', hideTip);
  }

  function statusLine(kind, text) {
    const icon = kind === 'good'
      ? svg('svg', { class: 'icon', viewBox: '0 0 20 20', 'aria-hidden': 'true' },
        svg('circle', { cx: 10, cy: 10, r: 9, fill: 'currentColor' }),
        svg('path', { d: 'M5.8 10.4l2.8 2.8 5.6-6', fill: 'none', stroke: '#fff', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }))
      : svg('svg', { class: 'icon', viewBox: '0 0 20 20', 'aria-hidden': 'true' },
        svg('path', { d: 'M10 1.8l8.6 15.4H1.4z', fill: 'currentColor' }),
        svg('path', { d: 'M10 7.4v4.6M10 14.4v.4', fill: 'none', stroke: '#0b0b0b', 'stroke-width': 1.8, 'stroke-linecap': 'round' }));
    return h('div', { class: 'status ' + kind }, icon, h('div', { text }));
  }

  function tile(label, value, sub, hero) {
    return h('div', { class: 'tile' + (hero ? ' hero' : '') },
      hero ? [h('div', { class: 'value', text: value }), h('div', {}, h('div', { class: 'label', text: label }), sub && h('div', { class: 'sub', text: sub }))]
        : [h('div', { class: 'label', text: label }), h('div', { class: 'value', text: value }), sub && h('div', { class: 'sub', text: sub })]);
  }

  /** A figure with a title, a "table" switch, and the chart or its table twin. */
  function figure(id, title, sub, chart, table, caption) {
    const asTable = !!S.table[id];
    const toggle = h('button', {
      class: 'btn small', type: 'button', 'data-k': 'toggle-' + id, 'aria-pressed': String(asTable),
      text: asTable ? 'Show the chart' : 'Show as a table',
      onclick: () => { S.table[id] = !asTable; render(true); },
    });
    return h('figure', {},
      h('div', { class: 'fig-head' },
        h('div', {}, h('div', { class: 'fig-title', text: title }), sub && h('div', { class: 'fig-sub', text: sub })),
        toggle),
      asTable ? h('div', { class: 'table-wrap' }, table()) : chart(),
      caption && h('figcaption', { text: caption }));
  }

  /**
   * Sizes side by side: one bar per compressor, the smallest first, PuffinZip in the accent color and the
   * others in gray.  `rows`: [{name, size, seconds, accent}]; `original` is the size before compression.
   */
  function sizeBars(rows, original) {
    const sorted = rows.slice().sort((a, b) => a.size - b.size || (b.accent ? 1 : 0) - (a.accent ? 1 : 0));
    const most = Math.max(1, ...sorted.map((r) => r.size));
    return h('div', { class: 'bars', role: 'list' }, sorted.map((r) => {
      const fill = h('div', { class: 'bar-fill' });
      fill.style.setProperty('--f', (r.size / most).toFixed(4));
      const row = h('div', { class: 'bar-row' + (r.accent ? ' accent' : ''), tabindex: '0', role: 'listitem',
        'aria-label': r.name + ': ' + num(r.size) + ' bytes' },
      h('div', { class: 'bar-name', text: r.name }),
      h('div', { class: 'bar-track' }, fill, h('span', { class: 'bar-value', text: bytes(r.size) })));
      withTip(row, {
        value: num(r.size) + ' bytes', name: r.name, accent: r.accent,
        more: (original ? pct(100 * r.size / original, 2) + ' of the original' : '') +
          (typeof r.unpack === 'number' ? ' · compressed in ' + secs(r.seconds) + ', unpacked in ' + secs(r.unpack)
            : r.seconds !== undefined ? ' · took ' + secs(r.seconds) : ''),
      });
      return row;
    }));
  }

  function sizeTable(rows, original) {
    const sorted = rows.slice().sort((a, b) => a.size - b.size);
    const unpacking = rows.some((r) => typeof r.unpack === 'number');
    return h('table', {},
      h('thead', {}, h('tr', {}, h('th', { text: 'Compressor' }), h('th', { class: 'num', text: 'Size in bytes' }),
        h('th', { class: 'num', text: 'Of the original' }), h('th', { class: 'num', text: unpacking ? 'Compressing' : 'Time' }),
        unpacking && h('th', { class: 'num', text: 'Unpacking' }))),
      h('tbody', {}, sorted.map((r) => {
        const cls = r.accent ? ' ours' : '';
        return h('tr', {},
          h('td', { class: cls.trim() }, r.accent ? h('strong', { text: r.name }) : r.name),
          h('td', { class: 'num' + cls, text: num(r.size) }),
          h('td', { class: 'num' + cls, text: original ? pct(100 * r.size / original, 2) : '–' }),
          h('td', { class: 'num' + cls, text: r.seconds !== undefined ? secs(r.seconds) : '–' }),
          unpacking && h('td', { class: 'num' + cls, text: typeof r.unpack === 'number' ? secs(r.unpack) : '–' }));
      })));
  }

  /** Seconds on a logarithmic axis, one mark for each power of ten: "1 ms", "10 ms", "0.1 s", "1 s", "10 s", ... */
  const decade = (v) => (v < 0.09 ? Math.round(v * 1000) + ' ms' : v < 1 ? v.toFixed(1) + ' s' : num(v) + ' s');

  /** How fast: the bytes of the original handled per second ("2.5 MB/s"). */
  const rate = (n, s) => (s > 0 ? bytes(n / s) + '/s' : '–');

  /** A time that may be a small fraction of a second: "0.4 ms", "35 ms", "1.2 s". */
  const brief = (s) => (s >= 0.1 ? secs(s) : s >= 0.01 ? Math.round(s * 1000) + ' ms' : (s * 1000).toFixed(1) + ' ms');

  /**
   * Size against time, one dot per compressor: further left is faster, lower is smaller.  `rows`
   * [{name, size, seconds, unpack, accent}]; `which` is 'seconds' (compressing) or 'unpack' (unpacking).  The
   * time axis is logarithmic - each mark is ten times the one before - because the compressors differ a
   * thousandfold in speed.  Names stand beside the dots where there is room; every dot has its numbers on
   * hover, and the arrow keys step through them from the fastest to the slowest.
   */
  function speedPlot(rows, original, which) {
    const shown = rows.filter((r) => typeof r[which] === 'number')
      .map((r) => Object.assign({}, r, { t: Math.max(0.001, r[which]) }))
      .sort((a, b) => a.t - b.t || (a.accent ? 1 : 0) - (b.accent ? 1 : 0));
    const box = h('div', { class: 'plot', tabindex: '0', role: 'img' });
    const doing = which === 'unpack' ? 'unpack' : 'compress';
    let placed = [];
    let at = -1;
    let ring = null;
    const mark = (i) => {
      at = i;
      if (!ring) return;
      if (i < 0 || !placed[i]) { ring.setAttribute('visibility', 'hidden'); hideTip(); return; }
      const p = shown[i];
      ring.setAttribute('cx', placed[i].x);
      ring.setAttribute('cy', placed[i].y);
      ring.setAttribute('visibility', 'visible');
      const r = box.getBoundingClientRect();
      showTip(r.left + placed[i].x, r.top + placed[i].y, {
        value: pct(100 * p.size / original, 2) + ' of the original', name: p.name, accent: p.accent,
        more: num(p.size) + ' bytes · ' + doing + 'ed in ' + brief(p[which]) + ' (' + rate(original, p[which]) + ')',
      });
    };
    const draw = () => {
      if (!box.isConnected || !shown.length) return;
      mark(-1);
      const W = Math.max(320, box.clientWidth || 640);
      const H = 250;
      const values = shown.map((p) => 100 * p.size / original);
      let lo = Math.min(...values);
      let hi = Math.max(...values);
      if (hi - lo < 0.5) { hi += 0.25; lo = Math.max(0, lo - 0.25); }
      const step = niceStep(hi - lo, 4, false);
      lo = Math.max(0, Math.floor(lo / step + 1e-9) * step);
      hi = Math.ceil(hi / step - 1e-9) * step;
      let digits = 0;
      while (digits < 3 && Math.abs(step * Math.pow(10, digits) - Math.round(step * Math.pow(10, digits))) > 1e-9) digits += 1;
      const label = (v) => v.toFixed(digits) + ' %';
      const ticks = [];
      for (let i = 0; i <= Math.round((hi - lo) / step); i += 1) ticks.push(lo + i * step);
      const d0 = Math.floor(Math.log10(shown[0].t) + 1e-9);
      const d1 = Math.max(d0 + 1, Math.ceil(Math.log10(shown[shown.length - 1].t) - 1e-9));
      const m = { left: 14 + 7.2 * Math.max(...ticks.map((v) => label(v).length)), right: 16, top: 12, bottom: 44 };
      const pw = W - m.left - m.right;
      const ph = H - m.top - m.bottom;
      const X = (t) => m.left + pw * ((Math.log10(t) - d0) / (d1 - d0));
      const Y = (v) => m.top + ph * (1 - (v - lo) / (hi - lo));
      const g = svg('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H, 'aria-hidden': 'true' });
      for (const v of ticks) {
        g.append(svg('line', { class: v === lo ? 'axis' : 'grid', x1: m.left, x2: m.left + pw, y1: Y(v), y2: Y(v) }),
          svg('text', { class: 'tick', x: m.left - 8, y: Y(v) + 4, 'text-anchor': 'end', text: label(v) }));
      }
      for (let d = d0; d <= d1; d += 1) {
        const x = X(Math.pow(10, d));
        g.append(svg('line', { class: d === d0 ? 'axis' : 'grid', x1: x, x2: x, y1: m.top, y2: m.top + ph }),
          svg('text', { class: 'tick', x, y: m.top + ph + 18, 'text-anchor': d === d0 ? 'start' : d === d1 ? 'end' : 'middle',
            text: decade(Math.pow(10, d)) }));
      }
      g.append(svg('text', { class: 'tick', x: m.left + pw, y: H - 4, 'text-anchor': 'end',
        text: 'time to ' + doing + ' – each mark ten times the one before →' }));
      placed = shown.map((p) => ({ x: X(p.t), y: Y(100 * p.size / original), r: p.accent ? 6 : 5 }));
      // names beside the dots, PuffinZip's first, where they overlap neither a dot nor another name
      const taken = placed.map((q) => ({ x0: q.x - q.r, x1: q.x + q.r, y0: q.y - q.r, y1: q.y + q.r }));
      const free = (b) => b.x0 >= m.left + 2 && b.x1 <= W && b.y0 >= 0 && b.y1 <= m.top + ph + 2 &&
        !taken.some((o) => b.x0 < o.x1 && o.x0 < b.x1 && b.y0 < o.y1 && o.y0 < b.y1);
      const names = [];
      const order = shown.map((p, i) => i).sort((a, b) => (shown[b].accent ? 1 : 0) - (shown[a].accent ? 1 : 0));
      for (const i of order) {
        const q = placed[i];
        const w = shown[i].name.length * (shown[i].accent ? 7.6 : 6.6);
        for (const [x, y, anchor] of [[q.x + q.r + 5, q.y + 4, 'start'], [q.x - q.r - 5, q.y + 4, 'end'],
          [q.x, q.y - q.r - 5, 'middle'], [q.x, q.y + q.r + 14, 'middle']]) {
          const x0 = anchor === 'start' ? x : anchor === 'end' ? x - w : x - w / 2;
          const b = { x0, x1: x0 + w, y0: y - 11, y1: y + 3 };
          if (!free(b)) continue;
          taken.push(b);
          names.push(svg('text', { class: 'dot-label' + (shown[i].accent ? ' ours' : ''), x, y, 'text-anchor': anchor, text: shown[i].name }));
          break;
        }
      }
      g.append(...names);
      for (const i of order.slice().reverse()) {        // PuffinZip's dot last: on top
        g.append(svg('circle', { class: 'dot' + (shown[i].accent ? '' : ' quiet'), cx: placed[i].x, cy: placed[i].y, r: placed[i].r }));
      }
      ring = svg('circle', { class: 'ring', r: 10, visibility: 'hidden' });
      g.append(ring);
      shown.forEach((p, i) => {
        const hit = svg('circle', { class: 'hit-dot', cx: placed[i].x, cy: placed[i].y, r: 12 });
        hit.addEventListener('pointerenter', () => mark(i));
        hit.addEventListener('pointerleave', () => mark(-1));
        g.append(hit);
      });
      box.replaceChildren(g);
      const ours = shown.find((p) => p.accent);
      const fastest = shown[0];
      const smallest = shown.reduce((a, b) => (b.size < a.size ? b : a));
      box.setAttribute('aria-label', 'Scatter chart: size against the time to ' + doing + ', one dot per compressor; further left is ' +
        'faster, lower is smaller.' + (ours ? ' ' + ours.name + ': ' + pct(100 * ours.size / original, 2) + ' in ' + brief(ours[which]) + '.' : '') +
        ' The fastest: ' + fastest.name + ', ' + brief(fastest[which]) + '. The smallest: ' + smallest.name + ', ' +
        pct(100 * smallest.size / original, 2) + '. The arrow keys step through the compressors; the same numbers are in the table view.');
    };
    box.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { mark(-1); return; }
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      const start = Math.max(0, shown.findIndex((p) => p.accent));
      mark(at < 0 ? start : Math.max(0, Math.min(shown.length - 1, at + (e.key === 'ArrowRight' ? 1 : -1))));
    });
    box.addEventListener('focus', () => { if (box.matches(':focus-visible')) mark(Math.max(0, shown.findIndex((p) => p.accent))); });
    box.addEventListener('blur', () => mark(-1));
    box._draw = draw;
    requestAnimationFrame(draw);
    return box;
  }

  /** The numbers of the size-and-speed chart. */
  function speedTable(rows, original) {
    const sorted = rows.slice().sort((a, b) => a.size - b.size);
    return h('table', {},
      h('thead', {}, h('tr', {}, h('th', { text: 'Compressor' }), h('th', { class: 'num', text: 'Of the original' }),
        h('th', { class: 'num', text: 'Compressing' }), h('th', { class: 'num', text: 'Speed' }),
        h('th', { class: 'num', text: 'Unpacking' }), h('th', { class: 'num', text: 'Speed' }))),
      h('tbody', {}, sorted.map((r) => {
        const cls = r.accent ? ' ours' : '';
        const has = typeof r.unpack === 'number';
        return h('tr', {},
          h('td', { class: cls.trim() }, r.accent ? h('strong', { text: r.name }) : r.name),
          h('td', { class: 'num' + cls, text: pct(100 * r.size / original, 2) }),
          h('td', { class: 'num' + cls, text: brief(r.seconds) }),
          h('td', { class: 'num' + cls, text: rate(original, r.seconds) }),
          h('td', { class: 'num' + cls, text: has ? brief(r.unpack) : '–' }),
          h('td', { class: 'num' + cls, text: has ? rate(original, r.unpack) : '–' }));
      })));
  }

  /** "PuffinZip's file is 12.3 % smaller than ..." - or the other way round, as it happens to be. */
  function verdict(ours, others, what) {
    if (!others.length) return '';
    const best = others.reduce((a, b) => (b.size < a.size ? b : a));
    if (ours.size < best.size) {
      return 'PuffinZip’s ' + what + ' ' + pct(100 * (1 - ours.size / best.size)) + ' smaller than the best of the others here (' +
        best.name + ').';
    }
    if (ours.size === best.size) return 'PuffinZip and ' + best.name + ' need exactly the same number of bytes here.';
    return best.name + ' is ahead here: its ' + what + ' ' + pct(100 * (1 - best.size / ours.size)) + ' smaller than PuffinZip’s.';
  }

  function niceStep(span, count, whole) {
    const raw = span / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    for (const m of whole ? [1, 2, 5, 10] : [1, 2, 2.5, 5, 10]) if (m * mag >= raw) return whole ? Math.max(1, m * mag) : m * mag;
    return 10 * mag;
  }

  function timeStep(span) {
    for (const s of [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 28800, 86400]) if (span / s <= 6) return s;
    return 172800;
  }

  /** The unit that suits sizes up to `most` bytes - the same units as everywhere else on the page. */
  function unitFor(most) {
    if (most >= 10 * 1048576) return { size: 1048576, name: 'MB' };
    if (most >= 10240) return { size: 1024, name: 'KB' };
    return { size: 1, name: 'bytes' };
  }

  /**
   * The size of the samples with the best model so far, over the time of the search: a line that steps
   * down each time a better model is found.  Made once, then given new data with update(points, now):
   * `points` [{seconds, bytes, evaluations, note}] in order, `now` the seconds the search has run.
   */
  function historyPlot() {
    const box = h('div', { class: 'plot', tabindex: '0', role: 'img' });
    let points = [];
    let now = 0;
    let origin = 'the model the search started with';
    let from = 0;                // where the time axis begins: 0, or the start of a line that begins anew
    let inside = false;          // someone is reading values off the chart: it holds still meanwhile
    let keys = false;            // ... and does so with the keyboard
    let stale = false;
    let at = 0;
    let point = () => {};
    let mark = () => {};

    const draw = () => {
      if (!points.length || !box.isConnected) return;
      stale = false;
      const shown = points;      // (what is drawn: new points wait until nobody reads the chart)
      const W = Math.max(320, box.clientWidth || 640);
      const H = 250;
      const unit = unitFor(Math.max(...shown.map((p) => p.bytes)));
      const last = shown[shown.length - 1];
      const first = shown[0];
      const t0 = Math.min(from, first.seconds);
      const xs = Math.max(now, last.seconds, t0 + 1);
      const values = shown.map((p) => p.bytes / unit.size);
      let lo = Math.min(...values);
      let hi = Math.max(...values);
      if (hi - lo < 1e-9) {
        const pad = unit.size === 1 ? Math.max(1, Math.round(hi * 0.005)) : Math.max(0.01, hi * 0.005);
        hi += pad;
        lo = Math.max(0, lo - pad);
      }
      const step = niceStep(hi - lo, 4, unit.size === 1);
      lo = Math.floor(lo / step + 1e-9) * step;
      hi = Math.ceil(hi / step - 1e-9) * step;
      let digits = 0;
      while (digits < 4 && Math.abs(step * Math.pow(10, digits) - Math.round(step * Math.pow(10, digits))) > 1e-9) digits += 1;
      const label = (v) => (digits ? v.toFixed(digits) : num(v));
      const ticks = [];
      for (let i = 0; i <= Math.round((hi - lo) / step); i += 1) ticks.push(lo + i * step);
      const m = { left: 14 + 7.2 * Math.max(...ticks.map((v) => label(v).length)), right: 86, top: 14, bottom: 30 };
      const pw = W - m.left - m.right;
      const ph = H - m.top - m.bottom;
      const X = (sec) => m.left + pw * ((sec - t0) / (xs - t0));
      const Y = (b) => m.top + ph * (1 - (b / unit.size - lo) / (hi - lo));
      const g = svg('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H, 'aria-hidden': 'true' });
      for (const v of ticks) {
        const y = m.top + ph * (1 - (v - lo) / (hi - lo));
        g.append(svg('line', { class: v === lo ? 'axis' : 'grid', x1: m.left, x2: m.left + pw, y1: y, y2: y }),
          svg('text', { class: 'tick', x: m.left - 8, y: y + 4, 'text-anchor': 'end', text: label(v) }));
      }
      const ts = timeStep(xs - t0);
      // (the axis begins with its first tick; a tick close after it would sit on its label)
      for (let sec = t0, next = (Math.floor(t0 / ts + 1e-9) + 1) * ts; sec <= xs + 1e-9; sec = next, next += ts) {
        if (sec > t0 && sec - t0 < ts / 2) continue;
        g.append(svg('text', { class: 'tick', x: X(sec), y: H - 8, 'text-anchor': sec === t0 ? 'start' : 'middle', text: clock(sec) }));
      }
      let d = 'M' + X(first.seconds).toFixed(1) + ' ' + Y(first.bytes).toFixed(1);
      for (let i = 1; i < shown.length; i += 1) d += 'H' + X(shown[i].seconds).toFixed(1) + 'V' + Y(shown[i].bytes).toFixed(1);
      d += 'H' + X(xs).toFixed(1);
      const cross = svg('line', { class: 'cross', y1: m.top, y2: m.top + ph, visibility: 'hidden' });
      const dot = svg('circle', { class: 'dot', r: 5, visibility: 'hidden' });
      g.append(cross, svg('path', { class: 'series', d }),
        svg('circle', { class: 'dot', cx: X(xs), cy: Y(last.bytes), r: 5 }),
        svg('text', { class: 'end-label', x: X(xs) + 10, y: Y(last.bytes) + 4, text: bytes(last.bytes) }),
        dot);
      mark = (on) => {
        cross.setAttribute('visibility', on ? 'visible' : 'hidden');
        dot.setAttribute('visibility', on ? 'visible' : 'hidden');
      };
      point = (i) => {
        at = Math.max(0, Math.min(shown.length - 1, i));
        const p = shown[at];
        cross.setAttribute('x1', X(p.seconds));
        cross.setAttribute('x2', X(p.seconds));
        dot.setAttribute('cx', X(p.seconds));
        dot.setAttribute('cy', Y(p.bytes));
        mark(true);
        const r = box.getBoundingClientRect();
        showTip(r.left + X(p.seconds), r.top + Y(p.bytes), {
          value: num(p.bytes) + ' bytes', name: 'best model so far', accent: true,
          more: 'after ' + clock(p.seconds) + ' · ' + num(p.evaluations) + ' recipes tried · ' +
            (at ? pct(100 * (1 - p.bytes / first.bytes), 2) + ' smaller than at the start' + (t0 ? ' of this line' : '') : origin),
        });
      };
      const hit = svg('rect', { class: 'hit', x: m.left, y: m.top, width: pw + m.right, height: ph });
      hit.addEventListener('pointermove', (e) => {
        const sec = t0 + ((e.clientX - box.getBoundingClientRect().left - m.left) / pw) * (xs - t0);
        let nearest = 0;
        for (let i = 1; i < shown.length; i += 1) if (shown[i].seconds <= sec) nearest = i;   // the step in force at that time
        inside = true;
        point(nearest);
      });
      hit.addEventListener('pointerleave', () => { if (!keys) leave(); });
      g.append(hit);
      box.replaceChildren(g);
      box.setAttribute('aria-label', 'Line chart. Size of the samples with the best model so far: ' + num(last.bytes) + ' bytes after ' +
        clock(xs) + ', down from ' + num(first.bytes) + ' bytes ' + (t0 ? 'where the line begins, after ' + clock(t0) : 'at the start') +
        '. The arrow keys step through the improvements; the same numbers are in the table view.');
    };

    const leave = () => {
      inside = false;
      keys = false;
      mark(false);
      hideTip();
      if (stale) draw();
    };
    box.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { leave(); return; }
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      point(inside ? at + (e.key === 'ArrowRight' ? 1 : -1) : points.length - 1);
      inside = true;
      keys = true;
    });
    box.addEventListener('focus', () => {
      if (points.length && box.matches(':focus-visible')) { inside = true; keys = true; point(points.length - 1); }
    });
    box.addEventListener('blur', leave);
    box.update = (newPoints, newNow, newOrigin, newFrom) => {
      points = newPoints;
      now = newNow;
      if (newOrigin) origin = newOrigin;
      from = newFrom || 0;
      if (inside) stale = true; else draw();
    };
    box._draw = () => { if (!inside) draw(); };
    return box;
  }

  function historyTable(points) {
    const first = points[0].bytes;
    return h('table', {},
      h('thead', {}, h('tr', {}, h('th', { class: 'num', text: 'After' }), h('th', { class: 'num', text: 'Recipes tried' }),
        h('th', { class: 'num', text: 'Bytes' }), h('th', { class: 'num', text: 'Smaller than at the start' }), h('th', { text: 'What changed' }))),
      h('tbody', {}, points.map((p, i) => h('tr', {},
        h('td', { class: 'num', text: clock(p.seconds) }),
        h('td', { class: 'num', text: num(p.evaluations) }),
        h('td', { class: 'num', text: num(p.bytes) }),
        h('td', { class: 'num', text: i ? pct(100 * (1 - p.bytes / first), 2) : '–' }),
        h('td', { text: p.note || '' })))));
  }

  /**
   * The population over the generations: its best recipe (the accent line), its average (a dashed gray line) and
   * the range from its best to its worst member (a light band).  Made once, then given new rows with
   * update(rows): [{generation, evaluations, best, mean, worst, tried, joined, improved}] in order.
   */
  function generationPlot() {
    const box = h('div', { class: 'plot', tabindex: '0', role: 'img' });
    let rows = [];
    let inside = false;
    let keys = false;
    let stale = false;
    let at = 0;
    let point = () => {};
    let mark = () => {};

    const draw = () => {
      if (rows.length < 2 || !box.isConnected) return;
      stale = false;
      const shown = rows;        // (what is drawn: new generations wait until nobody reads the chart)
      const W = Math.max(320, box.clientWidth || 640);
      const H = 250;
      const unit = unitFor(Math.max(...shown.map((r) => r.worst)));
      const first = shown[0].generation;
      const last = shown[shown.length - 1];
      const span = Math.max(1, last.generation - first);
      let lo = Math.min(...shown.map((r) => r.best)) / unit.size;
      let hi = Math.max(...shown.map((r) => r.worst)) / unit.size;
      if (hi - lo < 1e-9) {
        const pad = unit.size === 1 ? Math.max(1, Math.round(hi * 0.005)) : Math.max(0.01, hi * 0.005);
        hi += pad;
        lo = Math.max(0, lo - pad);
      }
      const step = niceStep(hi - lo, 4, unit.size === 1);
      lo = Math.floor(lo / step + 1e-9) * step;
      hi = Math.ceil(hi / step - 1e-9) * step;
      let digits = 0;
      while (digits < 4 && Math.abs(step * Math.pow(10, digits) - Math.round(step * Math.pow(10, digits))) > 1e-9) digits += 1;
      const label = (v) => (digits ? v.toFixed(digits) : num(v));
      const ticks = [];
      for (let i = 0; i <= Math.round((hi - lo) / step); i += 1) ticks.push(lo + i * step);
      const m = { left: 14 + 7.2 * Math.max(...ticks.map((v) => label(v).length)), right: 118, top: 14, bottom: 30 };
      const pw = W - m.left - m.right;
      const ph = H - m.top - m.bottom;
      const X = (gen) => m.left + pw * ((gen - first) / span);
      const Y = (b) => m.top + ph * (1 - (b / unit.size - lo) / (hi - lo));
      const g = svg('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H, 'aria-hidden': 'true' });
      for (const v of ticks) {
        const y = m.top + ph * (1 - (v - lo) / (hi - lo));
        g.append(svg('line', { class: v === lo ? 'axis' : 'grid', x1: m.left, x2: m.left + pw, y1: y, y2: y }),
          svg('text', { class: 'tick', x: m.left - 8, y: y + 4, 'text-anchor': 'end', text: label(v) }));
      }
      const gs = niceStep(span, 6, true);
      for (let gen = Math.ceil(first / gs) * gs; gen <= last.generation + 1e-9; gen += gs) {
        g.append(svg('text', { class: 'tick', x: X(gen), y: H - 8, 'text-anchor': gen === first ? 'start' : 'middle', text: String(gen) }));
      }
      const line = (key) => shown.map((r, i) => (i ? 'L' : 'M') + X(r.generation).toFixed(1) + ' ' + Y(r[key]).toFixed(1)).join('');
      const band = line('worst') + shown.slice().reverse().map((r) => 'L' + X(r.generation).toFixed(1) + ' ' + Y(r.best).toFixed(1)).join('') + 'Z';
      // the two labels at the end must not sit on each other
      let yBest = Y(last.best) + 4;
      let yMean = Y(last.mean) + 4;
      if (Math.abs(yMean - yBest) < 15) {
        const mid = (yBest + yMean) / 2;
        yBest = mid + 7.5;
        yMean = mid - 7.5;
      }
      const cross = svg('line', { class: 'cross', y1: m.top, y2: m.top + ph, visibility: 'hidden' });
      const dot = svg('circle', { class: 'dot', r: 5, visibility: 'hidden' });
      g.append(svg('path', { class: 'band', d: band }), cross,
        svg('path', { class: 'series quiet', d: line('mean') }),
        svg('path', { class: 'series', d: line('best') }),
        svg('circle', { class: 'dot', cx: X(last.generation), cy: Y(last.best), r: 5 }),
        svg('text', { class: 'end-label', x: X(last.generation) + 10, y: yBest, text: 'best ' + bytes(last.best) }),
        svg('text', { class: 'end-label quiet', x: X(last.generation) + 10, y: yMean, text: 'average' }),
        dot);
      mark = (on) => {
        cross.setAttribute('visibility', on ? 'visible' : 'hidden');
        dot.setAttribute('visibility', on ? 'visible' : 'hidden');
      };
      point = (i) => {
        at = Math.max(0, Math.min(shown.length - 1, i));
        const r = shown[at];
        cross.setAttribute('x1', X(r.generation));
        cross.setAttribute('x2', X(r.generation));
        dot.setAttribute('cx', X(r.generation));
        dot.setAttribute('cy', Y(r.best));
        mark(true);
        const b = box.getBoundingClientRect();
        showTip(b.left + X(r.generation), b.top + Y(r.best), {
          value: 'Generation ' + r.generation, name: 'best ' + num(r.best) + ' bytes', accent: true,
          more: 'average ' + num(r.mean) + ' · worst ' + num(r.worst) + ' · ' + num(r.evaluations) + ' recipes tried in all' +
            (r.generation > first || at ? ' · of its ' + r.tried + ' new recipes ' + r.joined + ' joined the population' : ''),
        });
      };
      const hit = svg('rect', { class: 'hit', x: m.left, y: m.top, width: pw + m.right, height: ph });
      hit.addEventListener('pointermove', (e) => {
        const gen = first + ((e.clientX - box.getBoundingClientRect().left - m.left) / pw) * span;
        let nearest = 0;
        for (let i = 1; i < shown.length; i += 1) {
          if (Math.abs(shown[i].generation - gen) < Math.abs(shown[nearest].generation - gen)) nearest = i;
        }
        inside = true;
        point(nearest);
      });
      hit.addEventListener('pointerleave', () => { if (!keys) leave(); });
      g.append(hit);
      box.replaceChildren(g);
      const change = last.best < shown[0].best ? 'down from ' + num(shown[0].best) + ' bytes'
        : last.best > shown[0].best ? 'up from ' + num(shown[0].best) + ' bytes' : 'as many as';
      box.setAttribute('aria-label', 'Line chart of the population from generation ' + first + ' to generation ' + last.generation +
        (shown.length < span + 1 ? ' (of a long search, older generations are thinned out)' : '') + '. The best recipe needs ' +
        num(last.best) + ' bytes for the content of the samples in generation ' + last.generation + ', ' + change + ' in generation ' +
        first + '; the average of the population is ' + num(last.mean) + ' bytes. The arrow keys step through the generations; the same ' +
        'numbers are in the table view.');
    };

    const leave = () => {
      inside = false;
      keys = false;
      mark(false);
      hideTip();
      if (stale) draw();
    };
    box.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { leave(); return; }
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      point(inside ? at + (e.key === 'ArrowRight' ? 1 : -1) : rows.length - 1);
      inside = true;
      keys = true;
    });
    box.addEventListener('focus', () => {
      if (rows.length > 1 && box.matches(':focus-visible')) { inside = true; keys = true; point(rows.length - 1); }
    });
    box.addEventListener('blur', leave);
    box.update = (newRows) => {
      rows = newRows;
      if (inside) stale = true; else draw();
    };
    box._draw = () => { if (!inside) draw(); };
    return box;
  }

  function generationLegend() {
    return h('div', { class: 'legend', 'aria-hidden': 'true' },
      h('span', { class: 'legend-item' }, h('span', { class: 'key line' }), 'best recipe'),
      h('span', { class: 'legend-item' }, h('span', { class: 'key line quiet' }), 'average of the population'),
      h('span', { class: 'legend-item' }, h('span', { class: 'key band' }), 'from its best to its worst recipe'));
  }

  function generationTable(rows) {
    return h('table', {},
      h('thead', {}, h('tr', {}, h('th', { class: 'num', text: 'Generation' }), h('th', { class: 'num', text: 'Recipes tried' }),
        h('th', { class: 'num', text: 'Best' }), h('th', { class: 'num', text: 'Average' }), h('th', { class: 'num', text: 'Worst' }),
        h('th', { class: 'num', text: 'New recipes that joined' }), h('th', { text: 'A new best?' }))),
      h('tbody', {}, rows.map((r, i) => h('tr', {},
        h('td', { class: 'num', text: String(r.generation) }),
        h('td', { class: 'num', text: num(r.evaluations) }),
        h('td', { class: 'num', text: num(r.best) }),
        h('td', { class: 'num', text: num(r.mean) }),
        h('td', { class: 'num', text: num(r.worst) }),
        h('td', { class: 'num', text: i ? r.joined + ' of ' + r.tried : '–' }),
        h('td', { text: i && r.improved ? 'yes' : '' })))));
  }

  /** What a recipe of the search is, in words: a starting model, or a change of another recipe. */
  function changeText(note) {
    note = note || '';
    return note.startsWith('seed ') ? 'the starting model “' + note.slice(5) + '”' : note;
  }

  function madeFrom(m) {
    if (!m.parents.length) return 'a starting model';
    return '#' + m.parents[0] + (m.parents.length > 1 ? ', with models of #' + m.parents[1] : '');
  }

  addEventListener('resize', () => { for (const el of document.querySelectorAll('.plot')) if (el._draw) el._draw(); });

  // ---------------------------------------------------------------- tab: compress

  /** Bytes per second of a model on this computer: measured for the built-in ones, estimated for the others. */
  function speedOf(id) {
    const model = S.state.models.find((m) => m.id === id);
    return (model && model.speed) || S.state.engine.speed || 0;
  }

  function estimate(size, effort, verify, compare, model) {
    const speed = speedOf(model);
    if (!speed || !size) return 0;
    const threads = Math.max(1, S.state.threads || 1);
    const blocks = Math.max(1, Math.ceil(size / BLOCK));
    const parallel = Math.min(threads, blocks);
    // ("thorough" tries the models on all of each block: side by side, on the threads the blocks leave over)
    const trials = effort === 2 ? 3 / Math.min(3, Math.max(1, Math.floor(threads / parallel))) : 1.05;
    const passes = Math.max(1.05, trials) + (verify ? 1 : 0);
    const others = compare ? S.state.tools.reduce((sum, t) => sum + (t.cost || 0.5), 0) : 0;
    return (size / S.state.engine.speed) * others + (size / speed) * (passes / parallel);
  }

  function modelOptions(select, withAuto) {
    const key = JSON.stringify([S.state.models, withAuto]);
    if (select._key === key) return;
    select._key = key;
    const keep = select.value;
    const builtin = S.state.models.filter((m) => m.kind === 'builtin');
    const saved = S.state.models.filter((m) => m.kind === 'saved');
    const out = [];
    if (withAuto === 'all') out.push(h('option', { value: '', text: 'All built-in models (recommended)' }));
    else if (withAuto) out.push(h('option', { value: 'auto', text: 'Automatic (recommended)' }));
    out.push(h('optgroup', { label: 'Built-in' }, builtin.map((m) => h('option', { value: m.id, text: m.name }))));
    if (saved.length) out.push(h('optgroup', { label: 'Your own' }, saved.map((m) => h('option', { value: m.id, text: m.name }))));
    select.replaceChildren(...out);
    if ([...select.options].some((o) => o.value === keep)) select.value = keep;
  }

  function renderCompress(force) {
    const file = chosen($('compress-file'), 'compress')[0] || null;
    const job = jobOf('compress');
    modelOptions($('compress-model'), 'auto');
    const model = S.state.models.find((m) => m.id === $('compress-model').value);
    $('compress-model-hint').textContent = model ? model.description : '';
    $('compress-tools').textContent = S.state.tools.map((t) => t.label.split(' ')[0]).filter((v, i, a) => a.indexOf(v) === i).join(', ').replace(/, ([^,]*)$/, ' and $1');
    const busy = active(job) || S.sending.compress.length > 0;
    $('compress-go').disabled = !file || busy;
    const t = file && !busy ? estimate(file.size, Number($('compress-effort').value), $('compress-verify').checked,
      $('compress-compare').checked, $('compress-model').value) : 0;
    $('compress-estimate').textContent = !S.state.engine.ready ? 'The engine is still warming up; the job starts when it is ready.'
      : t >= 4 ? 'This will take about ' + about(t) + ' on this computer.' : '';
    const made = !!(job && job.result && job.result.output);
    progress($('compress-progress'), job, made ? 'Skip the rest of the comparison' : 'Stop',
      made ? 'The comparison was stopped; the compressed file below is complete.' : 'Stopped – nothing was kept.');
    compressResult($('compress-result'), job, force);
  }

  function compressResult(el, job, force) {
    const res = job && job.result;
    if (!res || !res.output) { put(el, null, () => null); return; }
    const stored = fileById(res.output.id);
    if (force) el._key = null;
    put(el, [job.id, job.state, res, !!stored, S.table.compress], () => {
      const original = res.input.size;
      const share = original ? 100 * res.size / original : 100;
      const shrank = res.size < original;
      const asIs = res.models.length > 0 && res.models.every((m) => m === 'stored');
      const rows = [{ name: 'PuffinZip', size: res.size, seconds: res.seconds, accent: true }]
        .concat((res.baselines || []).map((b) => ({ name: b.label, size: b.size, seconds: b.seconds })));
      const comparing = active(job) && job.params.compare;
      let caption = verdict(rows[0], rows.slice(1), 'file is');
      if (rows.length > 1) {
        const best = rows.slice(1).reduce((a, b) => (b.size < a.size ? b : a));
        caption += ' PuffinZip took ' + secs(res.seconds) + ', ' + best.name + ' took ' + secs(best.seconds) +
          (res.size < best.size && res.seconds > best.seconds ? ': the smaller file is paid for with time.' : '.');
      }
      if (comparing) caption = 'Still measuring the other compressors… ' + caption;
      return h('div', { class: 'card' },
        h('div', { class: 'result-head' },
          h('h2', { text: 'Result for ' + res.input.name }),
          stored ? h('a', { class: 'btn primary', href: stored.download, download: res.output.name,
            text: 'Download ' + res.output.name })
            : h('span', { class: 'muted', text: 'The compressed file has been removed.' })),
        h('div', { class: 'tiles' },
          tile('of the original size', original ? pct(share) : '–',
            !original ? 'an empty file' : shrank ? (original / res.size).toFixed(original / res.size < 10 ? 2 : 1) + ' times smaller'
              : asIs ? 'This file cannot be made smaller: it is stored as it is.' : 'PuffinZip could not make this file smaller.', true),
          tile('Original', bytes(original), exactly(original)),
          tile('Compressed', bytes(res.size), exactly(res.size)),
          tile('Time', secs(res.seconds), res.seconds > 0.05 && original ? bytes(original / res.seconds) + ' per second' : '')),
        res.verified
          ? statusLine('good', 'Checked: unpacking this file gives back exactly the original (that took ' + secs(res.unpack_seconds) + ').')
          : statusLine('warn', 'Not checked by unpacking, because that option was switched off.'),
        h('p', { class: 'muted', text: 'Model used: ' + res.models.join(', ') + (res.extras.length ? ', with ' + res.extras.join(', ') : '') +
          (job.params.model === 'auto' ? ' \u2013 chosen automatically.' : '.') }),
        rows.length > 1 || comparing
          ? figure('compress', 'Size after compression', 'in bytes – shorter bars are better',
            () => sizeBars(rows, original), () => sizeTable(rows, original), caption)
          : null);
    });
  }

  // ---------------------------------------------------------------- tab: unpack

  function describePz(f) {
    if (!f.pz) return 'this does not look like a PuffinZip file';
    return 'holds ' + bytes(f.pz.original_size) + ' · model ' + f.pz.models.join(', ');
  }

  function renderUnpack() {
    const file = chosen($('unpack-file'), 'unpack', describePz)[0] || null;
    const job = jobOf('unpack');
    const weak = !!(file && file.pz && file.pz.check_bytes < 4);
    $('unpack-weak-row').hidden = !weak;
    if (weak) {
      $('unpack-weak-note').textContent = file.pz.check_bytes
        ? '(this file says it carries a check value of ' + file.pz.check_bytes + ' byte' + (file.pz.check_bytes > 1 ? 's' : '') +
          ' instead of 4, so damage is a little more likely to go unnoticed)'
        : '(this file says it carries no check value at all, so damage would go unnoticed)';
    } else {
      $('unpack-weak').checked = false;
    }
    $('unpack-go').disabled = !file || active(job) || S.sending.unpack.length > 0;
    progress($('unpack-progress'), job, 'Stop', 'Stopped – nothing was kept.');
    const res = job && job.result;
    const el = $('unpack-result');
    if (!res || !res.output) { put(el, null, () => null); return; }
    const stored = fileById(res.output.id);
    put(el, [job.id, res, !!stored], () => {
      const check = res.contents.check_bytes;
      return h('div', { class: 'card' },
        h('div', { class: 'result-head' },
          h('h2', { text: res.output.name + ' is back' }),
          stored ? h('a', { class: 'btn primary', href: stored.download, download: res.output.name,
            text: 'Download ' + res.output.name })
            : h('span', { class: 'muted', text: 'The unpacked file has been removed.' })),
        h('div', { class: 'tiles' },
          tile('Unpacked', bytes(res.size), exactly(res.size)),
          tile('Was compressed to', bytes(res.input.size), res.size ? pct(100 * res.input.size / res.size) + ' of the original' : ''),
          tile('Time', secs(res.seconds), res.seconds > 0.05 && res.size ? bytes(res.size / res.seconds) + ' per second' : ''),
          tile('Model', res.contents.models.join(', '), res.contents.extras.length ? 'with ' + res.contents.extras.join(', ') : '')),
        check === 4 ? statusLine('good', 'The check value stored in the file matches: the data is intact.')
          : check ? statusLine('warn', 'The file carried a short check value (' + check + ' byte' + (check > 1 ? 's' : '') + '). It matches, but a short check misses some damage.')
            : statusLine('warn', 'The file carried no check value, so it could not be verified that the data is intact.'));
    });
  }

  // ---------------------------------------------------------------- tab: compare

  /** The name of a model as the page shows it, from its id ("saved:name", a built-in name, or "auto"). */
  function modelName(id) {
    const model = S.state.models.find((m) => m.id === id);
    return model ? model.name : String(id || '').replace(/^saved:/, '');
  }

  /** The archive programs that are ticked and installed, in the order of the list. */
  function chosenArchivers() {
    return (S.state.archivers || []).filter((a) => a.installed && S.archivers.includes(a.key));
  }

  function renderArchivers() {
    const list = S.state.archivers || [];
    put($('compare-archivers'), [list, S.archivers], () => list.map((a) => h('label', { class: 'check', title: a.about },
      h('input', {
        type: 'checkbox', 'data-k': 'archiver:' + a.key, checked: a.installed && S.archivers.includes(a.key), disabled: !a.installed,
        onchange: (e) => {
          S.archivers = S.archivers.filter((k) => k !== a.key).concat(e.target.checked ? [a.key] : []);
          remember();
          render();
        },
      }),
      h('span', {}, a.label, h('span', { class: 'muted', text: ' · ' + (a.installed ? a.kind : 'not installed') })))));
    const missing = [...new Set(list.filter((a) => !a.installed).map((a) => a.package))];
    put($('compare-archivers-hint'), missing, () => (missing.length
      ? ['To add the ones that are missing, on Pop!_OS, Ubuntu or Debian type ', h('code', { text: 'sudo apt install ' + missing.join(' ') }),
        ' in a terminal; they appear here half a minute later. If apt cannot find one of them, leave it out' +
        (missing.includes('7zip') ? ' (older systems call 7zip “p7zip-full”).' : '.')]
      : 'Each runs at its strongest setting, on a copy of the file; its result is unpacked again and compared with the original.'));
  }

  function renderCompare(force) {
    const files = chosen($('compare-files'), 'compare');
    const job = jobOf('compare');
    modelOptions($('compare-model'), 'auto');
    renderArchivers();
    const chosenModel = $('compare-model').value || 'auto';
    const model = S.state.models.find((m) => m.id === chosenModel);
    $('compare-model-hint').textContent = model ? model.description : '';
    $('compare-auto-row').hidden = chosenModel === 'auto';
    const withAuto = chosenModel !== 'auto' && $('compare-auto').checked;
    const busy = active(job) || S.sending.compare.length > 0;
    $('compare-go').disabled = !files.length || busy;
    const effort = Number($('compare-effort').value);
    const programs = chosenArchivers().reduce((sum, a) => sum + (a.cost || 1), 0);
    const t = busy ? 0 : files.reduce((sum, f) => sum + estimate(f.size, effort, true, true, chosenModel) +
      (withAuto ? estimate(f.size, effort, true, false, 'auto') : 0) +
      (S.state.engine.speed ? programs * f.size / S.state.engine.speed : 0), 0);
    $('compare-estimate').textContent = t >= 4 ? 'This will take about ' + about(t) + ' on this computer.' : '';
    const res = job && job.result;
    progress($('compare-progress'), job, 'Stop', res && res.rows && res.rows.length
      ? 'Stopped. The files that were measured up to then are shown below.' : 'Stopped before the first file was done.');
    const el = $('compare-result');
    if (!res || !res.rows || !res.rows.length) { put(el, null, () => null); return; }
    if (force) el._key = null;
    put(el, [job.id, job.state, res, S.table.compare, S.table['compare-speed']], () => {
      const tools = res.tools;
      const auto = !!res.also_auto;                    // a model of one's own, with Automatic beside it
      const ourName = res.model && res.model !== 'auto' ? 'PuffinZip with “' + modelName(res.model) + '”' : 'PuffinZip';
      const ok = (c) => !!c && typeof c.size === 'number';     // (an archive program that failed has no size)
      const sizesOf = (others) => tools.map((t) => others[t.key]).filter(ok).map((c) => c.size);
      const versus = (ours, others) => {
        const sizes = sizesOf(others);
        const best = sizes.length ? Math.min(...sizes) : 0;
        if (!best) return '–';
        const diff = 100 * (ours / best - 1);
        if (diff === 0) return 'equal';
        return (diff > 0 ? '+' : '−') + Math.abs(diff).toFixed(Math.abs(diff) < 0.095 ? 2 : 1) + ' %';
      };
      const cell = (c, least) => (ok(c)
        ? h('td', { class: 'num' + (c.size === least ? ' best' : ''), text: num(c.size) })
        : h('td', { class: 'num failed', title: (c && c.error) || '', text: 'failed' }));
      const line = (name, size, ours, others, cls, autoSize) => {
        const least = Math.min(ours, ...(auto ? [autoSize] : []), ...sizesOf(others));
        return h('tr', { class: cls || '' },
          h('td', { class: 'name', title: name, text: name }),
          h('td', { class: 'num', text: num(size) }),
          h('td', { class: 'num ours' + (ours === least ? ' best' : ''), text: num(ours) }),
          h('td', { class: 'num ours', text: versus(ours, others) }),
          auto && h('td', { class: 'num' + (autoSize === least ? ' best' : ''), text: num(autoSize) }),
          tools.map((t) => cell(others[t.key], least)));
      };
      const table = h('div', { class: 'table-wrap' }, h('table', { class: 'marks' },
        h('thead', {}, h('tr', {}, h('th', { text: 'File' }), h('th', { class: 'num', text: 'Original' }),
          h('th', { class: 'num ours', text: ourName }),
          h('th', { class: 'num ours', title: 'PuffinZip against the best of the other compressors for this file', text: 'vs. best other' }),
          auto && h('th', { class: 'num', text: 'PuffinZip Automatic' }),
          tools.map((t) => h('th', { class: 'num', title: t.program ? 'an archive program' : null, text: t.label })))),
        h('tbody', {},
          res.rows.map((r) => line(r.name, r.size, r.puffinzip.size, r.baselines, '', r.auto && r.auto.size)),
          res.totals && res.rows.length > 1
            ? line('Total', res.totals.size, res.totals.puffinzip, res.totals.baselines, 'total', res.totals.auto && res.totals.auto.size) : null)));
      const failed = tools.map((t) => ({ t, bad: res.rows.filter((r) => !ok(r.baselines[t.key])) })).filter((x) => x.bad.length);
      const parts = [h('div', { class: 'result-head' },
        h('h2', { text: active(job) ? 'Results so far (' + res.rows.length + ' of ' + res.files + ' files)'
          : job.state === 'cancelled' ? 'Results (stopped after ' + res.rows.length + ' of ' + res.files + ' files)' : 'Results' })),
      table,
      h('p', { class: 'muted', text: 'Sizes in bytes; the smallest in each row is marked ◀. A minus under “vs. best other” means PuffinZip’s file is that much smaller than with the best of the other compressors.' }),
      failed.map((x) => statusLine('warn', x.t.label + ' failed on ' + (x.bad.length === 1 ? x.bad[0].name : x.bad.length + ' files') +
        ' and is left out of the totals. It said: ' + x.bad[0].baselines[x.t.key].error))];
      if (res.totals) {
        const tot = res.totals;
        const n = res.rows.length;
        const rows = [{ name: ourName, size: tot.puffinzip, seconds: tot.seconds, unpack: tot.unpack_seconds, accent: true }]
          .concat(auto && tot.auto ? [{ name: 'PuffinZip Automatic', size: tot.auto.size, seconds: tot.auto.seconds, unpack: tot.auto.unpack_seconds }] : [])
          .concat(tools.filter((t) => ok(tot.baselines[t.key])).map((t) => ({ name: t.label, size: tot.baselines[t.key].size,
            seconds: tot.baselines[t.key].seconds, unpack: tot.baselines[t.key].unpack_seconds })));
        let mine = '';
        if (auto && tot.auto) {
          const diff = 100 * (1 - tot.puffinzip / tot.auto.size);
          mine = 'With “' + modelName(res.model) + '” ' + (n > 1 ? 'the files are together ' : 'the file is ') +
            (diff > 0 ? pct(diff, 2) + ' smaller than' : diff < 0 ? pct(-diff, 2) + ' larger than' : 'exactly as large as') +
            ' with Automatic' + (n > 1 ? '; ' + tot.auto.wins + ' of the ' + n + ' files came out smaller, ' + tot.auto.losses + ' larger' : '') + '. ';
        }
        const checked = rows.every((r) => typeof r.unpack === 'number') ? 'every result' : 'every result with a time for unpacking';
        const caption = mine + verdict(rows[0], rows.slice(auto && tot.auto ? 2 : 1), n > 1 ? 'files are together' : 'file is') + ' ' +
          (n > 1 ? 'PuffinZip made the smallest file for ' + tot.wins_all + ' of the ' + n + ' files. ' : '') +
          'PuffinZip took ' + secs(tot.seconds) + ' to compress' + (typeof tot.unpack_seconds === 'number' ? ' and ' + secs(tot.unpack_seconds) + ' to unpack' : '') +
          '; ' + checked + ' was unpacked again and compared with the original.';
        parts.push(figure('compare', n > 1 ? 'All ' + n + ' files together' : 'Size after compression', 'in bytes – shorter bars are better',
          () => sizeBars(rows, tot.size), () => sizeTable(rows, tot.size), caption));
        const threads = res.threads || S.state.threads || 1;
        const programs = tools.some((t) => t.program);
        parts.push(figure('compare-speed', 'Size and speed', 'further left is faster, lower is smaller' + (n > 1 ? ' – all ' + n + ' files together' : ''),
          () => h('div', { class: 'pair' },
            h('div', { class: 'legend' },
              h('span', { class: 'legend-item' }, h('span', { class: 'key dot' }), 'PuffinZip'),
              h('span', { class: 'legend-item' }, h('span', { class: 'key dot quiet' }), 'the other compressors')),
            h('div', { class: 'pair-head', text: 'Compressing' }), speedPlot(rows, tot.size, 'seconds'),
            h('div', { class: 'pair-head', text: 'Unpacking' }), speedPlot(rows, tot.size, 'unpack')),
          () => speedTable(rows, tot.size),
          'Times on this computer. PuffinZip' + (programs ? ' and the archive programs' : '') + ' could use ' + threads +
          (threads === 1 ? ' thread' : ' threads') + '; gzip, bzip2, xz, zstd and brotli use one. PuffinZip unpacks at about the speed it ' +
          'compresses - it has to repeat every prediction - while the dictionary methods (gzip, xz, zstd, brotli, 7-Zip LZMA2) unpack ' +
          'many times faster than they compress.'));
      }
      return h('div', { class: 'card' }, parts);
    });
  }

  // ---------------------------------------------------------------- tab: evolve

  function renderEvolve(force) {
    const files = chosen($('evolve-files'), 'evolve');
    const job = jobOf('evolve');
    const can = S.state.engine.jit;
    $('evolve-unavailable').hidden = can;
    if (!can) {
      $('evolve-unavailable').textContent = 'The search needs the fast engine: without it every attempt would take minutes instead of seconds. ' +
        (S.state.engine.switched_off ? 'It is switched off here (the setting PUFFINZIP_NO_JIT). Start PuffinZip without that setting.'
          : 'It needs Numba, which is not installed here. Install it with "pip install numba" and start PuffinZip again.');
    }
    modelOptions($('evolve-start'), 'all');
    searchOptions($('evolve-what'));
    const going = continuing();
    $('evolve-name-row').hidden = !!going;
    $('evolve-start-row').hidden = !!going;
    $('evolve-options').hidden = !!going;
    $('evolve-what-hint').textContent = going ? keptText(going)
      : 'Every search is kept when it ends, so that it can be continued later – also with other files.';
    const busy = active(job) || S.sending.evolve.length > 0;
    $('evolve-go').disabled = !can || !files.length || busy || !!(going && going.busy);
    $('evolve-go').textContent = going ? 'Continue the search' : 'Start the search';
    $('evolve-estimate').textContent = files.length && !busy ? 'The search uses all processor cores for as long as you said.' : '';
    progress($('evolve-progress'), job, 'Stop and keep the best so far', 'Stopped before the search began.');
    evolveResult($('evolve-result'), job, force);
  }

  // ---------------------------------------------------------------- searches that can be continued

  const keptSearch = (name) => ((S.state && S.state.searches) || []).find((k) => k.name === name && !k.broken) || null;

  /** The choice "a new search, or continue one of the kept searches". */
  function searchOptions(select) {
    const usable = (S.state.searches || []).filter((k) => !k.broken);
    const key = JSON.stringify(usable.map((k) => [k.name, k.generation, k.evaluations, k.busy]));
    if (select._key === key) return;
    select._key = key;
    const keep = select.value;
    const out = [h('option', { value: '', text: 'Start a new search' })];
    if (usable.length) {
      out.push(h('optgroup', { label: 'Continue a kept search' }, usable.map((k) => h('option', {
        value: 'continue:' + k.name, disabled: k.busy,
        text: 'Continue “' + k.name + '” – generation ' + num(k.generation) + ', ' + num(k.evaluations) + ' recipes tried' +
          (k.busy ? ' (running)' : ''),
      }))));
    }
    select.replaceChildren(...out);
    // (a search that is running is disabled here - and stays chosen if it was: it is the one being continued)
    select.value = [...select.options].some((o) => o.value === keep) ? keep : '';
  }

  /** The kept search that "What to do" says to continue, or null for a new search. */
  function continuing() {
    const value = $('evolve-what').value || '';
    return value.startsWith('continue:') ? keptSearch(value.slice(9)) : null;
  }

  function keptText(k) {
    const from = k.start && k.start.length ? listOf(k.start.map(modelName)) : 'the built-in models';
    return 'Generation ' + num(k.generation) + ', ' + num(k.evaluations) + ' recipes tried in ' + secs(k.seconds) + ' so far' +
      (k.files && k.files.length ? ', on ' + listOf(k.files, 4) : '') + '; it started from ' + from + '. With the same files it ' +
      'goes on exactly where it stopped; with other files it first measures its recipes on those.' +
      (k.model ? ' A better model takes the place of “' + k.model + '”, the one it saved.' : '');
  }

  /** "What to do" was changed: a search that is continued keeps its population unless it is changed here. */
  function chooseWhat() {
    const going = continuing();
    if (going) $('evolve-population').value = String(going.population);
    render();
  }

  function continueSearch(name) {
    show('evolve');
    const what = $('evolve-what');
    searchOptions(what);
    if ([...what.options].some((o) => o.value === 'continue:' + name && !o.disabled)) {
      what.value = 'continue:' + name;
      chooseWhat();
      if (!S.sel.evolve.length) say('Choose the sample files – the same ones to go on exactly where the search stopped – and continue the search.', 'info');
    }
    (S.sel.evolve.length ? what : $('evolve-drop')).focus({ preventScroll: true });
    what.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  /** A name that no model and no kept search has yet. */
  function freeName(base) {
    base = base.slice(0, 40);
    const taken = (n) => S.state.models.some((m) => m.name === n) || (S.state.searches || []).some((k) => k.name === n);
    if (!taken(base)) return base;
    for (let i = 2; i < 1000; i += 1) {
      const name = base.slice(0, 35) + '-' + i;
      if (!taken(name)) return name;
    }
    return base;
  }

  /** Go on with a model of one's own: continue the search that made it, if it is kept; else a new search from it. */
  function trainFurther(m) {
    const kept = (S.state.searches || []).find((k) => !k.broken && !k.busy && k.model === m.name);
    if (kept) { continueSearch(kept.name); return; }
    show('evolve');
    const what = $('evolve-what');
    searchOptions(what);
    what.value = '';
    const start = $('evolve-start');
    modelOptions(start, 'all');
    start.value = m.id;
    $('evolve-name').value = freeName(m.name + '-more');
    render();
    say('The search will start from your model “' + m.name + '” and train it further on the sample files you choose here.', 'info');
    start.focus({ preventScroll: true });
    start.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  /** Measure a model on files of one's own: the Compare tab, with that model - and Automatic beside it. */
  function benchmark(m) {
    show('compare');
    const select = $('compare-model');
    modelOptions(select, 'auto');
    if ([...select.options].some((o) => o.value === m.id)) select.value = m.id;
    $('compare-auto').checked = true;
    render();
    if (!S.sel.compare.length) say('Choose the files to test “' + m.name + '” on, then start the comparison.', 'info');
    $(S.sel.compare.length ? 'compare-go' : 'compare-drop').focus();
  }

  async function deleteSearch(k, event) {
    await keyReleased(event);
    if (!confirm('Delete the kept search "' + k.name + '"? It cannot be continued afterwards.' +
      (k.model ? ' Its model "' + k.model + '" stays.' : ''))) return;
    await attempt(() => api('DELETE', '/api/searches/' + encodeURIComponent(k.name)));
    refresh();
  }

  /** What the gain of a search is measured against, in the words the page uses for it. */
  function yardstick(job, res) {
    const start = (job.params && job.params.start) || [];
    const name = res.seed_name || '';
    if (!start.length) {
      return { than: 'the best built-in model' + (name ? ' (' + name + ')' : ''), label: 'Best built-in model', short: 'the best built-in model' };
    }
    if (start.length === 1) {
      return { than: (name || 'the model') + ', the model the search started from', label: 'Starting model', short: 'the model the search started from' };
    }
    return { than: 'the best of the models the search started from' + (name ? ' (' + name + ')' : ''), label: 'Best starting model',
      short: 'the best of the models the search started from' };
  }

  /** What the recipes of a search were compared with as files (the one that did best), in the words of the page. */
  function rival(real) {
    const name = real.seed_name || 'the starting model';
    if (real.versus === 'auto') return { than: 'Automatic', label: 'With Automatic', column: 'With Automatic', sub: '' };
    if (real.versus === 'before') {
      return { than: '“' + name + '”, the model this search saved before', label: 'With the model it saved before',
        column: 'With “' + name + '”', sub: name };
    }
    if (real.versus === 'builtin') {
      return { than: 'the built-in model “' + name + '”', label: 'With the best built-in model', column: 'With “' + name + '”', sub: name };
    }
    return real.alternatives > 1
      ? { than: name + ', the best of the models the search started from', label: 'With the best starting model', column: 'With “' + name + '”', sub: name }
      : { than: name + ', the model the search started from', label: 'With the starting model', column: 'With the starting model', sub: name };
  }

  /** The search as it goes and its outcome.  Built once per search and then updated in place, so that an
   *  opened section stays open and the chart can be read while the numbers keep coming. */
  function evolveResult(el, job, force) {
    const res = job && job.result;
    if (!res || !res.history || !res.history.length) {
      if (el._job) { el._job = null; el.replaceChildren(); }
      return;
    }
    if (el._job !== job.id) {
      el._job = job.id;
      const P = { head: h('div', {}), tiles: h('div', {}), fig: h('div', {}), gens: h('div', { class: 'fig-gap' }), samples: h('div', {}),
        team: h('div', {}), way: h('div', {}), recipe: h('div', {}), log: h('pre', { class: 'log' }), plot: historyPlot(),
        genPlot: generationPlot() };
      P.samplesBox = h('details', { class: 'options' }, h('summary', {}), P.samples);
      P.teamBox = h('details', { class: 'options', hidden: true }, h('summary', {}), P.team);
      P.wayBox = h('details', { class: 'options', hidden: true }, h('summary', { text: 'How the best recipe came about' }), P.way);
      P.recipeBox = h('details', { class: 'options', hidden: true }, h('summary', { text: 'What is in the new model' }), P.recipe);
      P.logBox = h('details', { class: 'options', hidden: true }, h('summary', { text: 'Log of the search' }), P.log);
      el._parts = P;
      el.replaceChildren(h('div', { class: 'card' }, P.head, P.tiles, P.fig, P.gens, P.samplesBox, P.teamBox, P.wayBox, P.recipeBox, P.logBox));
    }
    const P = el._parts;
    const points = res.history;
    // The chart is the best so far and never steps up.  At the end, if the best recipes could not be put to the test
    // as files, the result is the recipe this run has kept (after a continued search that may be one with a
    // larger total than the chart's last point: the chart also holds what the search found before).
    const best = res.finished && !(res.as_files) && res.bytes ? res.bytes : points[points.length - 1].bytes;
    const seed = res.seed_bytes || points[0].bytes;
    const gain = 100 * (1 - best / seed);
    const now = Math.max(res.seconds || 0, points[points.length - 1].seconds);
    const Y = yardstick(job, res);
    // The verdict: what the samples take as compressed files, with the best of the recipes that the search came
    // up with and with the best of everything one could use instead.  Only that decides what is saved.
    const real = res.finished && res.as_files ? res.as_files : null;
    const R = real ? rival(real) : null;
    const realGain = real ? 100 * (1 - real.bytes / real.seed_bytes) : 0;
    const whyNot = res.unchecked === 'failed' ? 'that last step failed (see the log of the search)'
      : 'the search was stopped before that last step had finished';

    const keptNow = res.kept ? keptSearch(res.kept.name) : null;     // (it may have been deleted since, or be running)
    const kept = res.finished && res.kept && !active(job) && keptNow && !keptNow.busy ? res.kept : null;
    put(P.head, [!!res.finished, res.saved, res.replaced, res.model, res.stopped_early, res.cost, best, seed, res.carried, res.found, Y, real,
      res.unchecked, kept], () => {
      if (!res.finished) {
        return h('div', { class: 'result-head' }, h('h2', { text: res.resumed ? 'The search so far (continued)' : 'The search so far' }));
      }
      const head = h('div', { class: 'result-head' },
        h('h2', { text: res.saved ? 'Your model “' + res.saved + '” ' + (res.replaced ? 'got better' : 'is ready') : 'Nothing better was found' }),
        h('div', { class: 'head-actions' },
          kept && h('button', { class: 'btn', type: 'button', 'data-k': 'go-on', text: 'Continue this search',
            title: 'Generation ' + kept.generation + ', ' + num(kept.evaluations) + ' recipes tried', onclick: () => continueSearch(kept.name) }),
          res.saved && h('button', { class: 'btn primary', type: 'button', text: 'Compress a file with it', onclick: () => {
            show('compress');
            const select = $('compress-model');
            if ([...select.options].some((o) => o.value === res.model)) select.value = res.model;
            document.querySelector('#panel-compress details').open = true;
            render();
          } })));
      const early = res.stopped_early ? ' The search was stopped early; a longer one may find more.' : '';
      const more = ' A longer search, or more or larger sample files of the same kind, may help.';
      if (!res.saved && real) {
        const numbers = 'ompressed as files, your samples take ' + num(real.bytes) + ' bytes with ' +
          (real.tested > 1 ? 'the best of the ' + real.tested + ' recipes that were tested' : 'the recipe the search found') +
          ' and ' + num(real.seed_bytes) + ' bytes with ' + R.than;
        const charge = res.carried ? ' (A model of your own adds its recipe to every file it compresses – ' + num(res.carried) +
          ' bytes here – and that is counted.)' : '';
        if (gain > 0) {
          return [head, statusLine('warn', 'By its own measure – the content of your samples – the search found a recipe that needs ' +
            pct(gain, 2) + ' less than ' + Y.than + '. But c' + numbers + ', so no model was saved.' + charge +
            ' The search’s own measure leaves out what the compressor does for a whole file: ' +
            (real.versus === 'auto' ? 'Automatic picks the built-in model that suits each file best, and files' : 'files') +
            ' of up to 1 MB get a head start that the search does not use (a short built-in text the model reads first; ' +
            'results list it as “primer”).' + more + early)];
        }
        return [head, statusLine('warn', 'The search found no recipe that beats ' + R.than + ' on your samples: c' + numbers + '.' +
          charge + more + early)];
      }
      if (!res.saved && !res.found) {
        const start = (job.params && job.params.start) || [];
        return [head, statusLine('warn', 'In this time the search found no recipe that codes the content of your samples smaller than ' +
          (!start.length ? 'the built-in models do' : start.length === 1 ? 'the model it started from does' : 'the models it started from do') +
          '. A longer search, or more sample files of the same kind, may help.')];
      }
      if (!res.saved) {
        return [head, statusLine('warn', 'By its own measure the search found no recipe that beats ' + Y.than + '. Its best recipes ' +
          'could not be put to the test by compressing your samples as files, because ' + whyNot + '; no model was saved.')];
      }
      // (the cost of a recipe is known relative to the best of the models the search started from)
      const from = (res.seed_name ? res.seed_name + ', ' : '') + Y.short;
      let speed = '';
      if (res.cost > 1.005) speed = ' Compressing with it is estimated to take about ' + Math.round(100 * (res.cost - 1)) + ' % longer than with ' + from + '.';
      else if (res.cost < 0.995) speed = ' It is also estimated to be about ' + Math.round(100 * (1 - res.cost)) + ' % faster than ' + from + '.';
      const counted = res.carried ? ' The ' + num(res.carried) + ' bytes that a model of your own adds to every file it compresses are counted in that.' : '';
      const where = ' You find it in the model list (Compress → Options → Model). On files the search has not seen, expect a ' +
        'smaller gain than on the samples.';
      if (!real) {
        return [head, statusLine('good', 'By the search’s own measure it makes your samples ' + pct(gain, 2) + ' smaller than ' + Y.than +
          ' does.' + counted + ' This was not checked by compressing the samples as files, because ' + whyNot +
          '; the Compare tab shows what the model does for your files.' + speed + where)];
      }
      return [head, statusLine('good', 'Compressed as files, your samples take ' + num(real.bytes) + ' bytes with it and ' +
        num(real.seed_bytes) + ' bytes with ' + R.than + ': ' + pct(realGain, 2) + ' less.' +
        (real.versus === 'builtin' ? ' (Automatic needs ' + num(real.auto_bytes) + ' bytes for them: for these samples that one ' +
          'built-in model does better.)' : '') + counted +
        (gain > 0 ? '' : ' The search’s own measure, in the chart below, does not show this gain: it leaves out what the ' +
          'compressor does for a whole file.') + speed + where + early)];
    });

    put(P.tiles, [!!res.finished, best, seed, res.extra, res.bytes, res.evaluations, res.input_bytes, Y, real, res.saved], () => h('div', { class: 'tiles' },
      real ? [
        tile(res.saved ? 'With your new model' : 'With the best recipe found', bytes(real.bytes), num(real.bytes) + ' bytes: your samples as compressed files'),
        tile(R.label, bytes(real.seed_bytes), [R.sub, exactly(real.seed_bytes)].filter(Boolean).join(' · ')),
        tile('Difference', (realGain > 0 ? '−' : '+') + pct(Math.abs(realGain), 2),
          num(Math.abs(real.seed_bytes - real.bytes)) + (real.bytes < real.seed_bytes ? ' bytes saved' : ' bytes more')),
      ] : [
        tile(res.finished ? 'Best model found' : 'Best model so far', bytes(best), num(best) + ' bytes for all samples' +
          (res.extra && res.bytes === best ? ', ' + num(res.extra) + ' of them the model itself' : '')),
        tile(Y.label, bytes(seed), [res.seed_name, exactly(seed)].filter(Boolean).join(' · ')),
        tile(res.finished ? 'Improvement' : 'Improvement so far', pct(gain, 2), gain > 0 ? num(seed - best) + ' bytes saved' +
          (res.finished ? '' : ' – checked on whole files at the end') : 'none yet'),
      ],
      tile('Recipes tried', num(res.evaluations || 0), res.input_bytes ? 'on ' + bytes(res.input_bytes) + ' of samples' : '')));

    const unit = unitFor(Math.max(...points.map((p) => p.bytes)));
    const asTable = !!S.table.evolve;
    if (force) P.fig._key = null;
    const anew = res.resumed && res.same_samples === false
      ? ' This search worked on other samples before (other files, or another version of PuffinZip): its recipes were measured ' +
        'again on these first, so the line begins anew here.' : '';
    put(P.fig, [asTable, unit.name, asTable ? points : null, anew], () => figure('evolve',
      'The search’s own measure: the samples with the best recipe so far',
      'in ' + unit.name + ', counting what a model of your own adds to every file – lower is better; along the bottom the time ' +
      'since the start (minutes:seconds)',
      () => P.plot, () => historyTable(points),
      'The line steps down each time a changed recipe makes the content of the samples smaller – counting the bytes that a model ' +
      'of your own adds to every file it compresses. Most changes do not help and leave no trace here. This is the search’s own ' +
      'measure; at the end its best recipes are put to the test by compressing your samples as files, and only that decides.' + anew));
    // (a search that went on with other samples begins its line anew: the time axis begins there)
    if (!asTable) P.plot.update(points, now, Y.short, res.resumed && res.same_samples === false ? points[0].seconds : 0);

    // the population, generation by generation
    const gens = res.generations || [];
    if (gens.length > 1) {
      const gUnit = unitFor(Math.max(...gens.map((r) => r.worst)));
      const gTable = !!S.table.generations;
      if (force) P.gens._key = null;
      put(P.gens, [gTable, gUnit.name, gTable ? gens : null, job.params.population], () => figure('generations',
        'The population, generation by generation',
        'the content of your samples, in ' + gUnit.name + ' – lower is better; along the bottom the generation',
        () => [generationLegend(), P.genPlot], () => generationTable(gens),
        'A generation is ' + (job.params.population || '') + ' new recipes, each made from one of the population by a small change. ' +
        'A new recipe joins the population when it beats its worst member, which then leaves. The line of the best recipe ' +
        'steps down whenever a generation brings a new best; the band shows how far apart the population is. These are the ' +
        'sizes the search goes by: the content of your samples, without what a model of your own adds to every file it compresses ' +
        '(a few hundred bytes; the chart above and the result count that).' +
        (gens.length < gens[gens.length - 1].generation - gens[0].generation + 1
          ? ' Of a long search, older generations are thinned out: not every one of them is shown.' : '')));
      if (!gTable) P.genPlot.update(gens);
    } else {
      put(P.gens, null, () => null);
    }

    // who is in the population now, and the way to the best recipe
    const team = res.population || [];
    P.teamBox.hidden = !team.length;
    P.teamBox.firstChild.textContent = 'The population ' + (res.finished ? 'at the end' : 'now') + ' (' + team.length + ' recipes)';
    put(P.team, team, () => team.length && h('div', {},
      h('div', { class: 'table-wrap' }, h('table', {},
        h('thead', {}, h('tr', {}, h('th', { class: 'num', text: 'Recipe' }), h('th', { class: 'num', text: 'Bytes' }),
          h('th', { class: 'num', text: 'vs. the best' }), h('th', { class: 'num', text: 'Made in generation' }),
          h('th', { text: 'Made from' }), h('th', { text: 'What was changed' }))),
        h('tbody', {}, team.map((m, i) => h('tr', {},
          h('td', { class: 'num', text: '#' + m.id }),
          h('td', { class: 'num', text: num(m.bytes) }),
          h('td', { class: 'num', text: i ? '+' + pct(100 * (m.bytes / team[0].bytes - 1), 2) : 'the best' }),
          h('td', { class: 'num', text: String(m.born) }),
          h('td', { text: madeFrom(m) }),
          h('td', { class: 'note', text: changeText(m.note) })))))),
      h('p', { class: 'muted', text: 'The recipes the search keeps and makes new ones from, best first. A new recipe is made from one ' +
        'of them – the better of two picked at random – by a small change, or now and then by giving it models of a second one. ' +
        'Bytes: the content of your samples, which the search goes by. As a model of your own, a recipe also adds a few hundred ' +
        'bytes to every file it compresses; the result counts that.' })));

    const way = res.lineage || [];
    P.wayBox.hidden = way.length < 2;
    put(P.way, [way, res.lineage_steps], () => way.length > 1 && h('div', {},
      res.lineage_steps > way.length && h('p', { class: 'muted', text: 'The last ' + way.length + ' of ' + num(res.lineage_steps) + ' steps:' }),
      h('div', { class: 'table-wrap' }, h('table', {},
        h('thead', {}, h('tr', {}, h('th', { class: 'num', text: 'Generation' }), h('th', { class: 'num', text: 'Recipe' }),
          h('th', { text: 'What was changed' }), h('th', { class: 'num', text: 'Effect' }))),
        h('tbody', {}, way.map((step, i) => {
          const before = i ? way[i - 1] : null;
          let effect = '–';
          if (before && before.bytes && step.bytes !== null && step.bytes !== undefined) {
            const diff = 100 * (step.bytes / before.bytes - 1);
            effect = diff === 0 ? 'none' : (diff < 0 ? '−' : '+') + Math.abs(diff).toFixed(Math.abs(diff) < 0.0095 ? 3 : 2) + ' %';
          }
          return h('tr', {},
            h('td', { class: 'num', text: String(step.born) }),
            h('td', { class: 'num', text: '#' + step.id }),
            h('td', { class: 'note', text: changeText(step.note) + (step.parents.length > 1 ? ' (with models of #' + step.parents[1] + ')' : '') }),
            h('td', { class: 'num', text: effect }));
        })))),
      h('p', { class: 'muted', text: 'From a starting model to the best recipe, one change after the other. “Effect” is how much the ' +
        'content of your samples grew (+) or shrank (−) with that change; – where a step was measured on other samples.' })));

    const samples = res.samples || [];
    P.samplesBox.firstChild.textContent = 'The samples (' + samples.length + ')';
    put(P.samples, [samples, res.sizes, res.carried, real, res.saved], () => h('div', {}, h('div', { class: 'table-wrap' }, h('table', {},
      h('thead', {}, h('tr', {}, h('th', { text: 'File' }), h('th', { text: 'Kind' }), h('th', { class: 'num', text: 'Bytes used' }),
        real ? [h('th', { class: 'num', text: res.saved ? 'With your new model' : 'With the best recipe' }),
          h('th', { class: 'num', text: R.column }),
          real.versus === 'auto' && h('th', { text: 'Automatic chose' })]
          : res.sizes && h('th', { class: 'num', text: 'With the best model' }))),
      h('tbody', {}, samples.map((smp, i) => h('tr', {},
        h('td', { class: 'name', title: smp.name, text: smp.name }), h('td', { text: smp.kind }), h('td', { class: 'num', text: num(smp.size) }),
        real ? [h('td', { class: 'num' + (real.sizes[i] < real.seed_sizes[i] ? ' best' : ''), text: num(real.sizes[i]) }),
          h('td', { class: 'num' + (real.seed_sizes[i] < real.sizes[i] ? ' best' : ''), text: num(real.seed_sizes[i]) }),
          real.versus === 'auto' && h('td', { text: real.seed_models[i] })]
          : res.sizes && h('td', { class: 'num', text: num(res.sizes[i]) })))))),
    real ? h('p', { class: 'muted', text: 'Each sample compressed as a file, the way the Compress tab does it; sizes in bytes, the smaller ' +
      'one in each row is marked ◀.' + (real.tested > 1 ? ' The ' + real.tested + ' recipes that did best by the search’s own measure were ' +
        'compressed this way; the table shows the one that did best as files.' : '') +
      (real.against && real.against.length > 1 ? ' It is compared with the best of ' + listOf(real.against.map((a) => (a.kind === 'before'
        ? '“' + a.name + '” (the model this search saved before)' : a.kind === 'auto' ? 'Automatic' : '“' + a.name + '”'))) +
        ', each used for all samples.'
        : real.alternatives > 1 ? ' It is compared with the best of ' + (real.versus === 'start' ? 'the ' + real.alternatives +
          ' models the search started from' : 'Automatic and the ' + (real.alternatives - 1) + ' built-in models the search started from') +
          ', each used for all samples.' : '') +
      (res.carried ? ' A file compressed with a model of your own carries that model (' + num(res.carried) +
      ' bytes here); a sample that is a piece of a larger file is charged its share of them.' : '') })
      : res.sizes && res.carried ? h('p', { class: 'muted', text: 'The last column is the content alone. Compressed as a file of its own, each ' +
        'sample also carries the model: ' + num(res.carried) + ' bytes.' }) : null));

    P.recipeBox.hidden = !res.recipe_text;
    put(P.recipe, res.recipe_text || null, () => res.recipe_text && h('pre', { text: res.recipe_text }));

    const log = job.log || [];
    P.logBox.hidden = !log.length;
    const logKey = log.length + '|' + (log[log.length - 1] || '');
    if (P.log._key !== logKey) {
      P.log._key = logKey;
      const atEnd = P.log.scrollTop + P.log.clientHeight >= P.log.scrollHeight - 4;
      P.log.textContent = log.join('\n');
      if (atEnd) P.log.scrollTop = P.log.scrollHeight;
    }
  }

  // ---------------------------------------------------------------- tab: models

  function renderModels() {
    put($('models-list'), S.state.models, () => h('div', { class: 'table-wrap' }, h('table', {},
      h('thead', {}, h('tr', {}, h('th', { text: 'Model' }), h('th', { text: 'What it is for' }),
        h('th', { class: 'num', title: 'Measured on this computer when PuffinZip started; estimated for your own models', text: 'Speed here' }), h('th', {}))),
      h('tbody', {}, S.state.models.map((m) => h('tr', {},
        h('td', {}, h('strong', { class: 'model-name', text: m.name }), h('div', { class: 'muted', text: m.kind === 'saved' ? 'your own' : m.kind === 'auto' ? 'the default' : 'built-in' })),
        h('td', { text: m.description }),
        h('td', { class: 'num', text: m.kind === 'auto' ? 'depends on the file' : m.speed ? (m.kind === 'saved' ? 'about ' : '') + bytes(m.speed) + '/s' : '–' }),
        h('td', { class: 'actions-cell' }, m.kind === 'auto' ? null : [
          m.kind === 'saved' && S.state.engine.jit && h('button', { class: 'btn small', type: 'button', 'data-k': 'train:' + m.id, text: 'Train further',
            title: 'Search on from this model, on sample files of your choice', onclick: () => trainFurther(m) }),
          h('button', { class: 'btn small', type: 'button', 'data-k': 'bench:' + m.id, text: 'Benchmark',
            title: 'Compress files of your choice with this model and compare', onclick: () => benchmark(m) }),
          h('button', { class: 'btn small', type: 'button', 'data-k': 'details:' + m.id, text: 'Details', onclick: () => showModel(m.id) }),
          h('a', { class: 'btn small', 'data-k': 'save:' + m.id, href: m.download, download: m.name + '.json', text: 'Save as file' }),
          m.kind === 'saved' && h('button', { class: 'btn small danger', type: 'button', 'data-k': 'delete:' + m.id, text: 'Delete',
            onclick: (e) => deleteModel(m, e) }),
        ])))))));
    const d = S.modelShown;
    put($('models-details'), d, () => d && h('div', { class: 'card' },
      h('div', { class: 'result-head' }, h('h2', { text: 'Inside “' + d.name + '”' }),
        h('button', { class: 'btn small', type: 'button', text: 'Close', onclick: () => { S.modelShown = null; render(); } })),
      h('p', { class: 'muted', text: d.description }),
      h('p', {}, d.models + ' context models. ' + (d.embedded_bytes
        ? 'It adds ' + num(d.embedded_bytes) + ' bytes to every file it compresses: the recipe travels with the file, so the file can be unpacked anywhere.'
        : 'It is built in, so a compressed file only stores its number.')),
      h('pre', { text: d.text }),
      h('p', { class: 'muted', text: 'Each "model" line is one predictor and names what it looks at (for example byte(1) byte(2): the two ' +
        'bytes before; word: the letters of the current word). The mixers weigh the predictions against each other; the "apm" ' +
        'stages correct the result once more. docs/HOW_IT_WORKS.md explains this in plain words.' })));
    renderSearches();
  }

  function renderSearches() {
    const kept = S.state.searches || [];
    put($('searches-list'), kept, () => (kept.length ? h('div', { class: 'table-wrap' }, h('table', {},
      h('thead', {}, h('tr', {}, h('th', { text: 'Search' }), h('th', { class: 'num', text: 'Generation' }),
        h('th', { class: 'num', text: 'Recipes tried' }), h('th', { class: 'num', text: 'Time spent' }), h('th', { text: 'Trained on' }), h('th', {}))),
      h('tbody', {}, kept.map((k) => h('tr', {},
        h('td', {}, h('strong', { class: 'model-name', text: k.name }),
          h('div', { class: 'muted', text: k.broken ? 'cannot be continued: ' + k.broken : k.busy ? 'running now'
            : k.model ? 'its model: ' + k.model : 'no model saved yet' })),
        h('td', { class: 'num', text: k.broken ? '–' : num(k.generation) }),
        h('td', { class: 'num', text: k.broken ? '–' : num(k.evaluations) }),
        h('td', { class: 'num', text: k.broken ? '–' : secs(k.seconds) }),
        h('td', { class: 'name', title: k.broken ? '' : (k.files || []).join(', '), text: k.broken ? '' : listOf(k.files || [], 3) }),
        h('td', { class: 'actions-cell' },
          !k.broken && S.state.engine.jit && h('button', { class: 'btn small', type: 'button', 'data-k': 'continue:' + k.name, text: 'Continue',
            disabled: k.busy, title: k.busy ? 'It is running' : '', onclick: () => continueSearch(k.name) }),
          h('button', { class: 'btn small danger', type: 'button', 'data-k': 'forget:' + k.name, text: 'Delete', disabled: k.busy,
            title: k.busy ? 'It is running' : '', onclick: (e) => deleteSearch(k, e) })))))))
      : h('div', { class: 'empty', text: 'None yet. Every search started on the Evolve tab is kept here when it ends.' })));
  }

  async function showModel(id) {
    const d = await attempt(() => api('GET', '/api/models/' + encodeURIComponent(id)));
    if (!d) return;
    S.modelShown = d;
    render();
    $('models-details').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  async function deleteModel(m, event) {
    await keyReleased(event);                      // (a key that is still down would answer the question by itself)
    if (!confirm('Delete the model "' + m.name + '"? Files that were compressed with it can still be unpacked: they carry the recipe inside.')) return;
    await attempt(() => api('DELETE', '/api/models/' + encodeURIComponent(m.name)));
    if (S.modelShown && S.modelShown.id === m.id) S.modelShown = null;
    refresh();
  }

  async function addModel(file) {
    if (file.size > 250000) { say(file.name + ' is too large to be a recipe.'); return; }
    const text = await file.text();
    let name = file.name.replace(/\.json$/i, '').replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[^A-Za-z0-9]+/, '').slice(0, 40) || 'model';
    if (name === 'best') name = 'evolved';
    const made = await attempt(() => api('POST', '/api/models?name=' + encodeURIComponent(name), text, true));
    if (made) say('The recipe was added as "' + made.name + '".', 'info');
    refresh();
  }

  // ---------------------------------------------------------------- tab: files

  function renderFiles() {
    const files = S.state.files;
    put($('files-list'), files, () => (files.length ? h('div', { class: 'table-wrap' }, h('table', {},
      h('thead', {}, h('tr', {}, h('th', { text: 'File' }), h('th', { class: 'num', text: 'Size' }), h('th', { text: 'Where it comes from' }), h('th', {}))),
      h('tbody', {}, files.map((f) => h('tr', {},
        h('td', { class: 'name', title: f.name, text: f.name }),
        h('td', { class: 'num', text: bytes(f.size) }),
        h('td', { text: f.kind === 'upload' ? 'you gave it to the page' : f.note }),
        h('td', { class: 'actions-cell' },
          h('a', { class: 'btn small', 'data-k': 'download:' + f.id, href: f.download, download: f.name, text: 'Download' }),
          f.pz ? h('button', { class: 'btn small', type: 'button', 'data-k': 'use:' + f.id, text: 'Unpack', onclick: () => useIn('unpack', f.id) })
            : h('button', { class: 'btn small', type: 'button', 'data-k': 'use:' + f.id, text: 'Compress', onclick: () => useIn('compress', f.id) }),
          h('button', { class: 'btn small danger', type: 'button', 'data-k': 'remove:' + f.id, text: 'Remove', disabled: f.busy,
            title: f.busy ? 'In use by a job' : '', onclick: () => removeFile(f) })))))))
      : h('div', { class: 'empty', text: 'No files yet. Give the page a file on one of the other tabs.' })));
    const total = files.reduce((sum, f) => sum + f.size, 0);
    $('files-note').textContent = (files.length ? files.length + ' file' + (files.length > 1 ? 's' : '') + ', ' + bytes(total) + ' in total. ' : '') +
      bytes(S.state.limits.free_space) + ' are free on the disk that holds the temporary folder (' + S.state.folders.work + ').';
  }

  function useIn(kind, id) {
    S.sel[kind] = id;
    remember();
    show(kind);
  }

  const removing = new Set();          // files that are being removed or are gone: a second press asks for nothing

  async function removeFile(f) {
    if (removing.has(f.id)) return;
    removing.add(f.id);
    const done = await attempt(() => api('DELETE', '/api/files/' + f.id));
    if (done === undefined) removing.delete(f.id);         // (it did not work: it can be tried again)
    refresh();
  }

  // ---------------------------------------------------------------- the frame around the tabs

  function renderTop() {
    const engine = S.state.engine;
    const pill = $('engine');
    let text = 'engine ready';
    let cls = 'ready';
    let title = '';
    if (engine.error) {
      text = 'engine problem'; cls = 'broken'; title = engine.error;
    } else if (!engine.ready) {
      text = 'warming up…'; cls = '';
      title = 'The first start prepares the engine for this computer; that takes up to a minute, once.';
    } else if (!engine.jit) {
      text = engine.switched_off ? 'slow mode: the fast engine is switched off' : 'slow mode: Numba is missing'; cls = 'slow';
      title = engine.switched_off ? 'The setting PUFFINZIP_NO_JIT switches the fast engine off; PuffinZip is then about a thousand times slower.'
        : 'Without Numba PuffinZip is about a thousand times slower. Install it with: pip install numba';
    } else if (engine.speed) {
      text = 'engine ready · about ' + bytes(engine.speed) + ' per second';
    }
    pill.textContent = text;
    pill.className = 'pill ' + cls;
    pill.title = title;
    if (engine.error && !$('banner')._engine) {
      say('The compression engine did not start: ' + engine.error);
      $('banner')._engine = true;
    }
    for (const kind of KINDS) {
      const button = $('tab-' + kind);
      const busy = S.state.jobs.some((j) => j.kind === kind && active(j));
      const dot = button.querySelector('.dot');
      if (busy && !dot) button.append(h('span', { class: 'dot', title: 'working' }));
      if (!busy && dot) dot.remove();
    }
    const running = S.state.jobs.find((j) => j.state === 'running');
    const waiting = S.state.jobs.filter((j) => j.state === 'queued').length;
    const strip = $('working');
    const elsewhere = running && running.kind !== S.tab;
    strip.hidden = !elsewhere;
    if (elsewhere) {
      const share = running.overall !== null && running.overall !== undefined ? running.overall : running.fraction;
      put(strip, [running.id, running.title, share === null || share === undefined ? null : Math.floor(100 * share), waiting], () => [
        h('div', { class: 'grow', text: 'Working: ' + running.title + (share === null || share === undefined ? '' : ' – ' + Math.floor(100 * share) + ' %') +
          (waiting ? ' (' + waiting + ' more waiting)' : '') }),
        h('button', { class: 'btn small', type: 'button', text: 'Show', onclick: () => { S.current[running.kind] = running.id; show(running.kind); refresh(); } }),
      ]);
    }
    $('help-speed').textContent = engine.speed ? ' (this computer: about ' + bytes(engine.speed) + ' per second)' : '';
    $('help-folders').textContent = 'Temporary folder: ' + S.state.folders.work + ' · your own models are kept in: ' + S.state.folders.models +
      ' · searches that can be continued: ' + S.state.folders.searches;
  }

  function render(force) {
    if (!S.state) return;
    renderTop();
    if (S.tab === 'compress') renderCompress(force);
    else if (S.tab === 'unpack') renderUnpack();
    else if (S.tab === 'compare') renderCompare(force);
    else if (S.tab === 'evolve') renderEvolve(force);
    else if (S.tab === 'models') renderModels();
    else if (S.tab === 'files') renderFiles();
  }

  function show(tab) {
    if (!TABS.includes(tab)) tab = 'compress';
    S.tab = tab;
    for (const name of TABS) {
      const button = $('tab-' + name);
      button.setAttribute('aria-selected', String(name === tab));
      button.tabIndex = name === tab ? 0 : -1;
      $('panel-' + name).hidden = name !== tab;
    }
    if (location.hash !== '#' + tab) history.replaceState(null, '', '#' + tab);
    hideTip();
    render();
  }

  // ---------------------------------------------------------------- wiring

  for (const name of TABS) {
    const button = $('tab-' + name);
    button.addEventListener('click', () => show(name));
    button.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      const next = TABS[(TABS.indexOf(name) + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length];
      show(next);
      $('tab-' + next).focus();
    });
  }
  addEventListener('hashchange', () => show(location.hash.slice(1)));
  // a file dropped beside a drop area must not make the browser leave the page
  addEventListener('dragover', (e) => e.preventDefault());
  addEventListener('drop', (e) => e.preventDefault());
  for (const el of document.querySelectorAll('.drop')) setupDrop(el);
  for (const id of ['compress-model', 'compress-effort', 'compress-verify', 'compress-compare', 'compare-model', 'compare-auto',
    'compare-effort', 'evolve-start', 'unpack-weak']) {
    $(id).addEventListener('change', () => render());
  }
  $('evolve-what').addEventListener('change', chooseWhat);

  $('compress-go').addEventListener('click', () => {
    if (!S.sel.compress) return;
    startJob('compress', {
      file: S.sel.compress, model: $('compress-model').value || 'auto', effort: Number($('compress-effort').value),
      verify: $('compress-verify').checked, compare: $('compress-compare').checked,
    });
  });

  $('unpack-go').addEventListener('click', () => {
    const file = fileById(S.sel.unpack);
    if (!file) return;
    const weak = $('unpack-weak').checked && file.pz && file.pz.check_bytes < 4;
    startJob('unpack', { file: file.id, min_check: weak ? file.pz.check_bytes : 4 });
  });

  $('compare-go').addEventListener('click', () => {
    if (!S.sel.compare.length) return;
    const model = $('compare-model').value || 'auto';
    startJob('compare', {
      files: S.sel.compare, model, effort: Number($('compare-effort').value), also_auto: model !== 'auto' && $('compare-auto').checked,
      archivers: chosenArchivers().map((a) => a.key),
    });
  });

  $('evolve-go').addEventListener('click', async (event) => {
    const minutes = Number($('evolve-minutes').value);
    const population = Number($('evolve-population').value);
    if (!(minutes >= 0.1 && minutes <= 1440)) { say('Please give the search between 0.1 and 1440 minutes.'); return; }
    if (!Number.isInteger(population) || population < 2 || population > 256) { say('The population must be a whole number from 2 to 256.'); return; }
    if (!S.sel.evolve.length) return;
    const going = continuing();
    if (going) {
      startJob('evolve', { files: S.sel.evolve, name: going.name, minutes, population, continue: true });
      return;
    }
    const slowdown = Number($('evolve-slowdown').value);
    const seed = Number($('evolve-seed').value);
    const name = $('evolve-name').value.trim();
    if (!(slowdown >= 0 && slowdown <= 200)) { say('"May become slower by" must be between 0 and 200 percent.'); return; }
    if (!Number.isInteger(seed) || seed < 0) { say('The random seed must be a whole number, 0 or larger.'); return; }
    const start = $('evolve-start').value;
    const body = { files: S.sel.evolve, name, minutes, seed, population, slowdown: 1 + slowdown / 100, start: start ? [start] : [] };
    const there = ((S.state && S.state.searches) || []).find((k) => k.name === name);
    if (there) {
      await keyReleased(event);                    // (a key that is still down would answer the question by itself)
      if (!confirm(there.broken
        ? 'A search called "' + name + '" is kept from before, but it cannot be continued (' + there.broken + '). Start a new ' +
          'search in its place? The kept search is then replaced (a model it saved stays). Choose Cancel to keep it, or give ' +
          'the new search another name.'
        : 'A search called "' + name + '" is kept from before. Start a new search in its place? The kept search is then ' +
          'replaced (a model it saved stays). Choose Cancel to keep it: you can continue it under "What to do", or give the new ' +
          'search another name.')) return;
      body.new = true;
    }
    startJob('evolve', body);
  });

  $('models-add').addEventListener('click', () => $('models-file').click());
  $('models-file').addEventListener('change', () => {
    const file = $('models-file').files[0];
    $('models-file').value = '';
    if (file) addModel(file);
  });

  $('quit').addEventListener('click', async (event) => {
    await keyReleased(event);
    const busy = S.state && S.state.jobs.some(active);
    if (!confirm('Stop PuffinZip?' + (busy ? ' The job that is running will be stopped.' : '') +
      ' The files kept by this page are removed - download what you want to keep first.')) return;
    try {
      await api('POST', '/api/shutdown');
      try { localStorage.removeItem('pz.token'); } catch (err) { /* nothing was kept */ }
      trouble('quit');
    } catch (err) {
      say(err.message);
    }
  });

  show(location.hash.slice(1) || 'compress');
  signIn().then(refresh);
}());
