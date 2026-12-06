// The keyboard on the page of "puffinzip web", in a real browser: a key that is held down, and where the
// keyboard is after a list has been rebuilt.  Run by tests/test_pz_webui.py where Node.js and Playwright are
// installed; by hand:  node tests/pz_page_keys.js LINK FILE FILE FILE   (LINK: what "puffinzip web" prints)
const { chromium } = require('playwright');

const [LINK, ...FILES] = process.argv.slice(2);
let failed = 0;
function check(what, ok, extra) {
  console.log((ok ? 'ok   ' : 'FAIL ') + what + (extra !== undefined ? '  [' + String(extra).slice(0, 300) + ']' : ''));
  if (!ok) failed += 1;
}
const where = (page) => page.evaluate(() => {
  const a = document.activeElement;
  if (!a || a === document.body) return 'BODY (the keyboard is nowhere)';
  const row = a.closest('tr') || a.closest('.file-row');
  const of = row ? (row.cells ? row.cells[0].innerText.split('\n')[0] : row.querySelector('.name').textContent) : '';
  return a.tagName + (a.id ? '#' + a.id : '') + ' "' + (a.getAttribute('aria-label') || a.textContent).slice(0, 60) + '"' +
    (of ? ' in the row of "' + of + '"' : '');
});
// a key that is held down: after the first press the keyboard repeats it about 30 times a second
async function hold(page, key, ms) {
  await page.keyboard.down(key);
  for (let t = 0; t < ms; t += 33) { await page.waitForTimeout(33); await page.keyboard.down(key); }
}

(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1100, height: 900 } })).newPage();
  const problems = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') problems.push('console.' + m.type() + ': ' + m.text()); });
  page.on('pageerror', (e) => problems.push('pageerror: ' + e.message));
  page.on('response', (r) => { if (r.status() >= 400) problems.push('http ' + r.status() + ': ' + r.request().method() + ' ' + new URL(r.url()).pathname); });
  const asked = [];
  let answer = 'accept';
  page.on('dialog', async (d) => { asked.push(Date.now()); if (answer === 'accept') await d.accept(); else await d.dismiss(); });
  await page.goto(LINK);
  await page.waitForSelector('#engine.ready, #engine.slow', { timeout: 180000 });
  const token = await page.evaluate(() => localStorage.getItem('pz.token'));
  const api = (method, path, body) => page.evaluate(async ([tok, m, p, b]) => (await fetch(p, { method: m, headers: { 'X-PuffinZip-Token': tok }, body: b })).status,
    [token, method, path, body]);
  const model = (name) => page.evaluate(async ([tok, n]) => {
    const state = await (await fetch('/api/state', { headers: { 'X-PuffinZip-Token': tok } })).json();
    const text = await (await fetch(state.models.find((x) => x.id === 'tiny').download)).text();
    return (await fetch('/api/models?name=' + n, { method: 'POST', headers: { 'X-PuffinZip-Token': tok }, body: text })).status;
  }, [token, name]);
  const rows = (list, n) => page.waitForFunction(([sel, count]) => document.querySelectorAll(sel).length === count, [list, n], { timeout: 15000 });

  // ---- the Files list
  for (let i = 0; i < 9; i += 1) await api('POST', '/api/files?name=file-' + i + '.txt', ('line ' + i + '\n').repeat(200));
  await page.click('#tab-files');
  await rows('#files-list tbody tr', 9);
  const names = () => page.evaluate(() => [...document.querySelectorAll('#files-list tbody tr')].map((r) => r.cells[0].innerText));
  const remove = (n) => page.locator('#files-list tbody tr').nth(n).locator('button', { hasText: 'Remove' });
  const first = await names();
  await remove(0).focus();
  await page.keyboard.press('Enter');
  await rows('#files-list tbody tr', 8);
  check('Enter on "Remove" removes that file', (await names()).join() === first.slice(1).join());
  check('... and the keyboard is on "Remove" of the file that took its place', (await where(page)) === 'BUTTON "Remove" in the row of "' + first[1] + '"', await where(page));
  await hold(page, 'Enter', 700);
  await page.keyboard.up('Enter');
  await page.waitForTimeout(700);
  check('Enter held for 0.7 s on "Remove" removes one file, not the list', (await names()).length === 7, (await names()).length + ' left');
  check('... and the keyboard is on the next one', (await where(page)) === 'BUTTON "Remove" in the row of "' + first[2] + '"', await where(page));
  // the list changes because of something elsewhere: the keyboard stays with its file
  const mine = (await names())[3];
  await remove(3).focus();
  const top = await page.evaluate(async (tok) => (await (await fetch('/api/state', { headers: { 'X-PuffinZip-Token': tok } })).json()).files[0].id, token);
  await api('DELETE', '/api/files/' + top);
  await api('POST', '/api/files?name=another.txt', 'new\n'.repeat(100));
  await page.waitForFunction(() => [...document.querySelectorAll('#files-list tbody tr')].some((r) => r.cells[0].innerText === 'another.txt'), null, { timeout: 15000 });
  check('a file removed and one added elsewhere: the keyboard stays on "Remove" of the same file', (await where(page)) === 'BUTTON "Remove" in the row of "' + mine + '"', await where(page));
  const before = (await names()).length;
  await hold(page, ' ', 500);
  await page.keyboard.up(' ');
  await rows('#files-list tbody tr', before - 1);
  await page.waitForTimeout(500);
  check('Space held and let go removes one file', (await names()).length === before - 1, (await names()).length + ' left of ' + before);
  for (let left = (await names()).length; left > 0; left -= 1) {
    await remove(0).focus();
    await page.keyboard.press('Enter');
    await rows('#files-list tbody tr', left - 1);
  }
  check('the last file removed: the keyboard is on the tab, not nowhere', (await where(page)) === 'BUTTON#tab-files "Files"', await where(page));

  // ---- the files chosen for a comparison: the little crosses
  await page.click('#tab-compare');
  await page.setInputFiles('#panel-compare input[type=file]', FILES);
  await rows('#compare-files .file-row:not(.sending)', FILES.length);
  const chosen = () => page.evaluate(() => [...document.querySelectorAll('#compare-files .file-row .name')].map((n) => n.textContent));
  const c0 = await chosen();
  await page.locator('#compare-files .file-row button').nth(0).focus();
  await hold(page, 'Enter', 700);
  await page.keyboard.up('Enter');
  await page.waitForTimeout(500);
  check('Enter held on the cross of a chosen file takes one file away', (await chosen()).join() === c0.slice(1).join(), (await chosen()).join());
  check('... and the keyboard is on the cross of the next one', (await where(page)) === 'BUTTON "Remove ' + c0[1] + '" in the row of "' + c0[1] + '"', await where(page));

  // ---- the Models list
  check('two models added', (await model('zeta')) === 201 && (await model('beta')) === 201);
  await page.click('#tab-models');
  const listed = (name, there) => page.waitForFunction(([n, want]) => [...document.querySelectorAll('#models-list tbody tr')].some((r) => r.cells[0].innerText.startsWith(n)) === want,
    [name, there], { timeout: 15000 });
  await listed('zeta', true);
  const models = () => page.evaluate(() => [...document.querySelectorAll('#models-list tbody tr')].map((r) => r.cells[0].innerText.split('\n')[0]));
  const del = (name) => page.locator('#models-list tbody tr', { hasText: name }).locator('button', { hasText: 'Delete' });
  await del('zeta').focus();
  await model('alpha');
  await listed('alpha', true);
  check('a model saved meanwhile: the keyboard stays on "Delete" of the same model', (await where(page)) === 'BUTTON "Delete" in the row of "zeta"', await where(page));
  // a key that is held down must not answer "Delete the model?" by itself
  answer = 'dismiss';
  let t0 = Date.now();
  await hold(page, 'Enter', 800);
  check('while Enter is held on "Delete", the question is not asked', asked.length === 0, asked.length);
  check('... and nothing is deleted', (await models()).includes('zeta'));
  await page.keyboard.up('Enter');
  await page.waitForTimeout(500);
  check('the question comes when the key is let go', asked.length === 1 && asked[0] - t0 >= 800, asked.map((at) => at - t0));
  check('... "Cancel" keeps the model, and the keyboard where it was', (await models()).includes('zeta') && (await where(page)) === 'BUTTON "Delete" in the row of "zeta"', await where(page));
  // with the mouse the question comes at once; "OK" deletes, and the keyboard goes to a model that is still there
  answer = 'accept';
  asked.length = 0;
  await del('beta').click();
  await listed('beta', false);
  check('a click on "Delete" asks once and deletes that model only', asked.length === 1 && (await models()).includes('zeta') && (await models()).includes('alpha'), (await models()).join());
  check('... and the keyboard is on "Delete" of a model that is still there', /^BUTTON "Delete" in the row of "(alpha|zeta)"$/.test(await where(page)), await where(page));
  asked.length = 0;
  await del('zeta').focus();
  await page.keyboard.press('Enter');
  await listed('zeta', false);
  check('Enter pressed and let go on "Delete" asks once and deletes', asked.length === 1);
  await api('DELETE', '/api/models/alpha');

  // ---- Quit
  answer = 'dismiss';
  asked.length = 0;
  await page.focus('#quit');
  t0 = Date.now();
  await hold(page, 'Enter', 600);
  check('while Enter is held on "Quit", the question is not asked', asked.length === 0);
  await page.keyboard.up('Enter');
  await page.waitForTimeout(500);
  check('... it comes when the key is let go, and "Cancel" leaves PuffinZip running', asked.length === 1 && asked[0] - t0 >= 600 && (await api('GET', '/api/state')) === 200, asked.length);

  // ---- the ordinary use of the keyboard
  await page.focus('#tab-compress');
  await page.keyboard.press('ArrowRight');
  check('the arrow keys move between the tabs', (await where(page)) === 'BUTTON#tab-unpack "Unpack"', await where(page));
  await page.focus('#tab-help');
  await page.keyboard.press('Enter');
  check('Enter opens a tab', await page.evaluate(() => !document.getElementById('panel-help').hidden));
  await page.focus('#tab-models');
  await page.keyboard.press(' ');
  check('Space opens a tab', await page.evaluate(() => !document.getElementById('panel-models').hidden));
  await page.click('#tab-evolve');
  await page.focus('#panel-evolve details.options > summary');
  await hold(page, 'Enter', 500);
  await page.keyboard.up('Enter');
  check('Enter held on "Options" opens them once', await page.evaluate(() => document.querySelector('#panel-evolve details.options').open));

  console.log(problems.length ? 'PROBLEMS:\n' + problems.join('\n') : 'no page errors');
  console.log(failed || problems.length ? 'SOMETHING IS WRONG' : 'all checks passed');
  await browser.close();
  process.exit(failed || problems.length ? 1 : 0);
})().catch((e) => { console.error('FAILED', e); process.exit(1); });
