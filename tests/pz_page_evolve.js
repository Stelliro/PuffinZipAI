// The Evolve tab of "puffinzip web" in a real browser: a search and its generations, the search continued, and a model
// of one's own on the Models and Compare tabs ("Train further", "Benchmark").  Run by tests/test_pz_webui.py where
// Node.js, Playwright and the compiled kernel are there; by hand:  node tests/pz_page_evolve.js LINK FILE FILE ...
// (LINK: what "puffinzip web" prints; the files are the samples, at least two of a few kilobytes each)
const { chromium } = require('playwright');

const [LINK, ...FILES] = process.argv.slice(2);
let failed = 0;
function check(what, ok, extra) {
  console.log((ok ? 'ok   ' : 'FAIL ') + what + (extra !== undefined ? '  [' + String(extra).slice(0, 300) + ']' : ''));
  if (!ok) failed += 1;
}
const head = (page) => page.evaluate(() => { const h2 = document.querySelector('#evolve-result .result-head h2'); return h2 ? h2.textContent : ''; });
// the figure of the generations, and the numbers in a column of its table view
const generations = (page) => page.locator('#evolve-result figure').filter({ has: page.locator('.legend') });
const column = (page, n) => page.evaluate((i) => [...document.querySelectorAll('#evolve-result figure table tbody tr')]
  .filter((r) => r.closest('figure').querySelector('.fig-title').textContent.startsWith('The population'))
  .map((r) => Number(r.cells[i].textContent.replace(/,/g, ''))), n);

(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1180, height: 900 } })).newPage();
  const problems = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') problems.push('console.' + m.type() + ': ' + m.text()); });
  page.on('pageerror', (e) => problems.push('pageerror: ' + e.message));
  page.on('response', (r) => { if (r.status() >= 400) problems.push('http ' + r.status() + ': ' + r.request().method() + ' ' + new URL(r.url()).pathname); });
  const asked = [];
  let answer = true;                                             // (what a question is answered with: OK, or Cancel)
  page.on('dialog', async (d) => { asked.push(d.message()); if (answer) await d.accept(); else await d.dismiss(); });
  await page.goto(LINK);
  await page.waitForSelector('#engine.ready', { timeout: 300000 });
  const token = await page.evaluate(() => localStorage.getItem('pz.token'));
  const get = (path) => page.evaluate(async ([tok, p]) => (await fetch(p, { headers: { 'X-PuffinZip-Token': tok } })).json(), [token, path]);
  const lastSearch = async () => {
    const jobs = (await get('/api/state')).jobs.filter((j) => j.kind === 'evolve');
    return get('/api/jobs/' + jobs[jobs.length - 1].id);
  };

  // ---- a new search
  await page.click('#tab-evolve');
  await page.setInputFiles('#panel-evolve input[type=file]', FILES);
  await page.waitForFunction(() => !document.querySelector('#evolve-go').disabled, null, { timeout: 60000 });
  check('a new search is what the tab offers first', (await page.$eval('#evolve-what', (s) => s.value)) === '');
  await page.fill('#evolve-name', 'page-test');
  await page.fill('#evolve-minutes', '0.25');
  await page.fill('#evolve-population', '4');
  await page.click('#evolve-go');
  await page.waitForFunction(() => document.querySelector('#evolve-result figure .legend') && document.querySelector('#evolve-go').disabled,
    null, { timeout: 120000 });
  check('the chart of the generations is drawn while the search runs', await generations(page).locator('path.series').count() === 2);
  await page.waitForFunction(() => { const h2 = document.querySelector('#evolve-result .result-head h2');
    return h2 && !h2.textContent.startsWith('The search so far') && !document.querySelector('#evolve-go').disabled; }, null, { timeout: 300000 });
  const first = await lastSearch();
  check('the search has ended and is kept', first.state === 'done' && first.result.kept && first.result.kept.name === 'page-test',
    JSON.stringify(first.result.kept));
  check('... and the page offers to continue it', await page.locator('#evolve-result button', { hasText: 'Continue this search' }).count() === 1);
  const fig = generations(page);
  check('legend, band, best and average', await fig.locator('.legend-item').count() === 3 && await fig.locator('path.band').count() === 1 &&
    await fig.locator('path.series.quiet').count() === 1);
  // the tip: with the mouse, and with the arrow keys
  const plot = fig.locator('.plot');
  await plot.scrollIntoViewIfNeeded();
  const box = await plot.boundingBox();
  await page.mouse.move(box.x + box.width * 0.4, box.y + 110);
  await page.waitForTimeout(150);
  const tip = () => page.evaluate(() => { const t = document.querySelector('#tip'); return t && !t.hidden ? t.textContent : null; });
  check('pointing at the chart shows a generation', /^Generation \d+best /.test(await tip() || ''), await tip());
  await page.mouse.move(2, 2);
  await plot.focus();
  const shown = async () => { const m = /^Generation (\d+)/.exec((await tip()) || ''); return m ? Number(m[1]) : null; };
  await page.keyboard.press('ArrowLeft');
  const g1 = await shown();
  await page.keyboard.press('ArrowLeft');
  const g2 = await shown();
  check('the arrow keys step through the generations', g1 > 0 && g2 === g1 - 1, g1 + ' then ' + g2);
  await page.keyboard.press('Escape');
  check('Escape hides the tip', (await tip()) === null);
  // the same numbers as a table: the best never gets worse
  await fig.locator('button', { hasText: 'Show as a table' }).click();
  const best = await column(page, 2);
  check('the table view of the generations', best.length === first.result.generations.length && best.length > 2, best.length);
  check('... where the best recipe never gets worse', best.every((b, i) => !i || b <= best[i - 1]), best.slice(0, 12).join());
  await page.locator('#evolve-result figure button', { hasText: 'Show the chart' }).click();
  for (const summary of await page.$$('#evolve-result details > summary')) {
    const text = await summary.textContent();
    if (text.startsWith('The population') || text.startsWith('How the best')) await summary.click();
  }
  const rowsIn = (title) => page.evaluate((t) => {
    const d = [...document.querySelectorAll('#evolve-result details')].find((x) => !x.hidden && x.querySelector('summary').textContent.startsWith(t));
    return d ? d.querySelectorAll('tbody tr').length : -1;
  }, title);
  check('the population at the end', (await rowsIn('The population at the end')) === first.result.population.length, await rowsIn('The population'));
  if (first.result.lineage.length > 1) {
    check('the way to the best recipe', (await rowsIn('How the best recipe came about')) === first.result.lineage.length);
  }

  // ---- the search continued, with the same files
  await page.locator('#evolve-result button', { hasText: 'Continue this search' }).click();
  check('"Continue this search" chooses it under "What to do"', (await page.$eval('#evolve-what', (s) => s.value)) === 'continue:page-test');
  check('... hides what a continued search keeps as it was', await page.evaluate(() => ['evolve-name-row', 'evolve-start-row', 'evolve-options']
    .every((id) => document.getElementById(id).hidden)));
  check('... keeps its population', (await page.$eval('#evolve-population', (e) => e.value)) === '4');
  check('... and the button says what it does', (await page.$eval('#evolve-go', (b) => b.textContent)) === 'Continue the search');
  const focused = () => page.evaluate(() => document.activeElement && document.activeElement.id);
  check('... and puts the focus there', (await focused()) === 'evolve-what', await focused());
  await page.fill('#evolve-minutes', '0.15');
  await page.click('#evolve-go');
  await page.waitForFunction(() => { const h2 = document.querySelector('#evolve-result .result-head h2'); return h2 && h2.textContent === 'The search so far (continued)'; },
    null, { timeout: 120000 });
  // (while it runs, its choice under "What to do" is disabled - and stays chosen: it is the one being continued)
  await page.waitForFunction(() => { const o = [...document.querySelectorAll('#evolve-what option')].find((x) => x.value === 'continue:page-test');
    return o && o.disabled; }, null, { timeout: 60000 });
  check('"What to do" stays on the search while it runs', (await page.$eval('#evolve-what', (s) => s.value)) === 'continue:page-test');
  await page.waitForFunction(() => { const h2 = document.querySelector('#evolve-result .result-head h2');
    return h2 && !h2.textContent.startsWith('The search so far') && !document.querySelector('#evolve-go').disabled; }, null, { timeout: 300000 });
  const more = await lastSearch();
  const res = more.result;
  check('it went on where it stopped', more.state === 'done' && res.resumed && res.same_samples === true &&
    res.evaluations > first.result.evaluations && res.generations[0].generation === 0 &&
    res.generations.length > first.result.generations.length, JSON.stringify([res.resumed, res.same_samples, res.evaluations]));
  check('... its chart of the best so far never steps up', res.history.every((p, i) => !i || p.bytes <= res.history[i - 1].bytes),
    res.history.map((p) => p.bytes).join());
  check('... "What to do" is still on it when it has ended', (await page.$eval('#evolve-what', (s) => s.value)) === 'continue:page-test');
  check('... and the page offers to continue it again', await page.locator('#evolve-result button', { hasText: 'Continue this search' }).count() === 1);

  // ---- a model of one's own on the Models tab: Train further, Benchmark
  let state = await get('/api/state');
  if (!state.models.some((m) => m.kind === 'saved')) {          // (the search found nothing better: a model of one's own all the same)
    await page.evaluate(async (tok) => {
      const s = await (await fetch('/api/state', { headers: { 'X-PuffinZip-Token': tok } })).json();
      const text = await (await fetch(s.models.find((x) => x.id === 'tiny').download)).text();
      await fetch('/api/models?name=mine', { method: 'POST', headers: { 'X-PuffinZip-Token': tok }, body: text });
    }, token);
    state = await get('/api/state');
  }
  const mine = state.models.find((m) => m.kind === 'saved');
  await page.click('#tab-models');
  const named = (name) => page.locator('#models-list tbody tr').filter({ has: page.locator('.model-name', { hasText: new RegExp('^' + name + '$') }) });
  await named(mine.name).waitFor({ timeout: 15000 });
  await page.waitForSelector('#searches-list tbody tr', { timeout: 15000 });
  check('the kept search is listed with "Continue" and "Delete"', await page.locator('#searches-list tbody tr', { hasText: 'page-test' }).locator('button').count() === 2);
  check('a model of one\'s own can be trained further and benchmarked', await named(mine.name).locator('button', { hasText: 'Train further' }).count() === 1 &&
    await named(mine.name).locator('button', { hasText: 'Benchmark' }).count() === 1);
  check('a built-in model can be benchmarked, not trained', await named('tiny').locator('button', { hasText: 'Benchmark' }).count() === 1 &&
    await named('tiny').locator('button', { hasText: 'Train further' }).count() === 0);
  await named(mine.name).locator('button', { hasText: 'Benchmark' }).click();
  check('"Benchmark" opens Compare with the model, and Automatic beside it', (await page.$eval('#compare-model', (s) => s.value)) === mine.id &&
    await page.$eval('#compare-auto', (c) => c.checked));
  check('... and puts the focus on choosing the files', (await focused()) === 'compare-drop', await focused());
  await page.setInputFiles('#panel-compare input[type=file]', FILES.slice(0, 2));
  await page.waitForFunction(() => !document.querySelector('#compare-go').disabled, null, { timeout: 60000 });
  await page.click('#compare-go');
  await page.waitForFunction(() => { const h2 = document.querySelector('#compare-result .result-head h2'); return h2 && h2.textContent === 'Results'; },
    null, { timeout: 300000 });
  const columns = await page.$$eval('#compare-result thead th', (t) => t.map((e) => e.textContent));
  check('... and the result has a column for each', columns.includes('PuffinZip with “' + mine.name + '”') && columns.includes('PuffinZip Automatic'), columns.join(' | '));
  await page.click('#tab-models');
  await named(mine.name).locator('button', { hasText: 'Train further' }).click();
  const what = await page.$eval('#evolve-what', (s) => s.value);
  const start = await page.$eval('#evolve-start', (s) => s.value);
  const kept = (await get('/api/searches')).searches.find((k) => k.model === mine.name);
  check('"Train further" continues the search that made the model, or starts a new one from it',
    kept ? what === 'continue:' + kept.name : what === '' && start === mine.id && (await page.$eval('#evolve-name', (e) => e.value)) === mine.name + '-more',
    what + ' / ' + start);
  check('... and puts the focus there', (await focused()) === (kept ? 'evolve-what' : 'evolve-start'), await focused());

  // ---- a kept search deleted
  await page.click('#tab-models');
  asked.length = 0;
  await page.locator('#searches-list tbody tr', { hasText: 'page-test' }).locator('button', { hasText: 'Delete' }).click();
  await page.waitForFunction(() => !document.querySelector('#searches-list tbody'), null, { timeout: 15000 });
  check('"Delete" asks first, then the search is gone', asked.length === 1 && asked[0].startsWith('Delete the kept search "page-test"'), asked.join(' | '));
  check('... and the model stays', (await get('/api/state')).models.some((m) => m.id === mine.id));
  await page.click('#tab-evolve');
  check('... and the Evolve tab no longer offers to continue it', await page.locator('#evolve-result .result-head h2').count() === 1 &&
    await page.locator('#evolve-result button', { hasText: 'Continue this search' }).count() === 0);
  await page.click('#tab-models');
  await page.evaluate(async ([tok, n]) => fetch('/api/models/' + n, { method: 'DELETE', headers: { 'X-PuffinZip-Token': tok } }), [token, mine.name]);

  // ---- a kept search that cannot be continued still has its name: a new search of that name is asked about first
  if (process.env.PZ_SEARCHES) {
    const fs = require('fs');
    fs.mkdirSync(process.env.PZ_SEARCHES, { recursive: true });
    fs.writeFileSync(require('path').join(process.env.PZ_SEARCHES, 'broken-one.json'), '{"format": "puffinzip-search", "version": 1}');
    const row = page.locator('#searches-list tbody tr', { hasText: 'broken-one' });
    await row.waitFor({ timeout: 15000 });
    check('a kept search that cannot be used is listed, with "Delete" only', await row.locator('button').count() === 1 &&
      (await row.textContent()).includes('cannot be continued'), await row.textContent());
    await page.click('#tab-evolve');
    await page.selectOption('#evolve-what', '');
    await page.fill('#evolve-name', 'broken-one');
    await page.waitForFunction(() => !document.querySelector('#evolve-go').disabled, null, { timeout: 15000 });
    const jobs = (await get('/api/state')).jobs.length;
    asked.length = 0;
    answer = false;
    await page.click('#evolve-go');
    for (let i = 0; i < 100 && !asked.length; i += 1) await page.waitForTimeout(50);
    answer = true;
    check('... a new search of its name is asked about first', asked.length === 1 &&
      asked[0].startsWith('A search called "broken-one" is kept from before, but it cannot be continued'), asked.join(' | '));
    check('... and Cancel starts nothing', (await get('/api/state')).jobs.length === jobs);
    await page.evaluate(async (tok) => fetch('/api/searches/broken-one', { method: 'DELETE', headers: { 'X-PuffinZip-Token': tok } }), token);
  }

  check('no errors in the page and no failed requests', problems.length === 0, problems.join(' | '));
  await browser.close();
  console.log(failed ? failed + ' checks FAILED' : 'all checks passed');
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });
