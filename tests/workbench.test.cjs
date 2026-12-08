const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const { readSSE } = require('../web/sse.js');

test('seven consecutive turns retain at most ten messages and relaxation sends authorization', async () => {
  const elements = new Map();
  const element = () => ({ value: '', options: [], children: [], classList: { add() {}, remove() {}, toggle() {} },
    append(child) { this.children.push(child); }, prepend() {} });
  const document = { getElementById(id) {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  }, createElement: element, querySelectorAll: () => [] };
  const calls = [];
  let id = 0;
  const result = () => ({ task_id: String(++id), ir: { name: 'test' }, solution: { status: 'optimal', values: {} }, verification: {} });
  const fetch = async (url, options = {}) => {
    calls.push({url, ...options});
    if (url === '/scenarios') return new Response('[]');
    if (url === '/demo/status') return new Response('{"public_mode":false}');
    if (url === '/analyze') return new Response('data: ' + JSON.stringify({ stage: 'result', ...result() }) + '\n\n');
    if (url.endsWith('/relax')) return new Response(JSON.stringify(result()));
    throw new Error('Unexpected endpoint');
  };
  const context = vm.createContext({document, fetch, readSSE, console, Plotly: { purge() {}, newPlot() {} }});
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8'), context);
  await new Promise(resolve => setImmediate(resolve));
  document.getElementById('question').value = 'test';
  document.getElementById('access-code').value = 'test-code';
  await document.getElementById('run').onclick();
  for (let turn = 0; turn < 6; turn++) await document.getElementById('followup').onclick();
  const histories = calls.filter(call => call.url === '/analyze').map(call => JSON.parse(call.body).history);
  assert.deepEqual(histories.map(history => history.length), [0, 2, 4, 6, 8, 10, 10]);
  document.getElementById('relax-ids').value = 'budget';
  await document.getElementById('relax').onclick();
  const relaxed = JSON.parse(calls.find(call => call.url.endsWith('/relax')).body);
  assert.equal(relaxed.access_code, 'test-code');
  assert.equal(document.getElementById('relax').disabled, false);
});
