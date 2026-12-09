import assert from 'node:assert/strict';
import { availableFormats, releaseModels, resolveModel, settings, weightFormat } from '../web/config.mjs';
assert.equal(settings({ maxNew: 999, temperature: -1 }).maxNew, 256);
assert.equal(settings({ temperature: -1 }).temperature, 0);
assert.equal(settings({ recall: true, semanticRecall: true }).semanticRecall, undefined);
assert.equal(settings({ model: 'v2-logic', format: 'f16' }).model, 'v2-logic');
assert.equal(settings({ model: 'v2-logic', format: 'f16' }).format, 'f16');
assert.equal(settings({ model: '../bad', format: 'bad' }).model, '');
assert.equal(settings({ model: '../bad', format: 'bad' }).format, '');

const web = { default: 'q4', formats: { q4: {}, q8: {}, f16: {} } };
const v2 = {
  version: '2.0.0',
  defaultModel: 'v2',
  default: 'q4',
  models: {
    v2: { name: 'Franok 2', role: 'General EN/TR', default: 'q4', formats: { q4: {}, q8: {}, f16: {} } },
    'v2-logic': { name: 'Franok 2 Logic', role: 'Math, logic, CS', default: 'q4', formats: { q4: {}, q8: {}, f16: {} } },
  },
};
const cases = [
  ['native release default q8', { ...web, native: true, default: 'q8' }, undefined, undefined, 'q8'],
  ['native release without default', { ...web, native: true }, undefined, undefined, 'q4'],
  ['native release explicit f16', { ...v2, native: true }, 'v2-logic', 'f16', 'f16'],
  ['web ignores f16 request', v2, 'v2', 'f16', 'q4'],
  ['web allows explicit q8', v2, 'v2', 'q8', 'q8'],
  ['web defaults to q4', web, undefined, undefined, 'q4'],
  ['no q8 in formats', { default: 'q4', formats: { q4: {} } }, undefined, 'q8', 'q4'],
  ['empty release', {}, undefined, undefined, 'q4'],
];
for (const [name, release, modelId, requested, want] of cases) {
  assert.equal(weightFormat(release, modelId, requested), want, name);
}
// The unchanged worker still sends the former four-argument call.
assert.equal(weightFormat(v2, null, 'v2', 'q8'), 'q8');
assert.deepEqual(availableFormats(v2, 'v2'), ['q4', 'q8']);
assert.deepEqual(availableFormats({ ...v2, native: true }, 'v2-logic'), ['q4', 'q8', 'f16']);
assert.equal(releaseModels(v2).length, 2);
assert.equal(resolveModel(v2, 'v2-logic').role, 'Math, logic, CS');
assert.equal(resolveModel(v2, 'unknown').id, 'v2');
console.log('config ok (' + cases.length + ' cases)');
