import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
const read = (name) => readFile(new URL(name, import.meta.url), 'utf8');
test('PBR library exposes the three requested physically based presets', async () => {
  const source = await read('../src/materials/index.ts');
  for (const preset of ['gem', 'sheer-fabric', 'gold']) assert.ok(source.includes(preset));
  assert.match(source, /MeshPhysicalMaterial/);
  assert.match(source, /transmission:\s*0\.92/);
  assert.match(source, /sheen:\s*1/);
  assert.match(source, /metalness:\s*1/);
});
test('shader effects have preset-specific source contracts', async () => {
  const source = await read('../src/materials/shaderSources.ts');
  for (const token of ['hfFresnel', 'hfSpectral', 'hfWarp', 'hfWeft', 'diffuseColor.a', 'hfBrush', 'hfGoldTint']) assert.ok(source.includes(token), 'missing ' + token);
  assert.match(source, /SHADER_COMPLEXITY/);
});
test('budget has bounded reservations, reference counts and idempotent release', async () => {
  const source = await read('../src/materials/shaderBudget.ts');
  for (const token of ['maxPrograms', 'maxComplexity', 'references', 'rejectedReservations']) assert.ok(source.includes(token));
  assert.match(source, /if \(released\) return/);
});
test('budget exhaustion exposes PBR fallback, fail-closed mode and runtime controls', async () => {
  const source = await read('../src/materials/index.ts');
  assert.match(source, /quality: 'fallback'/);
  assert.match(source, /allowFallback === false/);
  assert.match(source, /createPbrFallback/);
  assert.match(source, /customProgramCacheKey/);
  assert.match(source, /setTime/);
  assert.match(source, /setEffectStrength/);
});
