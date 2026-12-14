import type { MaterialPreset } from './types';
export const SHADER_COMPLEXITY: Record<MaterialPreset, number> = { gem: 5, 'sheer-fabric': 4, gold: 3 };
export function applyPresetShader(preset: MaterialPreset, shader: { fragmentShader: string; uniforms: Record<string, { value: unknown }> }): void {
  shader.uniforms.hfTime = { value: 0 };
  shader.uniforms.hfEffectStrength = { value: 1 };
  const declarations = /* glsl */ `
    uniform float hfTime;
    uniform float hfEffectStrength;
    varying vec3 vViewPosition;
  `;
  let effect = '';
  switch (preset) {
    case 'gem':
      effect = /* glsl */ `
        vec3 hfN = normalize(normal);
        vec3 hfV = normalize(vViewPosition);
        float hfFresnel = pow(1.0 - max(dot(hfN, hfV), 0.0), 3.0);
        vec3 hfSpectral = 0.5 + 0.5 * cos(vec3(0.0, 2.1, 4.2) + hfFresnel * 5.0 + hfTime * 0.08);
        outgoingLight = mix(outgoingLight, outgoingLight * (0.72 + 0.48 * hfSpectral), hfEffectStrength * 0.58);
        outgoingLight += hfSpectral * hfFresnel * hfEffectStrength * 0.16;
      `;
      break;
    case 'sheer-fabric':
      effect = /* glsl */ `
        vec2 hfUv = vUv * vec2(180.0, 120.0);
        float hfWarp = 0.5 + 0.5 * sin(hfUv.x + 0.35 * sin(hfUv.y));
        float hfWeft = 0.5 + 0.5 * sin(hfUv.y + 0.35 * sin(hfUv.x));
        float hfWeave = mix(hfWarp, hfWeft, 0.5);
        diffuseColor.a *= mix(0.78, 1.0, hfWeave) * mix(1.0, 0.86, hfEffectStrength);
        outgoingLight *= mix(0.94, 1.04, hfWeave);
      `;
      break;
    case 'gold':
      effect = /* glsl */ `
        float hfBrush = 0.5 + 0.5 * sin(vViewPosition.y * 145.0 + hfTime * 0.025);
        vec3 hfGoldTint = vec3(1.0, 0.78, 0.38);
        outgoingLight = mix(outgoingLight, outgoingLight * hfGoldTint * (0.94 + 0.06 * hfBrush), hfEffectStrength * 0.32);
      `;
      break;
  }
  shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `#include <common>\n${declarations}`);
  shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `${effect}\n#include <opaque_fragment>`);
}
