# ARGUS Avatar Rig Install

Author: Zachary Dakota Hulse

- Persona: ARGUS, Worker 11/12 — Monitoring & Watch.
- Scope: this branch and this persona only.
- Rig template: `heavenzfire.humanoid.rig.v1`.
- Skeleton: root/pelvis, two spine segments, chest, neck, head; bilateral clavicles, shoulders, elbows, wrists, hips, knees, ankles, toes.
- Hands: palm and wrist articulation; thumb and all four fingers with three articulated segments; explicit knuckle-control aliases; independent open, grip, and point states.
- Face: jaw, lips, cheeks, brows, eyelids, eye gaze, blink, and expression blendshape controls.
- Joint rotations and face controls have explicit hard limits. The neutral pose is initialized and validated.
- Movement action interface: walk, turn, reach, gesture, speak, express.
- No voice, likeness, identity, or authorization fields are defined or modified by this rig layer.
- No shared avatar class or other persona is modified.

## Binding status

The repository search found no ARGUS-specific skinned mesh, GLB/GLTF, FBX, or other surface asset to bind. This install adds the persona-isolated skeleton and runtime control state, not a verified vertex-weighted mesh binding. The pelvis coordinate is a neutral reference point, not a measured center of mass. A real surface bind, mass-balance calculation, and visual movement validation remain blocked on the actual ARGUS mesh asset and renderer entry point.

## Age-state and rights isolation

Young Steve and mature Steve remain separate identities/age-states. This change does not instantiate, modify, merge, or authorize either state. No Steve voice/likeness permission or lock is changed here. No Jobs audio, embeddings, voice models, or likeness assets are read or generated.

## Acceptance

Run:

```bash
python -m unittest discover -s tests -p test_argus_avatar_rig.py -v
```

The suite checks hierarchy completeness, bilateral limbs and all digits, knuckle mapping, face controls, joint-limit enforcement, independent hand gestures, face-control ranges, movement-action validation, and neutral-pose validity. It does not claim mesh skinning, renderer integration, or animation playback.
