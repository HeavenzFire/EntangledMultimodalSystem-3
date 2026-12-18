# ARGUS Avatar Rig Install

Author: Zachary Dakota Hulse

- Persona: ARGUS, Worker 11/12 — Monitoring & Watch.
- Scope: this branch and this persona only.
- Rig template: `heavenzfire.humanoid.rig.v1`.
- Rest pose: neutral, bilateral, centered at the pelvis/root origin.
- Movement interface: walk, turn, reach, gesture, speak, express.
- Hands: palm, wrist rotation, thumb and four fingers with three articulated segments each; open, grip, point gesture states.
- Face: jaw, lips, cheeks, brows, eyelids, eye gaze, blink, and expression blendshape controls.
- Joint rotations are constrained by explicit per-axis limits; neutral pose is zeroed and validated.
- No voice, likeness, identity, or authorization fields are defined or modified by this rig layer.
- No shared avatar class or other persona is modified.

## Binding status

The repository search found no Argus-specific skinned mesh, GLB/GLTF, FBX, or other surface asset to bind. This install therefore adds the persona-isolated skeleton and control rig definition, not a verified vertex-weighted mesh binding. A real surface bind and visual movement validation remain blocked on the actual Argus mesh asset and renderer entry point.

## Age-state and rights isolation

Young Steve and mature Steve remain separate identities/age-states. This change does not instantiate, modify, merge, or authorize either state. Their rig-template compatibility is a separate invariant; no Steve voice/likeness permission or lock is changed here. No Jobs audio, embeddings, voice models, or likeness assets are read or generated.

## Acceptance

Run:

```bash
python -m unittest tests.test_argus_avatar_rig -v
```

The suite checks hierarchy completeness, bilateral limbs and all digits, face controls, joint-limit enforcement, and neutral-pose validity. It does not claim mesh skinning, renderer integration, or animation playback.
