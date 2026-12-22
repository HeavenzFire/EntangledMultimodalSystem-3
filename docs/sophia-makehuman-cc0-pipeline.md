# Sophia body mesh — MakeHuman CC0 asset route

**Attribution:** Zachary Dakota Hulse — HeavenzFire Lab  
**Status:** provenance gate implemented; no third-party mesh imported or committed.  
**Safety:** neutral technical anatomy only. No sexualized presentation, behavior, or simulation.

## Existing Sophia integration boundary

The earlier Sophia body-rig work defines a 13-joint normalized pose vocabulary and a fail-closed renderer adapter on a pre-existing branch. That is a joint/pose contract, not a production human surface mesh. The current main branch did not contain those Sophia files when this work began. This pipeline is an independent asset-provenance gate; it does not claim to supply a renderer, skeleton binding, or mesh.

## Upstream route and license split

Use only core graphical assets bundled with official MakeHuman or MPFB distributions, retaining exact upstream version and license evidence for every imported item.

- MakeHuman application code is AGPL-3.0-or-later. Its bundled base mesh, proxies, targets/modifiers, textures, clothes, poses, and expressions are declared CC0-1.0.
- MPFB program code is GPL-3.0-or-later. Its bundled graphical assets, including rigs and JSON mesh data, are declared CC0-1.0. Do not copy MPFB addon code into this project on the assumption it is CC0.
- MakeHuman states that exported graphical output is a combination of CC0 assets and user creative input, not application program logic.
- Do not use community/third-party asset downloads unless their individual license is independently checked and compatible. This pipeline currently permits only asset records explicitly marked CC0-1.0 and linked to official MakeHuman or MPFB license evidence.

Official evidence:
- MakeHuman license split: https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.md
- MakeHuman CC0 asset legal text: https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.ASSETS.md
- MPFB license split and CC0 rig/assets scope: https://github.com/makehumancommunity/mpfb2/blob/master/LICENSE.md
- CC0 1.0 deed: https://creativecommons.org/publicdomain/zero/1.0/

The upstream statement says CC0 assets require no attribution or copyright notice. Keep provenance records for auditability; do not misstate optional attribution as a license condition. This repository's source code remains under its root LICENSE, not the asset CC0 declaration.

## Pipeline contract

1. Install official MakeHuman and optionally MPFB from official project distribution. Record exact application/add-on versions and source release/commit. Do not bundle application source code as part of the mesh route.
2. Create a neutral, anatomically complete human base model. Keep presentation non-sexualized, with a neutral stance and ordinary non-revealing study/utility clothing or an untextured base surface.
3. Export using the official MakeHuman workflow. Preferred renderer interchange is GLB/glTF; OBJ/DAE/FBX are accepted intermediate formats. Convert only with separately license-verified tools. Preserve the original export as an immutable source artifact.
4. Record every used graphical input: base mesh, each applied morph/target, texture/material, rig/armature, pose, proxy/clothing item. Each receives an independent manifest record and hash. Exclude assets with unknown, non-CC0, or unsupported provenance.
5. Run verify_manifest from src/sophia_makehuman_pipeline.py. It checks schema, CC0 declaration, official license evidence URL, unique IDs, path containment, export extension, and SHA-256 for every source and output file. It performs no network access and does not prove that a user-supplied license assertion is truthful; a human reviewer must inspect origin and cited license.
6. After manifest verification, import the mesh into a renderer and map its armature to Sophia's canonical joint IDs. Validate bone names, parent graph, rest pose, axes, handedness, units, scale, weights, and deformation. The existing rig adapter's capability checks are a useful contract, but a real host implementation and end-to-end render test remain required.
7. Store source URLs, exact versions/commits, hashes, manifest, export hash, and optional notices in an append-only provenance record. Keep third-party asset provenance separate from Zach-owned identity/character records.

## Manifest example

This is a schema illustration, not a claim that the files or model exist. Replace version and hashes with measured values before verification.

```json
{
  "schema_version": "1.0",
  "generator": "MakeHuman",
  "generator_version": "REPLACE_WITH_EXACT_VERSION",
  "source_assets": [{
    "asset_id": "makehuman-core-base-mesh",
    "kind": "mesh",
    "path": "source/base.mesh",
    "license": "CC0-1.0",
    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "upstream_license_url": "https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.md",
    "sha256": "REPLACE_WITH_MEASURED_64_HEX_SHA256"
  }],
  "output": {
    "path": "export/sophia-neutral.glb",
    "sha256": "REPLACE_WITH_MEASURED_64_HEX_SHA256"
  }
}
```

## Verification boundaries and risks

- The Python gate validates manifest structure and byte integrity, not legal title or whether a named file truly came from the official distribution.
- A manifest can lie; preserve downloaded release provenance and have a reviewer compare each asset with the upstream distribution/license.
- No binary mesh, texture, armature, or MakeHuman application code is included in this commit.
- No production body mesh, renderer hookup, facial animation, skinning validation, or runtime import is completed.
- Code uses only Python standard library. Tests use synthetic fixture bytes and do not test a real MakeHuman export.
