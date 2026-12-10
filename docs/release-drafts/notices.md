# Community notices: drafts

DRAFT, 2026-12-01, not posted. Every claim is checked against `master` @ f456539 (= Registry 0.4.2), `beta` @ 6fdf7e4,
and the node-schema review. Row IDs (A2-1, B-2, …) refer to `beta-change-inventory.md`.

Placeholders:
- `<DATE>`: release date.
- `<UPGRADING-LINK>`: UPGRADING.md once written.
- `<IF B-n SHIPS: …>`: text for a planned item whose scope is **pending the owner's decision**. Delete the text if the item does not ship. Rewrite it once the fix is designed.

Wording assumes the `legacy-0.4` branch and the `v0.4.2` tag exist.

---

## §1 README section (goes near the top of README on `master` and `legacy-0.4`)

```markdown
## ⚠️ Version 1.0 is a breaking release: how to stay on 0.4.x

CoCoTools_IO **1.0** (<DATE>) changes how several nodes behave. Your saved workflows should still open, and no node
has been renamed. But **some nodes now save files under different names and produce different pixel values**.
1.0 also needs **ComfyUI 0.3.48 or newer**: on older ComfyUI none of the CoCoTools nodes load.
See [What changes in 1.0](#what-changes-in-10).

**If you run CoCoTools_IO in production, lock to 0.4.x until you have tested 1.0.**
ComfyUI-Manager (checked: versions 3.44 and 4.5) has no "pin" button: **Update** and **Update All** will move you to 1.0.
The only install that stays on 0.4.x through Update All is a git clone on the `legacy-0.4` branch:

    cd ComfyUI/custom_nodes
    git clone --branch legacy-0.4 https://github.com/Conor-Collins/ComfyUI-CoCoTools_IO.git

Already have a git clone? Run this inside its folder:

    git fetch origin
    git switch legacy-0.4

Installed through ComfyUI-Manager? Open Manager → Custom Nodes → CoCoTools_IO, click the version (or **Switch Ver**)
and choose **0.4.2**. After that, don't press Update or Update All. Take a snapshot first so you can get back:

    comfy node save-snapshot --output cocotools-legacy-snapshot.json

Docker / CI: `comfy node install cocotools_io@0.4.2`, or `git clone --depth 1 --branch v0.4.2 …`.

Full instructions for every install type: [Staying on 0.4.x](docs/pinning.md).
The `legacy-0.4` branch gets critical fixes only, until <DATE + 6 months>.

### What changes in 1.0

| If you use… | What changes | What to do |
|---|---|---|
| **Any CoCoTools node** on ComfyUI older than 0.3.48 | The whole pack fails to load, and every CoCoTools node shows as missing. | Update ComfyUI first, or stay on 0.4.x. |
| **CoCo Saver**, sequence mode | Version and collision numbers now come **before** the frame number: `shot_v001_0001.exr` (was `shot_0001_v001.exr`); a clash gives `shot_1_0001.exr` (was `shot_0001_1.exr`). One counter now covers the whole run. Any run of two or more `#` counts as the frame pattern (was only `####`). | Update downstream scripts, Nuke Read nodes and farm patterns that expect the old names. |
| **CoCo Saver**, sequence start/step | `start_frame` and `frame_step` now work. In 0.4.2 they were always 1. | Check that these are set the way you want. |
| **CoCo Saver**, EXR | 0.4.2 wrote **every** EXR as 16-bit half float, clipped to 0–1, whatever the bit-depth setting showed. 1.0 writes **every** EXR as 32-bit float with values above 1.0 kept. | Expect larger files (up to about twice the size) and highlights that are no longer clipped. <IF B-2 SHIPS: the bit-depth, compression, grayscale and quality settings now take effect, so check them on every Saver node.> |
| **CoCo Saver**, paths | `%date%`, `%time%`, `%date:fmt%`, `%filename%` and `%layer%` in the path or file name are now replaced. `%filename%`/`%layer%` with nothing connected become `FILENAME_MISSING`/`LAYER_MISSING`. | Only matters if a path already contained `%…%`. |
| **CoCo Saver**, saved settings | Four new settings sit after "file type". Old workflows saved with EXR/PNG options may load those values into the wrong fields (being tested). | Re-check every Saver node after loading an old workflow. |
| **Path fields** (Loader, Load EXR, Load EXR Sequence, Saver) | Clicking a path opens a file browser. | Picking a file in sequence mode replaces its frame digits with `#`; check the result has at least two `#`. |
| **CoCo Colorspace** | For sRGB, Rec.709, Display P3 and Rec.2020, gamma was applied in the wrong direction, and all four used the sRGB curve. Now fixed: Rec.709 uses BT.709 and Rec.2020 uses BT.1886. | Output values change. Re-check looks built on the old result. |
| **CoCo Loader** | 16-bit grayscale images keep full precision. Alpha is clamped instead of stretched. 32-bit integer TIFFs are scaled differently and currently come out too dark (known issue). 16-bit **RGB** images are still loaded as 8-bit (known issue). | Re-check workflows that load 16/32-bit TIFF/PNG. |
| **CoCo Load EXR / Load EXR Sequence** | Normal/XYZ layers are normalised per pixel (unit vectors) instead of by the layer's maximum. Sequence frames keep the right order when early frames are missing. | Re-check anything that uses normal passes. |
| **CoCo Cryptomatte Layer** | New `mask` output and click-to-matte inputs. | Existing `image` links keep working. |
| **Security** (anyone running ComfyUI with `--listen`) | <PLACEHOLDER B-5: the file browser's `/cocotools/browse` route; describe once the fix is designed.> <PLACEHOLDER B-6: the Saver writing to absolute and `..` paths; describe once the fix is designed. Note that 0.4.2 also allows this.> | <PLACEHOLDER> |
| <IF B-1 SHIPS: all nodes> | <Moved to ComfyUI's new node format. Node names, inputs and outputs unchanged; tooltips now show.> | <None.> |
| <IF B-3 SHIPS: CoCo Saver> | <Settings layout redesigned; describe what migrates automatically.> | <…> |

Moving to 1.0: [UPGRADING.md](<UPGRADING-LINK>).
```

---

## §2 GitHub Release note / CHANGELOG entry (1.0.0)

```markdown
## 1.0.0 — <DATE>

**Breaking release.** 1.0 fixes long-standing colour and file-writing bugs. Fixing them changes output: some file names
and pixel values differ from 0.4.2. **Production users: test before upgrading.** To stay on 0.4.x, see "Staying on 0.4.x" below.

**Requires ComfyUI 0.3.48 or newer** (<final requires-comfyui value>). On older ComfyUI the whole pack fails to load.

### Who is affected
- Pipelines that read **image sequences written by CoCo Saver**: the file-name order changed.
- Anyone writing **EXR** with CoCo Saver: files are now 32-bit float (0.4.2 always wrote 16-bit half, whatever the setting showed),
  and highlights above 1.0 are no longer clipped.
- Anyone using **CoCo Colorspace** with sRGB, Rec.709, Display P3 or Rec.2020: output values change (bug fix).
- Anyone loading **normal/XYZ layers** from EXR, or **16/32-bit images** with CoCo Loader: values change.
- <IF B-2 SHIPS: every Saver node, because its bit-depth/compression/grayscale/quality settings now take effect>
- <PLACEHOLDER B-5 / B-6: security changes, once designed>

No node was renamed, so on ComfyUI ≥ 0.3.48 saved workflows open without missing nodes. Re-check Saver settings
after loading an old workflow.

### Breaking changes
- Requires ComfyUI ≥ 0.3.48.
- Saver: sequence files are now `name_v001_0001.ext`, with version and collision counter before the frame number
  (was `name_0001_v001.ext`). Collisions give `name_1_0001.ext` (was `name_0001_1.ext`), and one counter is used for the whole run.
  Any run of ≥2 `#` is the frame pattern.
- Saver: EXR is always written as 32-bit float, without clipping (0.4.2: always 16-bit half, clipped to 0–1).
- Saver: path tokens `%date%`, `%time%`, `%date:fmt%`, `%filename%`, `%layer%`. New optional inputs `start_frame` and
  `frame_step` (in 0.4.2 these were always 1), plus `source_path` and `layer_name`.
- Colorspace: the gamma direction is fixed for sRGB, Rec.709, Display P3 and Rec.2020. Rec.709 uses the BT.709 OETF; Rec.2020 uses BT.1886.
- Load EXR / Load EXR Sequence: normal/XYZ layers are normalised per pixel.
- Cryptomatte Layer: outputs are now `image, mask`; new optional `preview_image`, `x_coord`, `y_coord`.
- Path fields use a file-browser widget.
- <IF B-1 / B-2 / B-3 / B-4 SHIP: add rows from beta-change-inventory.md Group B>

### New
- CoCo Histogram and CoCo Vectorscope nodes.
- Click-to-matte for Cryptomatte, with a zebra-stripe preview.
- File browser for load and save paths.

### Fixes
- Image Loader keeps 16-bit grayscale precision and clamps alpha instead of stretching it.
- Load EXR Sequence keeps the correct batch order when early frames are missing.
- JS extension loading errors (#13); quieter logs.

### Known issues
- Image Loader loads 16-bit RGB PNG/TIFF as 8-bit, and 32-bit integer TIFFs come out too dark. <remove each one that is fixed>
- <any other Group B row not fixed by release>

### Staying on 0.4.x
ComfyUI-Manager's Update and Update All will install 1.0. To stay on 0.4.x:
- git: `git fetch origin && git switch legacy-0.4` inside `custom_nodes/ComfyUI-CoCoTools_IO` (this survives Update All)
- Manager: choose version 0.4.2, then don't press Update / Update All
- comfy-cli / Docker: `comfy node install cocotools_io@0.4.2`

Full guide: docs/pinning.md. `legacy-0.4` receives critical fixes until <DATE + 6 months>.

### Upgrading
See UPGRADING.md for a node-by-node guide. Take a snapshot first (`comfy node save-snapshot`) so you can roll back.
```

The Registry changelog (`comfy node publish --changelog-file`) uses the same text. If the field needs to be short, keep the
first two paragraphs and "Staying on 0.4.x".

---

## §3 Announcement (Discord / GitHub Discussion)

### Heads-up (post ~2 weeks before)

> **CoCoTools_IO 1.0 is coming on <DATE>, and it's a breaking release.**
> It fixes colour and file-saving bugs, and fixing them means some **file names and pixel values will change**:
> • Saver sequence naming
> • EXR files are now 32-bit and unclipped (0.4.2 always wrote 16-bit half)
> • Colorspace gamma
> It also needs ComfyUI 0.3.48 or newer. Saved workflows should still open; no node has been renamed.
>
> **Using it in production? Lock to 0.4.x now:**
> • git install: `git fetch origin && git switch legacy-0.4` in the CoCoTools_IO folder. This is the only option that survives Manager's "Update All".
> • Manager install: choose version **0.4.2**, then don't press Update/Update All on it.
> • Everyone: take a snapshot: `comfy node save-snapshot --output cocotools-legacy-snapshot.json`
> Full guide: <link to pinning doc>
>
> Have a 0.4.x workflow you depend on, especially one using CoCo Saver? Reply with it (or a stripped-down copy) and we'll test it against 1.0 before release.

### Release day

> **CoCoTools_IO 1.0 is out.** New Histogram and Vectorscope nodes, click-to-matte Cryptomatte, and a file browser for paths.
> ⚠️ **Breaking:**
> • Needs ComfyUI 0.3.48+
> • Saver sequences are now named `shot_v001_0001.exr` (was `shot_0001_v001.exr`)
> • EXR is now 32-bit float with highlights above 1.0 kept (0.4.2 always wrote 16-bit half, clipped)
> • Colorspace gamma bug fixed, so values change
> <IF B-2 SHIPS: • Saver bit-depth/compression/quality settings now actually apply, so check them>
> Release notes: <link> · Upgrade guide: <UPGRADING-LINK>
> **Not ready? Stay on 0.4.x:** `git switch legacy-0.4` (git installs), or pick 0.4.2 in Manager and skip Update All. Details: <pinning link>
> Report migration problems with the `1.0-migration` label: <issues link>
