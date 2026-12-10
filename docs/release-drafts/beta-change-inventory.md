# CoCoTools_IO change inventory: 0.4.2 → next release

Status: DRAFT, 2026-12-01. Compares `master` @ `f456539` (identical to Registry 0.4.2 apart from CRLF line endings)
with `beta` @ `6fdf7e4` (2026-11-24). Sources: `git diff master...beta`, the code at both refs, and the node-schema review
of `beta` ([Node schema review of beta] thread, final report, 2026-12-01). In that review, §3 = workflow-breaking changes and
§4 = correctness bugs.

Two groups, kept separate:
- **Group A**: already on `beta` @ `6fdf7e4`. These ship whatever is decided about the planned work.
- **Group B**: planned only. **Scope PENDING owner decision.** Nothing in B is designed or implemented. Each row says what users
  would need to be told *if* it ships.

---

## Group A: already on `beta` @ 6fdf7e4, compared with 0.4.2

### A1. Node IDs (class names saved in workflow JSON)

All 8 IDs from 0.4.2 are kept: `ImageLoader`, `LoadExr`, `LoadExrSequence`, `SaverNode`, `LoadExrLayerByName`,
`CryptomatteLayer`, `ColorspaceNode`, `ZNormalizeNode`. Two are new and use the V3 schema: `HistogramNode`, `VectorscopeNode`.
No node goes missing **provided the pack loads** (see A2-1).

### A2. Workflow-breaking or install-breaking

| # | Change | Who is hit | Source |
|---|---|---|---|
| A2-1 | **The whole pack needs ComfyUI ≥ 0.3.48.** `__init__.py` imports `histogram`/`vectorscope`, which do `from comfy_api.latest import io` with no guard. On older ComfyUI the import fails and **all 10 nodes** go missing, not just the two new ones. `pyproject.toml` has no `requires-comfyui`, and ComfyUI does not check that field at load anyway. | Anyone on ComfyUI < 0.3.48 (V3 first tagged v0.3.48, 2025-08-01). 0.3.48 is a floor; the exact first working release was not tested. | review §3.1; `modules/histogram.py:18`, `modules/vectorscope.py:18` |
| A2-2 | **Saver sequence file names changed.** See the table below. | Any pipeline, farm or comp script that reads Saver sequences by name. | review §3.2; `saver.py` `_sequence_filename` |
| A2-3 | **Saver: four new optional widgets** `start_frame`, `frame_step`, `source_path`, `layer_name` come after `file_type`. A 0.4.2 workflow saved with JS format-widget values (e.g. `[…,"exr","32","zips",false]`) may restore those values into the new widgets when values are restored by position. **Unverified**: it depends on whether the frontend fires the `file_type` callback before restoring. | Saver users with saved workflows. | review §3.5 |
| A2-4 | **Path widgets are now a custom `COCO.PATH` browse widget** on `ImageLoader.image_path`, `LoadExr.image_path`, `LoadExrSequence.sequence_path` and `SaverNode.file_path`. Clicking opens a modal instead of a text field. In sequence mode, picking a file rewrites the trailing digits into `#`, and a single `#` then fails the ≥2-`#` check. Untested under Nodes 2.0 or when the widget is turned into an input. | Everyone editing paths; Nodes 2.0 users. | review §3.6; `js/filebrowser.js:363` |
| A2-5 | **Saver path tokens.** `%date%`, `%time%`, `%date:fmt%`, `%filename%` and `%layer%` in `file_path`/`filename` are now substituted. `%filename%`/`%layer%` with no source connected become `FILENAME_MISSING` / `LAYER_MISSING`. | Only paths that already contained `%…%`. | review §3.7; `utils/token_utils.py` |
| A2-6 | **`CryptomatteLayer`**: outputs `(image)` → `(image, mask)`; new optional `preview_image`, `x_coord`, `y_coord`; now an output node. Existing `image` links stay on slot 0. | Low. | diff |

Saver file names (A2-2), from review §3.2, checked against `saver.py` at both refs:

| Case | 0.4.2 | beta |
|---|---|---|
| `shot_####`, versioning on | `shot_0001_v001.exr` | `shot_v001_0001.exr` |
| No `#` pattern, sequence mode, versioning on | `name_0001_v001.ext` | `name_v001_0001.ext` |
| Name collision | `shot_0001_1.exr` (counter per file) | `shot_1_0001.exr` (one counter for the whole run) |
| Frame pattern | only the literal `####` | any run of ≥2 `#`, padded to that length |

Unchanged in both: the version number is always 1 (`_v001`), because `version` is not a declared input. `start_frame` and
`frame_step` were always 1 in 0.4.2 because they were not declared inputs there; on beta they are real inputs.

### A3. Output-changing (same workflow, different files or pixels)

| # | Area | 0.4.2 (`master` @ f456539) | beta @ 6fdf7e4 | Source |
|---|---|---|---|---|
| A3-1 | **Saver: EXR bit depth** | Every EXR is **16-bit half float**. The bit-depth widget is shown (defaulting to "32") but is not a declared input, so ComfyUI drops it and Python falls back to `"16"` for exr/png/tiff (`master saver.py:281-282`). | Every EXR is **32-bit float**: the fallback is now `"32"` for exr (`beta saver.py:298-299`). The widget is still ignored in both directions. | review §3.3, §4; code at both refs |
| A3-2 | **Saver: EXR range** | Clipped to 0–1 before writing. | Full HDR range kept; non-EXR formats still clip. | `prepare_image` at both refs |
| A3-3 | Saver: other format settings | Same in both versions: `exr_compression`, `save_as_grayscale` and `quality` are ignored, so EXR is always `zips`, PNG/TIFF always 16-bit, JPG/WebP always quality 95, and grayscale is never applied. | Same. | review §3.3 |
| A3-4 | **Colorspace** | For sRGB, Rec.709, Display P3 and Rec.2020, encode and decode were applied in the wrong direction (encoding called `eotf_sRGB`), and all four used the sRGB curve. Adobe RGB and the ACES/gamma spaces were correct. | sRGB/P3: direction fixed. Rec.709 uses the BT.709 OETF. Rec.2020 uses BT.1886. | `colorspace.py` `_apply_gamma_encoding`/`_decoding` at both refs |
| A3-5 | **Load EXR / Load EXR Sequence: normal/XYZ layers** | Divided by the layer's max absolute value. | Each pixel normalised to a unit vector (`8ffa8e8`). Cryptomatte groups are now tensors, not lists. | diff |
| A3-6 | **Image Loader, 16-bit grayscale** | Precision lost in the PIL path. | Kept (`e928363`). | diff |
| A3-7 | **Image Loader, int32 `I`-mode TIFF** | Raw values passed through (0–251 for the test image, so far above 1.0). | Divided by the int32 maximum, so **near-black** when `normalize` is off. Changed, and still wrong (review §4, `image_loader.py:167`). | review §4; diff `d9f9fb5` |
| A3-8 | Image Loader, alpha | Min-max stretched. | Clamped to 0–1. | `d9f9fb5` |
| A3-9 | Load EXR Sequence, missing early frames | Batch order wrong; white placeholder frames. | Correct order. | diff |
| A3-10 | Logging | INFO-level chatter. | DEBUG. | diff |

Not changed, but users may assume it was: **Image Loader still loads 16-bit RGB PNG/TIFF as 8-bit** with Pillow 13
(review §4, `image_loader.py:78`).

### A4. New exposure introduced on beta

| # | Issue | Source |
|---|---|---|
| A4-1 | The new **`/cocotools/browse`** HTTP route lists any directory on the server (home, `/`, every drive) with no checks. This matters when ComfyUI runs with `--listen`. **Not in 0.4.2.** Fix tracked as B-5. | review §4; `utils/server_routes.py:10` |

---

## Group B: planned only (scope PENDING owner decision)

Nothing here is designed. Row text describes the effect on users if the item ships, not how it will be done.

| # | Planned item | Effect on users if shipped | Must tell users? | Source |
|---|---|---|---|---|
| B-1 | **V3 port of the 8 V1 nodes** | None for saved workflows **if** node IDs, input ids and order, and output types and order are kept (review §2). Tooltips start showing (`description` → `tooltip`). Colorspace and ZNormalize start caching correctly (today their `IS_CHANGED` always returns NaN, so every run re-executes them). | Only if an ID, input or output changes. If one does: keep a deprecated wrapper and add `io.NodeReplace` (see release plan). | review §1–2 |
| B-2 | **Saver format-widget fix** (make `bit_depth`, `exr_compression`, `save_as_grayscale`, `quality` actually apply) | **Output-changing.** Existing workflows start honouring settings that were silently ignored. Example: a node showing "EXR 16" starts writing half float, "PNG 8" starts writing 8-bit, and grayscale/quality take effect. Defaults decide what un-touched nodes write, and that choice is not yet made. | **Yes.** | review §3.3 |
| B-3 | **Saver widget layout/order redesign** (DynamicCombo or declared inputs) | **Workflow-breaking** for workflows saved before named widget values existed (frontend ≲1.59): values load into the wrong widgets unless the release ships an `io.NodeReplace(old_widget_ids=…)` or an `onConfigure` shim. | **Yes.** | review §3.4 |
| B-4 | Saver `version` input made real | **Output-changing**: versioned names stop always being `_v001`. | Yes, if shipped. | review §4 |
| B-5 | **Security: `/cocotools/browse` lists any directory** | *Placeholder. Fix not designed. Tell users what changes once it is.* Until fixed, warn users who run with `--listen`. | **Yes.** | review §4; `utils/server_routes.py:10` |
| B-6 | **Security: Saver accepts absolute and `..` paths** and writes outside the output folder | *Placeholder. Fix not designed.* This behaviour **also exists in 0.4.2** (`master saver.py:317`), and production pipelines may rely on absolute paths (network shares), so any restriction is itself a breaking change. | **Yes.** | review §4; `saver.py:338` |
| B-7 | Output-changing bug fixes from review §4 that are not yet scheduled | Each changes pixels or files if fixed:<br>• Image Loader 16-bit RGB → 8-bit (`image_loader.py:78`)<br>• int32 TIFF scaling (`:167`)<br>• 32-bit float TIFF clipped to 0–1 (`saver.py:162`)<br>• Load EXR Sequence layer/batch misalignment (`load_exr_sequence.py:264`)<br>• cryptomatte click-to-matte misses objects with small IDs, ignores coverage, breaks under `normalize` (`load_exr_layer_by_name.py:403-437`)<br>• names containing `z`/`id` treated as depth/mask (`exr_utils.py:334`, `:508`)<br>• Colorspace returns its input on any error | Yes, for each one that ships. | review §4 |

When the owner fixes the scope: move each shipped B row into the release notes' "What changes" table, and drop the rest.
