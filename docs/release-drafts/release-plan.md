# CoCoTools_IO 1.0.0 breaking release: plan

DRAFT, 2026-12-01. Nothing here has been committed, tagged, pushed, published or posted. Every step marked 🔒 waits for
owner approval. Row IDs (A2-1, B-2, …) refer to `beta-change-inventory.md`.

## Facts this plan rests on (checked 2026-12-01)

- **Registry.** It has 8 published versions of `cocotools_io`. The latest is **0.4.2** (2025-09-30), with about 97.7k downloads.
  0.5 to 0.9.1 were never published. Source: `https://api.comfy.org/nodes/cocotools_io/versions`.
- **0.4.2 = `master`.** The published 0.4.2 zip matches `master` tip `f456539` file-for-file, except for CRLF line endings
  (downloaded and diffed).
- **Repo.** No git tags. `beta` (`6fdf7e4`, `pyproject` says 0.9.1) is 61 commits ahead of `master`.
- **Manager has no pin.** This holds for **3.44** (`983cd37`, 2026-12-01) and **4.5** (tag `4.5`, `7494883`, 2026-11-30). Their update code is the same apart from refactoring:
  - "Update" and "Update All" move a Registry install to latest.
  - They move a tag or detached-commit checkout to the default branch (`master`).
  - A clone on a named branch that has an upstream is pulled along that branch.
  - Sources: `unified_update`, `repo_update`, `git_helper.gitpull`, and the `update_all` route in both versions.
- **Merging is a release.** Manager "nightly" installs and README-style `git clone` installs track `master`.
  **So merging `beta` into `master` releases 1.0 to them**, whether or not anything is published to the Registry.
- **Registry metadata.** Registry versions are immutable. Each version has a `changelog` field (`comfy node publish --changelog-file`).
  A version can be marked `deprecated`, but Manager 3.44 and 4.5 both read that flag and never show it (`cnr_utils.py`).
- **Minimum ComfyUI.** The V3 schema first shipped in ComfyUI **v0.3.48** (2025-08-01). `beta` imports it unguarded, so the
  whole pack needs ≥ 0.3.48 (A2-1). ComfyUI does **not** check `requires-comfyui` when it loads a pack. Not verified: whether the
  Registry or Manager filter installs by it.
- **ComfyUI's tools for keeping old workflows working:**
  - `is_deprecated` (V3) or `DEPRECATED` (V1): the node is hidden from search and gets a [DEPR] badge, but keeps running.
  - `search_aliases`
  - `io.NodeReplace` (ComfyUI ≥ v0.14.0, `comfy_api.latest` only): the frontend offers to swap a missing or deprecated node and remaps widgets, inputs and outputs.
- **Widget values are restored by position** in ComfyUI v0.47.0's bundled frontend 1.59.15. Named restore exists, but it is
  off there; it is only on by default (and still experimental) on unreleased frontend main.

## 1. Versioning and branching

| Item | Recommendation |
|---|---|
| Breaking release number | **1.0.0**. Semver allows breaking changes in any 0.x minor, but users read "0.4 → 0.9" as routine. 1.0.0 matches the Registry spec ("MAJOR = breaking") and gives a rule that is easy to say: *legacy = 0.x, new = 1.x*. Don't publish 0.9.1 as-is; set `pyproject.toml` to `1.0.0` when cutting the release. |
| Legacy branch | **Yes: `legacy-0.4`, from `f456539`.** It is the only install that survives "Update All". Critical fixes only, published as 0.4.3, 0.4.4, … for a stated window (suggest 6 months after 1.0.0). |
| Tags | **Yes.** Annotated `v0.4.2` on `f456539` now (the immutable reference for CI and Docker), `v1.0.0` at release, and a tag for every later release. Optional: back-tag 0.4.1, 0.4.0, … if their commits can be matched to the Registry zips. |
| Old node IDs | No ID is removed or renamed on `beta`. **Keep all 8 IDs** (`ImageLoader`, `LoadExr`, `LoadExrSequence`, `SaverNode`, `LoadExrLayerByName`, `CryptomatteLayer`, `ColorspaceNode`, `ZNormalizeNode`). If the planned V3 port (B-1, scope pending) goes ahead, keep input ids and order and output types and order too; the review found every node can move that way except the Saver. If an ID must ever be renamed or retired: keep the old class as a thin wrapper with `is_deprecated=True`, add the old name to `search_aliases`, and register `io.NodeReplace` with a full `old_widget_ids` list. Never ship a removed ID with no fallback (the ComfyUI_IPAdapter_plus v2 rewrite is the cautionary example). |
| Widgets | Add new widgets **only at the end** of a node's inputs. The Saver on `beta` may already break this (A2-3, unverified): its new optional widgets come after `file_type`, which is where `saver.js` inserts the format widgets. Any Saver redesign (B-3) needs `NodeReplace` or an `onConfigure` shim for old workflows. |
| Behaviour changes on unchanged IDs | These are the real production risk: different file names and different pixels, with no error (A2-2, A3-*, and B-2/B-4 if shipped). Document every one. Where a pipeline depends on old output (sequence naming), consider an opt-in compatibility input; see open decisions. |
| `requires-comfyui` | **Set it to `>=0.3.48` at minimum**, or `>=0.14.0` if `NodeReplace` is used. Better still, use the oldest ComfyUI the release is actually tested on. Because ComfyUI does not enforce it, also consider guarding the `comfy_api.latest` imports so that an older ComfyUI loses only the V3 nodes, not the whole pack. That choice is the owner's. |

## 2. Order of steps

**Phase A: make legacy reachable before anything changes (can start now)**

1. 🔒 `git tag -a v0.4.2 f456539 -m "CoCoTools_IO 0.4.2 (Registry 0.4.2)"` and `git branch legacy-0.4 f456539`. Push both.
2. 🔒 On `master` **and** `legacy-0.4`, add the README section (`notices.md` §1, trimmed to the pinning part until the change list is final). This is a docs-only commit. `master` still has the 0.4.2 code, so nightly users see the notice before they get the change.
3. 🔒 Set changelog text on Registry version 0.4.2 (registry website, or `PUT /publishers/coco/nodes/cocotools_io/versions/0.4.2`) that points to the pinning guide. **Do not deprecate 0.4.2.** It isn't broken, and per the docs deprecation tells users to upgrade, which is the opposite of what legacy users need.
4. 🔒 Post the heads-up (`notices.md` §3) on Discord and GitHub Discussions, at least 2 weeks before release. Ask people to take a snapshot, to switch production machines to `legacy-0.4`, and to send in 0.4.2 Saver workflows.

**Phase B: finish `beta` (in parallel with A)**

5. **Owner decides the Group B scope** (`beta-change-inventory.md` Group B: V3 port, Saver format-widget fix, Saver layout, `version` input, security items, output-changing bug fixes). For each item that ships, implement it within the ID/order rules above, then move its row into the release notes and `UPGRADING.md`.
6. **Security gate:** do not merge to `master` with A4-1 (`/cocotools/browse` lists any directory) unaddressed. That exposure is new since 0.4.2. B-6 (Saver absolute/`..` paths) already exists in 0.4.2, and pipelines may depend on it, so restricting it is itself a breaking change and needs its own notice.
7. Compatibility test on ComfyUI v0.47.0 (frontend 1.59.15) and on the oldest ComfyUI matching `requires-comfyui`:
   - Load every workflow in `workflows/` plus 3–5 real 0.4.2-era workflows. `workflows/coco_load_EXR_layers.json` is already broken against 0.4.2 (old LoadExr output order, one-widget ColorspaceNode), so fix or drop it.
   - Check that no node is red and no widget value lands on the wrong widget. Above all, load a 0.4.2 Saver workflow saved with `file_type = exr` (A2-3).
   - Render a seeded before/after for the loaders, Colorspace and Saver, and confirm every difference is listed in the inventory.
8. Set `version = "1.0.0"` and `requires-comfyui`, write `CHANGELOG.md` from `notices.md` §2, and resolve every `<IF … SHIPS>` / `<PLACEHOLDER>`. Finalise the README.

**Phase C: release day**

9. 🔒 Merge `beta` into `master`. From this moment, nightly and git-on-`master` users get 1.0 on their next update.
10. 🔒 `git tag -a v1.0.0` and push. Create the GitHub Release with the notes from `notices.md` §2.
11. 🔒 `comfy node publish --changelog-file CHANGELOG-1.0.0.md` from a clean checkout of `v1.0.0`, with LF line endings (0.4.2 was published with CRLF). First check what the zip contains: `img/` (27 MB) and `node.zip` are tracked, and the review could not tell whether they get packaged.
12. 🔒 Post the release announcement (`notices.md` §3) and pin the GitHub Discussion.

**Phase D: after release**

13. Watch issues closely for 2 weeks; WAS and IPAdapter both got reports within days. Label them `1.0-migration`.
14. Legacy fixes: cherry-pick onto `legacy-0.4`, bump to 0.4.x, tag `v0.4.x`, and publish if Registry users need it (open decision 4).

## 3. Open decisions for the owner

1. Version number: **1.0.0** (recommended) or 0.10.0.
2. Branch name: **`legacy-0.4`** (recommended) or `legacy`.
3. Opt-in "legacy sequence naming" input on the Saver, appended last and defaulting to the new layout. Recommended, because it protects pipelines that press Update All by accident.
4. Legacy window and channel: **6 months**, with fixes on git and only crash/security fixes published to the Registry (recommended). Not verified: whether publishing 0.4.3 after 1.0.0 keeps 1.0.0 as the Registry's "latest". The semver sort observed on another pack suggests it does.
5. Deprecate 0.4.2 on the Registry: **no** (recommended).
6. `requires-comfyui` value, and whether to guard the V3 imports.
7. **Group B scope** (step 5). The review's ranking suggests the Saver format-widget fix (B-2) and A4-1/B-5 are the most important; B-2 is output-changing either way.
8. Registry release candidate: **no**; testers use the `beta` branch (recommended). Manager's handling of prerelease versions was not verified.
9. Release date and announcement channels.
