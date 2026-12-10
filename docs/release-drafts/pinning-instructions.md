# Staying on CoCoTools_IO 0.4.x (legacy)

DRAFT — not published. Assumes the owner has created the `legacy-0.4` branch and the `v0.4.2` tag (see release plan).
Until then the git commands below will fail with "pathspec did not match".

Checked 2026-12-01 by reading source or the live API. Nothing was tested end-to-end in a running ComfyUI.

Sources:
- **ComfyUI-Manager 4.5**: tag `4.5`, `7494883`, 2026-11-30. This is the pip package `comfyui-manager` that ComfyUI v0.47.0
  pins in `manager_requirements.txt` and starts with `--enable-manager`.
- **ComfyUI-Manager 3.44**: `main` `983cd37`, 2026-12-01. This is the older git-clone Manager in `custom_nodes/ComfyUI-Manager`.
- **comfy-cli** v1.29.0.
- Registry API `api.comfy.org/nodes/cocotools_io/versions`: latest published = 0.4.2.
- **Comfy-Desktop** 1.2.3.

### Manager 3.44 vs 4.5: what differs for these instructions

| Behaviour | 3.44 | 4.5 | Same? |
|---|---|---|---|
| Update / Update All on a Registry install | `unified_update` → `cnr_switch_version(node_id)` with no version → latest | same function, same call | **Same** |
| Update / Update All on a git clone | `repo_update` (Linux/macOS) or `git_helper.gitpull` (Windows): detached HEAD → `switch_to_default_branch`; named branch with upstream → fast-forward along that branch, falling back to `reset --hard origin/<branch>` with a backup branch | same logic, refactored into `open_repo` helpers | **Same** |
| What Update All covers | Every active Registry and nightly pack, plus every valid "unknown" git clone. Only Manager itself is skipped, and only on Desktop. | same | **Same** |
| Choosing a version in the UI | **"Switch Ver"** button in the Custom Nodes dialog (`js/custom-nodes-manager.js:358`) | **New UI:** click the version badge → "Select Version" (ComfyUI frontend). **Legacy UI** (`--enable-manager-legacy-ui`): the same "Switch Ver" button. | Different button, same result |
| CLI | `python cm-cli.py …`, run from `custom_nodes/ComfyUI-Manager`. Snapshots go to `ComfyUI-Manager/snapshots` by default. | `python -m cm_cli …`. Snapshots go to `user/__manager/snapshots`. | Different invocation |
| `name@version` spec | accepted (`resolve_node_spec`, `manager_core.py:503-506`) | accepted | **Same** |
| Registry "deprecated" flag on a version | read in `cnr_utils.py`, never displayed | same | **Same** |

Windows note, from source in both versions: Manager's Windows update path calls `current_branch.tracking_branch().remote_name`.
A local branch with **no upstream** therefore fails to update instead of being left alone. The commands below create
`legacy-0.4` with an upstream (`git clone --branch`, and `git switch` on a branch that exists only on the remote).
Don't create it with `git checkout -b legacy-0.4` and no `--track`.

## The one thing to know first

**ComfyUI-Manager has no "pin" or "lock".** Its **Update** and **Update All** buttons (and `comfy node update all`) move every
Registry-installed pack to the newest version, and move any git checkout of a tag or commit back to the default branch.
The only install that survives *Update All* is a **git clone on the `legacy-0.4` branch**, which updates only to the latest
legacy bug-fix. If your pipeline must not change, use method 1, or don't press Update All and keep a snapshot (method 4).

| How you installed | Hold 0.4.x? | Survives "Update All"? | Use |
|---|---|---|---|
| Git clone on `legacy-0.4` branch | yes | **yes** (follows legacy fixes only) | Method 1 — recommended for production |
| Manager / Registry, version 0.4.2 selected | yes | **no**, jumps to latest | Method 2 + avoid Update All |
| `comfy node install cocotools_io@0.4.2` | yes | **no** (`comfy node update` jumps to latest) | Method 3 / CI images |
| Snapshot restore | yes, restores exact version | no, but restore puts it back | Method 4 — safety net for everyone |
| Git clone checked out at tag `v0.4.2` | yes | **no**, Update switches to `master` | Only for builds with no Manager |

---

## Method 1 — Git clone on the legacy branch (recommended for production)

New install:

```bash
cd ComfyUI/custom_nodes
git clone --branch legacy-0.4 https://github.com/Conor-Collins/ComfyUI-CoCoTools_IO.git
```

Existing git clone (you installed with `git clone`, or via Manager "nightly"):

```bash
cd ComfyUI/custom_nodes/ComfyUI-CoCoTools_IO
git fetch origin
git switch legacy-0.4
```

Check it worked:

```bash
git status            # On branch legacy-0.4 / Your branch is up to date with 'origin/legacy-0.4'
grep '^version' pyproject.toml   # version = "0.4.x"
```

Windows portable users: run the same commands from a terminal opened in `ComfyUI_windows_portable\ComfyUI\custom_nodes`.
Requires Git for Windows.

Why this survives updates: a clone on a named branch with an upstream is fast-forwarded to `origin/<that branch>`; it is
not switched to `master`. Checked in **Manager 3.44 and 4.5** (`repo_update`, `git_helper.gitpull`, `git_repo_update_check_with`).
One caveat: if `origin/legacy-0.4` were ever deleted, both versions fall back to the default branch, so never delete it.

## Method 2 — ComfyUI-Manager / Comfy Registry

1. Open **Manager → Custom Nodes**, find **CoCoTools_IO**.
2. Choose **0.4.2**:
   - Manager 4.5, new UI: click the **version badge**, then pick 0.4.2 in "Select Version".
   - Manager 3.44, or 4.5 started with `--enable-manager-legacy-ui`: click **Switch Ver**, then pick 0.4.2.
3. Restart ComfyUI.
4. **Do not press "Update All"** and do not press **Update** on CoCoTools_IO. In both 3.44 and 4.5, either one installs the
   newest version: `unified_update` calls `cnr_switch_version` with no version, which means "latest".
5. Save a snapshot now (method 4) so you can get back if someone presses Update All.

Note: choosing "Nightly" in the version picker gives you the `master` branch, which **is** the new version after release. Don't choose it if you want legacy.

## Method 3 — comfy-cli (also for Docker / CI images)

```bash
comfy node install cocotools_io@0.4.2
```

Syntax from comfy-cli v1.29.0, which passes the spec to Manager's CLI. `resolve_node_spec` accepts `<id>@<version>` in both
Manager 3.44 and 4.5. There is no `--version` flag on `comfy node install`. The docs page only shows
`comfy node install <NODE_NAME>`, so the `@version` form is **verified from source only**. comfy-cli finds Manager 4.5's
`cm_cli` module and also detects a 3.44 git clone; how it runs against each version was not tested.
If the pack is already Registry-installed, this switches it to 0.4.2.

`comfy node update all` will move it to the newest version. In images, do not run it, or re-run the install line afterwards.

For images built without Manager or comfy-cli, a git checkout of the immutable tag is the most reproducible:

```bash
git clone --depth 1 --branch v0.4.2 https://github.com/Conor-Collins/ComfyUI-CoCoTools_IO.git \
  ComfyUI/custom_nodes/ComfyUI-CoCoTools_IO
pip install -r ComfyUI/custom_nodes/ComfyUI-CoCoTools_IO/requirements.txt
```

(Do not open Manager's Update on such an image: a tag checkout is moved to `master`.)

## Method 4 — Snapshots (safety net for every install type)

Take one **before** the release, and before any Update All.

comfy-cli:

```bash
comfy node save-snapshot --output cocotools-legacy-snapshot.json
# later, to get back:
comfy node restore-snapshot cocotools-legacy-snapshot.json
```

Manager 4.5's CLI (portable users: `.\python_embeded\python.exe -m cm_cli …`):

```bash
python -m cm_cli save-snapshot --output cocotools-legacy-snapshot.json
python -m cm_cli restore-snapshot cocotools-legacy-snapshot.json
```

Manager 3.44's CLI, run from `ComfyUI/custom_nodes/ComfyUI-Manager` (portable: `..\..\..\python_embeded\python.exe cm-cli.py …`):

```bash
python cm-cli.py save-snapshot --output cocotools-legacy-snapshot.json
python cm-cli.py restore-snapshot cocotools-legacy-snapshot.json
```

Manager UI: **Snapshot Manager → Save snapshot**. This exists in Manager 3.44, and in Manager 4.5 only when ComfyUI is started
with `--enable-manager-legacy-ui`; no snapshot screen was found in 4.5's new UI. A restore runs on the next ComfyUI start.

What a restore does (read in Manager 4.5 `restore_snapshot`; 3.44 not separately checked): Registry packs go back to the exact recorded version (0.4.2).
Git packs are checked out at the recorded commit (detached), so the next Update moves them to `master` again.
Snapshots also record every other pack and pip package, so a restore can change other packs too.

Comfy Desktop also keeps automatic build snapshots (on boot and around updates) that record Registry versions and git commits.
See docs.comfy.org → Desktop → Build snapshots. No code was found that makes Desktop auto-update custom nodes (unverified negative).

## Not verified

- What registry.comfy.org shows users for a version marked "deprecated". Manager 3.44 and 4.5 both read the flag but never display it.
- Snapshot UI in Manager 4.5's new frontend: none was found.
- Manager 3.44's `restore_snapshot` behaviour: only 4.5's was read.
- Whether the Registry or Manager refuses to install a version whose `requires-comfyui` doesn't match. ComfyUI itself doesn't check it.
- End-to-end runs of any command in a live ComfyUI: everything above comes from reading source and the API.
