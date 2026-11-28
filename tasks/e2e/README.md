# E2E Driving

One task directory for E2E driving models. Model environments
and implementations stay separate, while new four-camera comparisons share the
[data and evaluation contract](common/README.md). The batch layer coordinates
explicit entrypoints; it does not silently change model math or sampling.

All eight runtime builders now offer an explicit **1280 x 704 native-image**
profile. See [image resolution protocols](common/IMAGE_PROTOCOL.md).
The historical 704 x 256 recipe remains the default; old results and active
experiments are not rewritten or migrated automatically.

## Models

| Model | Dataset / protocol | Execution and evidence | Guide |
| --- | --- | --- | --- |
| DiffusionDrive | `gt_virtual_fourcam` | Adapted nuScenes planner; formal coordinator, full-state recovery, validation selection and eight-rank test | [DiffusionDrive](diffusiondrive/README.md) |
| SparseDrive-S | `gt_virtual_fourcam` | Map-free Stage1 then Stage2; per-arm initialization, qualification and full-state recovery | [SparseDrive](sparsedrive/README.md) |
| MomAD | `nuscenes`; four-camera map-free | Adapted open-loop source, two-stage builder and shared full-state runner | [MomAD](momad/README.md) |
| SSR | Four-camera | Native graph, isolated runtime builder and formal runner | [SSR](ssr/README.md) |
| LAW | Four-camera HCU qualification passed | Both arms: native waypoint/world-model train/restore/full validation | [LAW](law/README.md) |
| BEV-Planner | Four-camera HCU qualification passed | Both arms: native no-map/no-ego-status baseline and BEV pooling | [BEV-Planner](bev_planner/README.md) |
| GenAD map-free | Independent variant, HCU qualification passed | Both arms: detection/motion/CVAE/planning; not unchanged map-supervised GenAD | [GenAD](genad/README.md) |
| GaussianAD map-free | Independent variant | Real OCC/flow/detection/planning objectives; separate modern environment and formal runner | [GaussianAD](gaussianad/README.md) |

`registry.json` is the machine-readable model/entry/protocol index. It records
capability, not live training status or the availability of trained weights.
MomAD's legacy train/evaluate entries remain nuScenes-only; four-camera jobs use
the explicit `qualify_fourcam` entry. Historical
offline validation is not closed-loop or official leaderboard evidence.

## Layout

```text
tasks/e2e/
  registry.json                # Model capabilities and allowlisted entrypoints
  batch.py                     # Standard-library-only plan/execute interface
  examples/                    # Portable job specifications, no private settings
  common/                      # Shared frozen split/geometry/evaluation contract
  diffusiondrive/              # Model source, provenance and requirements
  sparsedrive/                 # Model source and two-stage runtime builder
  momad/                       # Upstream/adapted source, patches and guide
  ssr/                         # Native SSR adapter
  law/                         # Native LAW adapter
  bev_planner/                 # Native BEV-Planner baseline adapter
  genad/                       # Separate map-free GenAD variant
  gaussianad/                  # Separate map-free GaussianAD variant
```

`tasks/planning -> e2e` preserves old commands. DiffusionDrive aliases under
`models/` and `reproductions/` point directly here. MomAD's old `upstream`,
`adapted` and `patches` paths are local compatibility links; its historical
reports, deployment configs and scripts remain in `reproductions/momad/`.
Shared data/metric helpers stay in root `scripts/` to preserve imports.

New private specs go in `temp/e2e/<campaign>/`; logs and results go in
`outputs/e2e/<campaign>/` or an assigned external run directory. No datasets,
weights or caches belong in source. Remote snapshots and existing result paths
are not relocated.

## Batch Workflow

From the repository root, listing and planning use only the standard library.
They never import Torch, contact a server or launch an experiment:

```bash
python3 tasks/e2e/batch.py list
python3 tasks/e2e/batch.py plan --spec tasks/e2e/examples/gt_virtual.json
python3 tasks/e2e/batch.py plan --spec tasks/e2e/examples/momad.json
python3 tasks/e2e/batch.py plan --spec tasks/e2e/examples/momad_fourcam_qualification.json
```

Each job declares `id`, `model`, `entry`, `protocol`, an absolute environment
`python`, device indices and an `args` array. Use **absolute paths** for configs,
runtime, data, weights and outputs. Relative arguments resolve from the native
entrypoint's working directory, not the spec directory. Arguments are passed
without a shell or environment-variable expansion; unknown fields are rejected.

Prepare each native experiment using its model guide first. DiffusionDrive
requires its frozen formal protocol, node assignment, initialization and
qualification. SparseDrive requires a new runtime, training-only anchors,
qualification and a configured two-stage experiment. Native coordinators retain
their guards. This interface does not configure a scientific protocol for you.

After replacing example paths in a private spec, explicitly execute:

```bash
python3 tasks/e2e/batch.py run \
  --spec /absolute/private/campaign.json \
  --output-dir /absolute/results/new-e2e-batch \
  --execute
```

Jobs run **sequentially on one already assigned host**. Use separate specs on
independently assigned hosts for parallel experiments. There is no implicit SSH,
scheduler or GPU allocation. Locks prevent overlapping devices between this
tool's launchers under the same host/user, not unrelated jobs, other users or
separate container lock namespaces. Only use reserved idle devices.

Each child has an independent interpreter, working directory and replacement
`PYTHONPATH`; model plugins are never imported together. MomAD training launches
eight local ranks; its historical nuScenes evaluation remains single-device.
The isolated four-camera qualification launches eight-rank training and evaluation.
DiffusionDrive and SparseDrive coordinators launch their own ranks. No LR,
seed, batch size, frame cadence or dataset ratio is silently changed.

The five newer adapters share an opt-in [input/communication performance path](common/PERFORMANCE.md).
It supports isolated eight-rank throughput comparisons without starting a formal campaign.

The new output directory contains `plan.json`, per-job `started.json`,
`process.log`, `exit.json` and a batch `result.json`. Plans record entrypoint and
explicit small config hashes; native manifests retain model/data identity.
Failure stops the queue without retry. Existing batch directories are never
overwritten or implicitly resumed. Resume through a new spec using the native
full-state interface. Interrupting the launcher terminates only its child group.

`processes_completed` means native commands exited zero, not benchmark success.
Scientific completion still requires native selection, coverage and test
receipts. The batch layer does not merge incompatible metrics.

## Adding a Model

1. Add a sibling directory with implementation, license/provenance and environment
   and data instructions; keep deployment settings outside source.
2. Register tested protocols and entrypoint/cwd/device contracts in `registry.json`.
   An upstream clone alone is not a GT/Virtual adapter.
3. Add CPU contracts, then independently qualify accelerator forward/backward,
   recovery and evaluation before authorizing a formal campaign.
4. Report explicit L2/collision horizons and eligibility; select on held-out GT
   validation and use test only after selection.

```bash
make test-e2e PYTHON=.venv-release-model/bin/python
```

## Publication Boundary

The release includes all eight adapters, common utilities, portable configurations,
tests and environment guides. Licensed DiffusionDrive/SparseDrive/SSR/LAW/GenAD
source snapshots are ordinary directories, not Git submodules. MomAD includes
its adapted open-loop implementation and upstream MIT notice.

BEV-Planner and GaussianAD clones are not redistributed pending upstream license
clarification. After reviewing their terms, fetch the exact revision with
`python tasks/e2e/common/fetch_sources.py --model bev_planner --accept-upstream-terms`
(or `--model gaussianad`). The fetcher refuses existing destinations. Occupancy
dependencies remain separately acquired. No data, weights, private environments
or historical experiment receipts are included.

See the [multi-task release guide](../../docs/multitask-release.md),
[planning protocol](../../docs/diffusiondrive-gt-virtual-benchmark.md) and
[metric naming](common/FIVE_MODEL_STATUS.md). Historical qualification notes are
not a fresh validation of this source release on every hardware stack.
