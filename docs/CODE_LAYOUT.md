# Repository code layout

The installed detector and the experiment CLI have different responsibilities.

| Path | Responsibility |
| --- | --- |
| `myproject/` | Frozen V3 observation extraction, original-token alignment, state inference and public API. |
| `experiments/run.py` | Public experiment CLI: parsing the top-level dataset workflow and forwarding transfer commands. |
| `experiments/transfer_cli.py` | Registration of transfer and mechanism-diagnostic command arguments. |
| `experiments/transfer_dispatch.py` | Execution of the registered transfer commands. Existing argument names, defaults, resource checks and dispatch are preserved. |
| `experiments/research/` | Reusable research readouts, reference arrays and numerical kernels. |
| `experiments/` | Dataset adapters, scoring, evaluation and research workflows. |
| `tests/` | CPU tests for the installed package, including numerical contracts and command dispatch. |
| `research-state/`, `docs/`, `refine-logs/` | Research evidence, decisions and historical reproducibility records. |
| `outputs/<run-id>/` | Local, ignored artifacts. Do not commit private data, model weights, generated results or unreviewed scratch scripts. |

New experiments should reuse the existing prepare/observe/score/evaluate pipeline.
Register a new reusable method only after it has an original-token scoring interface,
independent checks and documented scope. A completed diagnostic that does not qualify
as a detector remains historical evidence, not an active method.

Keep one implementation of each numerical method. Keep dataset workflow orchestration
outside the detector library. Store one-off exploratory scripts with their immutable
run evidence, not as new automatically installed package modules. Restore an archived
experiment at its original path before historical reproduction if necessary.

## Testing

Build the wheel from a clean checkout, install it into an isolated environment, and
run the complete CPU suite from a directory outside the checkout:

```bash
python -m pip install '.[experiments,dev]'
cd /path/to/empty-test-directory
token-detect --help
r4-detect --help
r4-experiment --help
python -m pytest --import-mode=importlib /path/to/checkout/tests -q
```

See the repository's AGENTS.md for the full research and packaging contracts. The CLI
split is a behavior-preserving engineering refactor; it makes no scientific performance
claim.
