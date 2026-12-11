# Data audit — real static-vs-dynamic run

Generated 2026-12-10T15:25:34Z by `data_audit.py`. Status: **PASS**.

| Client | Source repo @ commit | Train files | Held-out files | Train fingerprint | Held-out fingerprint |
|---|---|---|---|---|---|
| web/client-flask | pallets/flask.git @ `c12a5d874c` | 21 | 2 | `fd706f99aa7a` | `f540f32aa606` |
| web/client-requests | psf/requests.git @ `0e322af877` | 16 | 2 | `0d1f95ea115d` | `fe0cc57719d2` |
| web/client-werkzeug | pallets/werkzeug.git @ `f9995e9679` | 44 | 5 | `bbbb358cc1f5` | `5127f1c4eb7b` |
| scientific/client-numpy | numpy/numpy.git @ `98464cc0cb` | 199 | 22 | `9805497d0919` | `a679b75bffe2` |
| scientific/client-pandas | pandas-dev/pandas.git @ `0691c5cf90` | 239 | 26 | `654310964d2e` | `3f1b7f486f46` |
| scientific/client-scikit-learn | scikit-learn/scikit-learn.git @ `156ef141f3` | 222 | 25 | `e341866959b1` | `59a0c766b519` |

Split rule: `materialize_client_repo`, seed 20260616, held-out fraction 0.10, file-level (whole files are held out). Held-out files are never read by training (`edge.chunking.pack_client` reads only `repo/`).

| Check | Result | Detail |
|---|---|---|
| web/client-flask: files match manifest sha256 | ok | train 21 / held-out 2 files verified |
| web/client-flask: real source (not synthetic) | ok | https://github.com/pallets/flask.git @ c12a5d874c5a014495eb2db8a73f40037bc813ac |
| web/client-flask: partition shard file intact | ok | datasets/partitions/client-flask.jsonl |
| web/client-flask: held-out non-empty | ok | 2 files |
| web/client-flask: no path in both train and held-out | ok | [] |
| web/client-requests: files match manifest sha256 | ok | train 16 / held-out 2 files verified |
| web/client-requests: real source (not synthetic) | ok | https://github.com/psf/requests.git @ 0e322af87745eff34caffe4df68456ebc20d9068 |
| web/client-requests: partition shard file intact | ok | datasets/partitions/client-requests.jsonl |
| web/client-requests: held-out non-empty | ok | 2 files |
| web/client-requests: no path in both train and held-out | ok | [] |
| web/client-werkzeug: files match manifest sha256 | ok | train 44 / held-out 5 files verified |
| web/client-werkzeug: real source (not synthetic) | ok | https://github.com/pallets/werkzeug.git @ f9995e967979eb694d6b31536cc65314fd7e9c8c |
| web/client-werkzeug: partition shard file intact | ok | datasets/partitions/client-werkzeug.jsonl |
| web/client-werkzeug: held-out non-empty | ok | 5 files |
| web/client-werkzeug: no path in both train and held-out | ok | [] |
| scientific/client-numpy: files match manifest sha256 | ok | train 199 / held-out 22 files verified |
| scientific/client-numpy: real source (not synthetic) | ok | https://github.com/numpy/numpy.git @ 98464cc0cbc1f211482a0756ded305bed1599f18 |
| scientific/client-numpy: partition shard file intact | ok | datasets/partitions/scientific/client-numpy.jsonl |
| scientific/client-numpy: held-out non-empty | ok | 22 files |
| scientific/client-numpy: no path in both train and held-out | ok | [] |
| scientific/client-pandas: files match manifest sha256 | ok | train 239 / held-out 26 files verified |
| scientific/client-pandas: real source (not synthetic) | ok | https://github.com/pandas-dev/pandas.git @ 0691c5cf90477d3503834d983f69350f250a6ff7 |
| scientific/client-pandas: partition shard file intact | ok | datasets/partitions/scientific/client-pandas.jsonl |
| scientific/client-pandas: held-out non-empty | ok | 26 files |
| scientific/client-pandas: no path in both train and held-out | ok | [] |
| scientific/client-scikit-learn: files match manifest sha256 | ok | train 222 / held-out 25 files verified |
| scientific/client-scikit-learn: real source (not synthetic) | ok | https://github.com/scikit-learn/scikit-learn.git @ 156ef141f3b270edb06c8ae9af37c55253c0aabe |
| scientific/client-scikit-learn: partition shard file intact | ok | datasets/partitions/scientific/client-scikit-learn.jsonl |
| scientific/client-scikit-learn: held-out non-empty | ok | 25 files |
| scientific/client-scikit-learn: no path in both train and held-out | ok | [] |
| no held-out file duplicates any client's training file (exact bytes) | ok | 0 duplicate(s) |
| no held-out file duplicates any client's training file (whitespace-normalized) | ok | 0 duplicate(s) |
| web/client-flask: train file list equals the Aug 14 round-1 run | ok | round1 21 vs materialized 21 |
| web/client-requests: train file list equals the Aug 14 round-1 run | ok | round1 16 vs materialized 16 |
| web/client-werkzeug: train file list equals the Aug 14 round-1 run | ok | round1 44 vs materialized 44 |
| scientific/client-numpy: train file list equals the Aug 14 round-1 run | ok | round1 199 vs materialized 199 |
| scientific/client-pandas: train file list equals the Aug 14 round-1 run | ok | round1 239 vs materialized 239 |
| scientific/client-scikit-learn: train file list equals the Aug 14 round-1 run | ok | round1 222 vs materialized 222 |
