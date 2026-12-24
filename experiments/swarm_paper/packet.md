# When Does a Swarm Lead Survive Stronger Tests?

Anonymous analysis and evidence packet. All paths below are relative to the extracted folder.
Use CPython 3.13 for the closest match to the recording environment. No credentials, web access,
third-party Python packages or model calls are required for the following checks.

```sh
python3 verify_packet.py
python3 provenance.py
python3 frontier.py
```

The first command verifies the included SHA-256 checksums, both 120-row reductions (the archive and
the CSV), 11 historical replay folds, eight transfer worker attributions, the incidence matrix used
in Lean, and 32,768 subsets of isolated probes. The next two print detailed records. The checks
read model outputs as data. They do not execute any generated file. Checksums check consistency
and cannot authenticate a publication date or a preregistration. The design lock is local.

With Lean 4.33.1 and its standard library installed, check both proofs.

```sh
lean -DwarningAsError=true Audit.lean
lean -DwarningAsError=true Policy.lean
```

Audit.lean contains two different models. Audit.Loss allows arbitrary consistent rejections
on at most k tasks. Probes.rejected counts the union of failed isolated checks across runs.
In the transfer example, probe 0 is Requests 0 and probe 1 is MarkupSafe 1.1 in probes.json.
verify_packet.py reconstructs the multisets of failures from the archive and checks this mapping.
Those IDs are arbitrary. All other probes have empty rejection sets on this particular pair.
Policy.lean covers a stylized fixed three-worker coverage game, early stopping and a reserve.

## Data map

- trials.csv holds the 48 pilot and 72 transfer attempts. Each cohort, case, arm and zero-based
  repetition identifies one cell. sha is the digest of the final UTF-8 file, including the empty
  file when absent. public is the workspace outcome, work also requires completion, accepted
  is the offline file verdict and passed requires all three gates. stress adds the pilot challenge
  and is -1 in transfer. Problems flag a logged model problem, request failure or exception.
- admitted counts request admissions. calls counts recorded calls. cost_e9 is USD times a billion.
  estimated flags an estimated trial cost. seconds_ms includes waiting. worker_bytes sums branch
  context bytes. workers counts branch events. delegated is any branch and worker_solved means
  strict success with a branch, irrespective of which actor wrote the answer. first_pass means
  at least one successful parent preview in the search trace. Solo has no such search trace.
  selected records any change of candidate. retained also requires strict success and an exact
  selected hash at submission. provenance.py additionally reconstructs the worker match.
- results.json contains the grouped tables, sign tests and sensitivity profiles. The sensitivity
  arrays start at zero tasks. Negative margins favor the baseline. A null reversal indicates
  that no allowed subset reverses the order. The empty subset suffices if already behind.
- probes.json contains the exploratory software checks and failed IDs, indexed by saved file.
  A probe is one assertion or one iteration of an input loop after setup and public tests.
  A dependent final state assertion is excluded. frontier.json counts subsets using unions
  of observed failures. Multiple failures of a single run count as one rejection.
- experiments/swarm_paper and experiments/swarm_policy contain frozen design records, source
  snapshots, submitted files in JSON, search events, scores and summaries. The pilot audit is
  post hoc. The excluded follow-up diagnostics are under experiments/swarm_policy in separate
  directories and have their own scores. No comparison pools these additional trials.
- experiments/swarm_policy/training.json holds the historical first-wave hit sets, context
  volumes, group labels and original trace hashes. ablation.py reconstructs ablation.json using
  the frozen summary. Replaying a trace treats the worker outputs as fixed across policies.
- figures.py regenerates the vector figures with ReportLab 5.1.3. To rebuild the manuscript
  with the supplied figures run `tectonic paper.tex`. All generated solution strings are untrusted.

## Boundary of reproduction

The self-contained scripts reconstruct scores and claims from the evidence supplied. The
experiments subdirectories document generation and grading. Re-executing the submitted code
requires the complete project, its isolated execution backend, installed libraries and fixtures.
This packet does not ship a model endpoint, system sandbox or the full runtime. The included
project definitions specify data digests, versions and splits. Access to an external model would
only be needed to generate new outputs. Such a run is a new experiment.
