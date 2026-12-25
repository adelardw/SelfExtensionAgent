# Does test feedback change the case for selecting or reopening a worker?

Prospective small transfer experiment designed after the localized-edit study.
Use the same pinned Exercism release as study I. Exclude every exercise in its
71-exercise screen, deprecated exercises, cipher exercises, instructions over
5,500 bytes and properties with fewer than four distinct supported cases. Use
the largest property, deterministic hash order and the first two public tests.
Show both tests with the natural language instructions. Keep the remaining
tests outside the controller. No comparisons with failure-selected rates in I.

One common owner draft per exercise and endpoint, then branch only on public
failure. Every policy gets at most two more model calls. Each actor uses the
same endpoint, problem, examples, validation and output limit. A gives the
owner the best earlier draft with its public results. B sends the same data
to two fixed roles in sequence, with the second seeing any improvement. The
first public pass is final even if a third call was bought. C is B stopped
at first public pass via exact prefix replay. D sends a public failure to
the optional worker scheduler. If the first worker improved the passing count
but still fails, ask it a follow-up through the retained-worker interface.
Otherwise rerank the remaining alternatives and dispatch one fresh worker.
A and D stop on public success. All policies use the earliest draft on tied
public counts. If the common draft passes, credit all arms with that same
submission and no further calls. Never break ties using withheld cases.

Each trajectory uses one slot. Roles only propose source. The controller runs
public checks in isolated processes, with no network. Run the independent
audit from a sealed collection after closing all assignments. A hit requires
a public pass, a fresh public pass and success on all reserved inputs. Use
the same output equivalence as Study I. Missing or invalid responses are
failures on that attempt. Never retry a started case. Halt on accounting or
access errors. Cap physical spending at USD 0.39, including reservations for
failures, allowing up to 900 response tokens per call. Log all model attempts.
Use no training or cross-exercise memory.

Compare D minus C on the full cohort. Use the paired two-sided exact sign
flip tail at exercise level with alpha .05, keeping both endpoints together.
Bootstrap whole exercises 10,000 times, seed 827953. Report D minus A as
exploratory. Require positive primary differences on both endpoints and
a positive overall D minus A as well as a positive significant primary
comparison for a positive transfer claim. Also report conditional descriptive
repair counts, actual reopenings and false public passes. Report B and C as
coupled, account for common seeds only once in the physical total. Cases
within a property are few. A passing test panel cannot prove correctness.
