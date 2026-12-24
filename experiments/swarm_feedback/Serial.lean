import Std

/- A job contains a sealed role-specific prompt and a seed indexed by job, not by
   arrival time. A reply is any decoded value including a refusal or a failure.
   A continuation sees the entire ordered batch and can choose a fresh topology.
   The controller can carry arbitrary state including parent links in its closure. -/
namespace Serial

variable {Job Reply Result : Type}

inductive Plan (Job Reply Result : Type) where
  | finish (out : Result)
  | wave (first : Job) (rest : List Job)
      (next : List Reply → Plan Job Reply Result)

def queue (api : Job → Reply) : List Job → List Reply → List Reply
  | [], seen => seen.reverse
  | job :: jobs, seen => queue api jobs (api job :: seen)

theorem ordered (api : Job → Reply) (jobs : List Job) (seen : List Reply) :
    queue api jobs seen = seen.reverse ++ jobs.map api := by
  induction jobs generalizing seen with
  | nil => simp [queue]
  | cons job jobs ih => simp [queue, ih, List.append_assoc]

structure Log (Job Reply Result : Type) where
  output : Result
  batches : List (List Job × List Reply)

def run (batch : List Job → List Reply) : Plan Job Reply Result → Log Job Reply Result
  | .finish out => ⟨out, []⟩
  | .wave first rest next =>
    let jobs := first :: rest
    let response := batch jobs
    let tail := run batch (next response)
    ⟨tail.output, (jobs, response) :: tail.batches⟩

/- No statistical independence is needed. This is pathwise equality conditional
   on a common API table. It says nothing about wall time or a stateful service. -/
theorem one_slot (api : Job → Reply) (plan : Plan Job Reply Result) :
    run (fun jobs => queue api jobs []) plan =
    run (fun jobs => jobs.map api) plan := by
  have eq : (fun jobs => queue api jobs []) = (fun jobs => jobs.map api) := by
    funext jobs
    simp [ordered]
  rw [eq]

def calls (log : Log Job Reply Result) : Nat :=
  (log.batches.map (fun b => b.1.length)).sum

/- Reserve for the main agent. The per-path budget must hold for every possible
   observed reply list of the expected arity, not only those in the measured run. -/
inductive Fits (reserve : Nat) : Nat → Plan Job Reply Result → Prop where
  | finish {budget out} : reserve ≤ budget → Fits reserve budget (.finish out)
  | wave {budget first rest next} : (first :: rest).length + reserve ≤ budget →
      (∀ answers : List Reply, answers.length = (first :: rest).length →
        Fits reserve (budget - (first :: rest).length) (next answers)) →
      Fits reserve budget (.wave first rest next)

theorem serial_bound (api : Job → Reply) {plan : Plan Job Reply Result}
    {reserve budget : Nat} (h : Fits reserve budget plan) :
    calls (run (fun jobs => queue api jobs []) plan) + reserve ≤ budget := by
  rw [one_slot]
  induction h with
  | finish h => simpa [calls, run]
  | @wave budget first rest next cap _ ih =>
    have bound := ih ((first :: rest).map api) (List.length_map ..)
    simp only [calls, run, List.map_cons, List.sum_cons] at bound ⊢
    omega

#print axioms one_slot
#print axioms serial_bound
end Serial
