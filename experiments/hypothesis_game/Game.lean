import Std

/- A snapshot has a fixed environment, one admissible action set, and a
   bounded integer score. Nothing here assumes successful code generation. -/
namespace HypothesisGame

variable {Profile Site : Type}

/-- Pay the difference relative to removing the slot, holding peers fixed. -/
def payoff (score : Profile → Int) (without : Profile → Profile) (x : Profile) :=
  score x - score (without x)

theorem exact_potential (score : Profile → Int) (without : Profile → Profile)
    {x y : Profile} (unchanged : without x = without y) :
    payoff score without y - payoff score without x = score y - score x := by
  unfold payoff
  rw [unchanged]
  omega

theorem maximal_is_stable (score : Profile → Int) (allowed : Profile → Prop)
    (without : Profile → Profile) (x : Profile)
    (best : ∀ z, allowed z → score z ≤ score x)
    (y : Profile) (feasible : allowed y) (peers : without x = without y) :
    payoff score without y ≤ payoff score without x := by
  have := exact_potential score without peers
  have := best y feasible
  omega

/-- Distinct integer improvements terminate if the environment and bound stay fixed. -/
inductive Improvements (score : Profile → Int) : Profile → Profile → Nat → Prop
  | start (x) : Improvements score x x 0
  | step {x y z n} : Improvements score x y n → score y < score z →
      Improvements score x z (n+1)

theorem finite_budget {score : Profile → Int} {x y : Profile} {n : Nat}
    (path : Improvements score x y n) (cap : Int) (bound : ∀ z, score z ≤ cap) :
    (n : Int) ≤ cap - score x := by
  suffices (n : Int) ≤ score y - score x by have := bound y; omega
  induction path with
  | start => simp
  | step _ lt ih => omega

/-- A deterministic feedback controller cannot select different actions for
    indistinguishable histories. Its observation can include the entire trace. -/
theorem indistinguishable {State Observation Action : Type}
    (sensor : State → Observation) (policy : Observation → Action)
    (correct : State → Action → Prop) {s t : State}
    (same : sensor s = sensor t)
    (conflict : ∀ a, correct s a → ¬ correct t a) :
    ¬ (correct s (policy (sensor s)) ∧ correct t (policy (sensor t))) := by
  rintro ⟨hs, ht⟩
  rw [same] at hs
  exact conflict _ hs ht

/-- Unique coverage excludes shared evidence and does not imply semantic correctness. -/
theorem exclusive (ours peers : Site → Bool) (i : Site) :
    ((ours i || peers i) && !(peers i)) = (ours i && !(peers i)) := by
  cases peers i <;> simp_all
end HypothesisGame
