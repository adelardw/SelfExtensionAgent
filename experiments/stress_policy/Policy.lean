import Std

/- Abstract obligation ledger. Correctness is relative to the observations.
   The runtime's non-transitive floating point tolerance is not equality. -/
namespace StressPolicy

inductive Verdict where
  | pass | fail | unknown
  deriving DecidableEq

structure Observation (α : Type) where
  checks : α → Verdict
  risk : Verdict
  disputed : Bool

variable {α : Type}

/-- Retain all established checks and obtain a clean risk screen.
    The probe must have completed. An unavailable reply cannot discharge it. -/
def Upgrade (old new : Observation α) : Prop :=
  new.risk = .pass ∧ ∀ x, old.checks x = .pass → new.checks x = .pass

/-- A trace can include retaining the original solution on abstention. -/
inductive Trace : Observation α → Observation α → Prop
  | start (x) : Trace x x
  | step {x y z} : Trace x y → Upgrade y z → Trace x z

theorem stays_passed {x z : Observation α} (t : Trace x z) :
    ∀ a, x.checks a = .pass → z.checks a = .pass := by
  induction t with
  | start => exact fun _ h => h
  | step _ u ih => exact fun a h => u.2 a (ih a h)

theorem unavailable_cannot_replace {x z : Observation α}
    (h : z.risk = .unknown) : ¬ Upgrade x z := by
  intro u
  have e := u.1
  rw [h] at e
  contradiction

def Feedback (z : Observation α) (confirmed : Bool) : Bool :=
  confirmed && !z.disputed && decide (z.risk = .pass)

theorem disputed_veto (z : Observation α) (h : z.disputed = true) (b : Bool) :
    Feedback z b = false := by simp [Feedback,h]

/-- Every deterministic selector restricted to the same observations loses
    to one available candidate in one of two indistinguishable worlds. -/
theorem finite_evidence_limit (seen : List Nat) (hidden : Nat)
    (missing : hidden ∉ seen) (choose : List (Bool × Bool) → Bool) :
    ∃ (left right target : Nat → Bool),
      (∀ i ∈ seen, left i = target i ∧ right i = target i) ∧
      (left = target ∨ right = target) ∧
      (if choose (seen.map fun i => (left i, right i)) then left else right) hidden ≠ target hidden := by
  let left : Nat → Bool := fun _ => false
  let right : Nat → Bool := fun i => decide (i = hidden)
  have he : ∀ i ∈ seen, left i = right i := by
    intro i hi
    have ne : i ≠ hidden := by
      intro h
      exact missing (h ▸ hi)
    simp [left,right,ne]
  cases h : choose (seen.map fun i => (left i, right i)) with
  | true =>
    refine ⟨left,right,right,fun i hi => ⟨he i hi,rfl⟩,Or.inr rfl,?_⟩
    rw [h]
    simp [left,right]
  | false =>
    refine ⟨left,right,left,fun i hi => ⟨rfl,(he i hi).symm⟩,Or.inl rfl,?_⟩
    rw [h]
    simp [left,right]

end StressPolicy
