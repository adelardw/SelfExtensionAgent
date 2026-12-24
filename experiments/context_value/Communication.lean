import Std

/- Binary held-out acceptance in a paired message experiment. No assumptions
   about independent models or about the accuracy of their internal judges. -/
namespace ContextValue

def bit (value : Bool) : Int := if value then 1 else 0

structure Pair where
  eligible : Bool
  silent : Bool
  sent : Bool
  coupled : eligible = false → silent = sent

def total (field : Pair → Bool) : List Pair → Int
  | [] => 0
  | x :: xs => bit (field x) + total field xs

theorem singleBound (x : Pair) :
    bit x.sent - bit x.silent ≤ bit x.eligible ∧
    bit x.silent - bit x.sent ≤ bit x.eligible := by
  rcases x with ⟨e, a, b, h⟩
  cases e <;> cases a <;> cases b <;> simp_all [bit]

theorem coverageBound (xs : List Pair) :
    total Pair.sent xs - total Pair.silent xs ≤ total Pair.eligible xs ∧
    total Pair.silent xs - total Pair.sent xs ≤ total Pair.eligible xs := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    have step := singleBound x
    simp only [total]
    omega

theorem effectSplit (silent input answer : Int) :
    answer - silent = (answer - input) + (input - silent) := by omega

-- The selector may use any information, but must pick from this pool.
theorem selectionCeiling {α : Type} (passed : α → Bool)
    (pool : List α) (selected : α) (mem : selected ∈ pool) :
    bit (passed selected) ≤ bit (pool.any passed) := by
  cases h : passed selected with
  | false => cases pool.any passed <;> simp [bit]
  | true =>
    have somePass : pool.any passed = true := List.any_eq_true.mpr ⟨selected, mem, h⟩
    simp [somePass]

-- If a grader only receives the projection, it cannot distinguish these two outputs.
theorem projectionLoss {α β : Type} (project : α → β) (valid : α → Bool)
    (a b : α) (alias : project a = project b) (different : valid a ≠ valid b) :
    ¬ ∃ judge : β → Bool, ∀ x, judge (project x) = valid x := by
  rintro ⟨judge, correct⟩
  exact different ((correct a).symm.trans ((congrArg judge alias).trans (correct b)))

end ContextValue
