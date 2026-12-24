import Std

namespace CrossModel

-- The two harnesses must be evaluated on the same task and model.
structure Pair where
  baseline : Bool
  candidate : Bool

def score (f : Pair → Bool) (xs : List Pair) : Nat :=
  (xs.filter f).length

def wins (xs : List Pair) := score (fun p => !p.baseline && p.candidate) xs
def losses (xs : List Pair) := score (fun p => p.baseline && !p.candidate) xs

theorem balance (xs : List Pair) :
    score Pair.candidate xs + losses xs = score Pair.baseline xs + wins xs := by
  induction xs with
  | nil => rfl
  | cons p xs ih =>
    cases p with
    | mk a b =>
      cases a <;> cases b <;>
        simp [score, wins, losses, List.filter] at * <;> omega

theorem improves_iff (xs : List Pair) :
    score Pair.baseline xs < score Pair.candidate xs ↔ losses xs < wins xs := by
  have := balance xs
  omega

-- A sound rejection gate is sufficient for non-regression.
theorem guarded (xs : List Pair)
    (sound : ∀ p ∈ xs, p.baseline = true → p.candidate = true) :
    score Pair.baseline xs ≤ score Pair.candidate xs := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons p xs ih =>
    have tail := ih (fun q h => sound q (by simp [h]))
    have head := sound p (by simp)
    cases p with
    | mk a b =>
      cases a <;> cases b <;> simp [score, List.filter] at * <;> omega

theorem ceiling (xs : List Pair) (perfect : score Pair.baseline xs = xs.length) :
    ¬ score Pair.baseline xs < score Pair.candidate xs := by
  have bound : score Pair.candidate xs ≤ xs.length := List.length_filter_le _ _
  omega
end CrossModel
