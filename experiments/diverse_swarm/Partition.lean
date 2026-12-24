import Std

/- Counts separations on a complete binary column, not correctness.
   The head disagrees with exactly the remaining entries of opposite label. -/
namespace DiverseSwarm

def failed (xs : List Bool) := xs.count false
def passed (xs : List Bool) := xs.count true

def pairs : List Bool → Nat
  | [] => 0
  | b :: xs => (if b then failed xs else passed xs) + pairs xs

theorem size (xs : List Bool) : passed xs + failed xs = xs.length := by
  induction xs with
  | nil => simp [failed, passed]
  | cons b xs ih =>
    cases b <;> simp [failed, passed] at * <;> omega

theorem cross (xs : List Bool) : pairs xs = failed xs * passed xs := by
  induction xs with
  | nil => simp [pairs, failed]
  | cons b xs ih =>
    cases b <;> simp [pairs, ih, passed, failed,
      Nat.add_mul, Nat.mul_add, Nat.add_comm]

def score (xs : List Bool) := failed xs * (xs.length - failed xs)

theorem score_eq (xs : List Bool) : score xs = pairs xs := by
  unfold score
  rw [cross, ← size xs, Nat.add_sub_cancel]

theorem first_max (top : List Bool) (cols : List (List Bool))
    (h : ∀ c ∈ cols, score c ≤ score top) :
    ∀ c ∈ cols, pairs c ≤ pairs top := by
  simpa only [score_eq] using h

end DiverseSwarm
