import Std

/-! A finite planner for distinguishing observations. The producer of the
list supplies a pair count and the serialized cost of each candidate.
Correctness of the observed answers is deliberately not assumed. -/
namespace Information

structure Plan where
  pairs : Nat
  bytes : Nat
  deriving DecidableEq

def score (budget : Nat) (p : Plan) : Nat :=
  if p.bytes ≤ budget then p.pairs * (budget + 1) + (budget - p.bytes) else 0

def best (budget : Nat) (work : List Plan) : Plan :=
  match work with
  | [] => ⟨0, 0⟩
  | p :: ps =>
    let q := best budget ps
    if score budget q < score budget p then p else q

theorem feasible (b : Nat) (ps : List Plan) :
    (best b ps).bytes ≤ b := by
  induction ps with
  | nil => simp [best]
  | cons p ps ih =>
    simp only [best]
    split
    · apply Classical.byContradiction
      intro h
      have hz : score b p = 0 := by simp [score,h]
      omega
    · exact ih

theorem dominates (b : Nat) (ps : List Plan) (p : Plan) (hp : p ∈ ps) :
    score b p ≤ score b (best b ps) := by
  induction ps with
  | nil => simp at hp
  | cons x xs ih =>
    simp only [List.mem_cons] at hp
    simp only [best]
    rcases hp with rfl | h
    · split <;> omega
    · have _ := ih h
      split <;> omega

theorem coverage (b : Nat) (ps : List Plan) (p : Plan) (hp : p ∈ ps)
    (hc : p.bytes ≤ b) : p.pairs ≤ (best b ps).pairs := by
  have h := dominates b ps p hp
  simp only [score, if_pos hc, if_pos (feasible b ps)] at h
  apply Classical.byContradiction
  intro bad
  have more : (best b ps).pairs + 1 ≤ p.pairs := by omega
  have gap := Nat.mul_le_mul_right (b + 1) more
  rw [Nat.add_mul, Nat.one_mul] at gap
  omega

theorem min_cost_at_tie (b : Nat) (ps : List Plan) (p : Plan) (hp : p ∈ ps)
    (hc : p.bytes ≤ b) (he : p.pairs = (best b ps).pairs) :
    (best b ps).bytes ≤ p.bytes := by
  have hf := feasible b ps
  have h := dominates b ps p hp
  simp only [score, if_pos hc, if_pos hf, he] at h
  omega

def distinguishes {α : Type} (apart : α → α → Bool) : Option α → Option α → Bool
  | some a, some b => apart a b
  | _, _ => false

theorem missing_is_not_evidence {α : Type} (apart : α → α → Bool) (x : Option α) :
    distinguishes apart none x = false ∧ distinguishes apart x none = false := by
  cases x <;> simp [distinguishes]

end Information
