import Std

/- A test with one proposed label. "correct" compares that label with the
   true answer. If the label is wrong, neither implementation need be right. -/
namespace SwarmMargin

structure Test (α : Type) where
  old : α
  new : α
  label : α
  truth : α

variable {α : Type} [DecidableEq α]

def point (x y : α) : Int := if x = y then 1 else 0

def gain (answer : Test α → α) (t : Test α) : Int :=
  point t.new (answer t) - point t.old (answer t)

def errors (ts : List (Test α)) : Nat :=
  (ts.filter fun t => decide (t.label ≠ t.truth)).length

def total (answer : Test α → α) (ts : List (Test α)) : Int :=
  (ts.map (gain answer)).sum

theorem stability (ts : List (Test α)) :
    total Test.label ts - 2 * (errors ts : Int) ≤ total Test.truth ts := by
  induction ts with
  | nil => simp [total, errors]
  | cons t ts ih =>
    have step : gain Test.label t - 2 ≤ gain Test.truth t := by
      unfold gain point
      repeat' split <;> try omega
    by_cases h : t.label = t.truth
    · have eq : gain Test.label t = gain Test.truth t := by simp [gain,h]
      simp only [total, List.map_cons, List.sum_cons, errors] at ih ⊢
      simp [h,eq] at ih ⊢
      omega
    · simp only [total, List.map_cons, List.sum_cons, errors] at ih ⊢
      simp [h] at ih ⊢
      omega

theorem strict_gain (ts : List (Test α)) (radius : Nat)
    (bound : errors ts ≤ radius)
    (positive : total Test.label ts > 2 * (radius : Int)) :
    0 < total Test.truth ts := by
  have := stability ts
  omega

-- The factor 2 cannot be decreased. No independence is assumed.
example : ∃ ts : List (Test Nat),
    total Test.label ts - (errors ts : Int) > total Test.truth ts := by
  exact ⟨[⟨0,1,1,0⟩], by decide⟩

-- With all remaining observations favourable, the ceiling still applies.
theorem defer (old new size radius : Nat) (bounded : new ≤ size)
    (low : size ≤ old + 2 * radius) : new ≤ old + 2 * radius := by
  omega

-- Same-input replication can give an arbitrarily large misleading margin.
theorem correlated (n : Nat) :
    total Test.label (List.replicate n (⟨0,1,1,0⟩ : Test Nat)) = n ∧
    total Test.truth (List.replicate n (⟨0,1,1,0⟩ : Test Nat)) = -(n : Int) := by
  induction n with
  | zero => simp [total]
  | succ n ih =>
    simp only [List.replicate_succ, total, List.map_cons, List.sum_cons] at ih ⊢
    simp [gain, point] at ih ⊢
    omega

end SwarmMargin
