import Std

/-! Policy lemmas. They do not model Python's sandbox or Decimal rounding.
    A witness is relative to the given comparison, never a proof of global accuracy. -/
namespace IndependentReferences

def shared {A : Type} (eq : A → A → Bool) (x y ref : A) : Bool :=
  eq x y && !eq x ref && !eq y ref

theorem catches_agreed_error {A : Type} (eq : A → A → Bool) (x y ref : A)
    (agree : eq x y = true) (badX : eq x ref = false) (badY : eq y ref = false) :
    shared eq x y ref = true := by
  simp [shared, agree, badX, badY]

theorem no_flag_when_one_matches {A : Type} (eq : A → A → Bool) (x y ref : A)
    (ok : eq x ref = true ∨ eq y ref = true) : shared eq x y ref = false := by
  rcases ok with hx | hy
  · simp [shared, hx]
  · simp [shared, hy]

def credit (passed disputed : Bool) : Bool := passed && !disputed

theorem no_disputed_credit (passed : Bool) : credit passed true = false := by
  simp [credit]

-- If a separate error bound e for the reference is available, |x-r| > t+e
-- is a sound exclusion for absolute tolerance t. Agreement of two precisions
-- alone does not supply that bound.
theorem sound_exclusion (x r truth t e : Int)
    (bound : -e ≤ r - truth ∧ r - truth ≤ e)
    (failed : x - r > t + e ∨ r - x > t + e) :
    x - truth > t ∨ truth - x > t := by omega

theorem convergence_alone_insufficient (k : Nat) :
    ∃ (a : Nat → Nat) (truth : Nat),
      a k = a (k+1) ∧ a k ≠ truth ∧ (∀ n, k + 1 < n → a n = truth) := by
  refine ⟨fun n => if n ≤ k+1 then 0 else 1, 1, ?_⟩
  simp only
  constructor
  · simp
  constructor
  · simp
  · intro n hn
    simp [Nat.not_le.mpr hn]

end IndependentReferences
