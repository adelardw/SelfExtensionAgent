import Std

namespace Inquiry
-- Same number of observed outcomes. Abstentions are outside the panel.
-- Rebalancing an ordered split cannot reduce the number of separated pairs.
theorem balanced {a b c d : Nat} (order : c ≤ d) (same : a+b = c+d)
    (smaller : d ≤ b) : a*b ≤ c*d := by
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le smaller
  have hc : c = a + k := by omega
  have h := Nat.mul_le_mul_right k (show a ≤ d by omega)
  rw [hk, hc, Nat.mul_add, Nat.add_mul, Nat.mul_comm k d]
  omega

variable {A T M : Type}
-- A signature consists of the known binary observations; unknown is explicit.
def Same (obs : A → T → Option Bool) (ts : List T) (x y : A) :=
  ∀ t ∈ ts, obs x t = obs y t

theorem refine {obs : A → T → Option Bool} {ts : List T} {x y : A} {t : T}
    (tie : Same obs ts x y) (yes : obs x t = some true) (no : obs y t = some false) :
    (∀ a b, Same obs (t::ts) a b → Same obs ts a b) ∧
    (Same obs ts x y ∧ ¬ Same obs (t::ts) x y) := by
  refine ⟨fun _ _ h z hz => h z (List.mem_cons_of_mem _ hz), tie, ?_⟩
  intro h
  have bad := h t (by simp)
  simp [yes, no] at bad

-- Pool can contain assembled outputs of arbitrarily many nested teams.
-- Conditional correctness AND availability across a family of models.
def survives (obs : A → T → Option Bool) (ts : List T) (x : A) :=
  ∀ t ∈ ts, obs x t = some true

theorem model_invariant (eligible : M → Prop) (pool : M → List A)
    (valid : A → Prop) (obs : A → T → Option Bool) (ts : M → List T)
    (coverage : ∀ m, eligible m → ∃ x ∈ pool m, valid x)
    (sound : ∀ m, eligible m → ∀ x ∈ pool m, valid x → survives obs (ts m) x)
    (distinguish : ∀ m, eligible m → ∀ x ∈ pool m, ∀ y ∈ pool m, valid x →
        ¬ valid y → ¬ Same obs (ts m) x y) :
    ∀ m, eligible m → (∃ x ∈ pool m, survives obs (ts m) x) ∧
      (∀ y ∈ pool m, survives obs (ts m) y → valid y) := by
  intro m hm
  obtain ⟨x, hx, vx⟩ := coverage m hm
  have sx := sound m hm x hx vx
  refine ⟨⟨x,hx,sx⟩, ?_⟩
  intro y hy sy
  apply Classical.byContradiction
  intro bad
  exact distinguish m hm x hx y hy vx bad
    (fun t ht => (sx t ht).trans (sy t ht).symm)

#print axioms balanced
#print axioms refine
#print axioms model_invariant
end Inquiry

namespace Inquiry

-- For every finite screening length there are two generators indistinguishable
-- on the whole screen, even perfect there, but with different target coverage.
theorem finite_screen (n : Nat) :
    ∃ good weak : Nat → Bool,
      (∀ i, i < n → good i = true ∧ weak i = true) ∧
      good n = true ∧ weak n = false := by
  refine ⟨fun _ => true, fun i => decide (i < n), ?_, rfl, ?_⟩
  · intro i hi
    simp [hi]
  · simp

-- Given a fixed pool of unknown task worlds, each informative experiment
-- eliminates at least one world. Uninformative steps consume separate fuel.
variable {W : Type}
inductive Path : List W → List W → Nat → Nat → Prop where
  | start (xs) : Path xs xs 0 0
  | test {xs ys z q i} (prev : Path xs ys q i) (keep : W → Bool)
      (member : z ∈ ys) (excluded : keep z = false) :
      Path xs (ys.filter keep) (q+1) i
  | retry {xs ys q i} (prev : Path xs ys q i) : Path xs ys (q+1) (i+1)

theorem breakdown {xs ys : List W} {q i : Nat} (run : Path xs ys q i) :
    q + ys.length ≤ xs.length + i := by
  induction run with
  | start => omega
  | retry _ ih => omega
  | @test ys z q i prev keep member excluded ih =>
    have lt : (ys.filter keep).length < ys.length := by
      clear ih prev
      induction ys with
      | nil => simp at member
      | cons a t step =>
        rcases List.mem_cons.mp member with e | h
        · subst a
          have := List.length_filter_le keep t
          simp [List.filter, excluded]
          omega
        · have := step h
          cases eq : keep a
          · simpa only [List.filter,eq,Bool.false_eq_true,if_false,List.length_cons] using Nat.lt_succ_of_lt this
          · simpa only [List.filter,eq,if_true,List.length_cons] using Nat.succ_lt_succ this
    omega

#print axioms finite_screen
#print axioms breakdown
end Inquiry
