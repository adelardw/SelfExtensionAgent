import Std

/-! Finite oracle model. Keys include the verifier identity and exact input projection.
    A private terminal key is required for every assembled program. -/
namespace Reuse
variable {X K : Type} [DecidableEq K]

def prune (needs : X → List K) (q : K) (xs : List X) :=
  xs.filter (fun x => decide (q ∉ needs x))

theorem exactPruning (needs : X → List K) (answer : K → Bool)
    (ok : X → Bool) (xs : List X) (q : K)
    (necessary : ∀ x, ok x = true → ∀ k ∈ needs x, answer k = true)
    (failed : answer q = false) :
    (prune needs q xs).filter ok = xs.filter ok := by
  unfold prune
  rw [List.filter_filter]
  apply List.filter_congr
  intro x _
  cases hx : ok x with
  | false => simp
  | true =>
    have hn : q ∉ needs x := fun h => by
      have ht := necessary x hx q h
      rw [failed] at ht
      contradiction
    simp [hn]

def charge (c : K → Nat) (ks : List K) := (ks.map c).sum

theorem eraseCost (c : K → Nat) (k : K) (xs : List K) (mem : k ∈ xs) :
    charge c xs = c k + charge c (xs.erase k) := by
  induction xs with
  | nil => simp at mem
  | cons a xs ih =>
    by_cases h : a = k
    · subst a
      simp [charge]
    · rw [List.erase_cons_tail (by simpa using h)]
      have hm : k ∈ xs := by simpa [Ne.symm h] using mem
      have he := ih hm
      simp only [charge, List.map_cons, List.sum_cons] at he ⊢
      omega

theorem traceBound (c : K → Nat) (trace catalog : List K)
    (unique : trace.Nodup) (within : ∀ k ∈ trace, k ∈ catalog) :
    charge c trace ≤ charge c catalog := by
  induction trace generalizing catalog with
  | nil => simp [charge]
  | cons k ks ih =>
    obtain ⟨avoid, distinct⟩ := List.nodup_cons.mp unique
    have sub : ∀ j ∈ ks, j ∈ catalog.erase k := by
      intro j hj
      have ne : j ≠ k := fun e => avoid (e ▸ hj)
      exact (List.mem_erase_of_ne ne).mpr (within j (by simp [hj]))
    rw [eraseCost c k catalog (within k (by simp))]
    exact Nat.add_le_add_left (ih _ distinct sub) _

/-- On the all-local-pass, all-terminal-fail instance, completeness forces
    every private terminal to be queried. The gate then forces all local keys. -/
theorem gatedLowerBound (c : K → Nat) (terminal : X → K) (needs : X → List K)
    (xs : List X) (catalog trace : List K) (unique : catalog.Nodup)
    (covered : ∀ k ∈ catalog, ∃ x ∈ xs, k = terminal x ∨ k ∈ needs x)
    (tested : ∀ x ∈ xs, terminal x ∈ trace)
    (gate : ∀ x ∈ xs, terminal x ∈ trace → ∀ k ∈ needs x, k ∈ trace) :
    charge c catalog ≤ charge c trace := by
  apply traceBound c catalog trace unique
  intro k hk
  obtain ⟨x, hx, h⟩ := covered k hk
  rcases h with ht | hn
  · rw [ht]
    exact tested x hx
  · exact gate x hx (tested x hx) k hn

/-- A never-tested private terminal can change the answer without changing the trace. -/
theorem unqueriedFlip (trace : List K) (q : K) (answer : K → Bool)
    (absent : q ∉ trace) (no : answer q = false) :
    ∃ alt : K → Bool, alt q ≠ answer q ∧ ∀ k ∈ trace, alt k = answer k := by
  refine ⟨fun k => if k = q then true else answer k, by simp [no], ?_⟩
  intro k hk
  have ne : k ≠ q := fun e => absent (e ▸ hk)
  simp [ne]

#print axioms exactPruning
#print axioms traceBound
#print axioms gatedLowerBound
#print axioms unqueriedFlip
end Reuse

namespace Reuse
variable {K : Type} [DecidableEq K]

/-- Every surviving new solution must remove at least one exact binding
    from each recorded failure. The projection forgets fresh versions. -/
def escapes (failures : List (List K)) (kept : List K) : Bool :=
  failures.all fun q => !(q.all fun k => decide (k ∈ kept))

theorem survivesProjection (failures : List (List K)) (kept solved : List K)
    (sub : ∀ k ∈ kept, k ∈ solved)
    (valid : ∀ q ∈ failures, ¬ (∀ k ∈ q, k ∈ solved)) :
    escapes failures kept = true := by
  apply List.all_eq_true.mpr
  intro q hq
  have h : (q.all fun k => decide (k ∈ kept)) ≠ true := by
    intro all
    exact valid q hq fun k hk => sub k (of_decide_eq_true (List.all_eq_true.mp all k hk))
  simp [Bool.eq_false_iff.mpr h]

def lower (failures : List (List K)) : List (Nat × List K) → Nat → Nat
  | [], cap => cap
  | (price,kept) :: tail, cap =>
    lower failures tail (if escapes failures kept then min price cap else cap)

theorem lowerCap (failures : List (List K)) (rows : List (Nat × List K)) (cap : Nat) :
    lower failures rows cap ≤ cap := by
  induction rows generalizing cap with
  | nil => simp [lower]
  | cons row tail ih =>
    rcases row with ⟨price, kept⟩
    rw [lower]
    apply Nat.le_trans (ih _)
    split
    · exact Nat.min_le_right _ _
    · exact Nat.le_refl _

/-- Applies to a finite repair catalog containing the projection of the solution
    at its refresh price. The sentinel cap can be the sum of all refresh prices. -/
theorem refreshLowerBound (failures : List (List K)) (rows : List (Nat × List K))
    (cap price : Nat) (kept solved : List K)
    (sub : ∀ k ∈ kept, k ∈ solved)
    (valid : ∀ q ∈ failures, ¬ (∀ k ∈ q, k ∈ solved))
    (listed : (price,kept) ∈ rows) :
    lower failures rows cap ≤ price := by
  have ok := survivesProjection failures kept solved sub valid
  induction rows generalizing cap with
  | nil => simp at listed
  | cons row tail ih =>
    rcases List.mem_cons.mp listed with h | h
    · subst row
      simp only [lower, ok, if_true]
      exact Nat.le_trans (lowerCap _ _ _) (Nat.min_le_left _ _)
    · rcases row with ⟨cost, s⟩
      rw [lower]
      exact ih _ h

#print axioms refreshLowerBound
end Reuse
