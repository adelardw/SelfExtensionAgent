/- A specification for optional addressed diagnostics and paired interventions.
   No Mathlib. A vertex may denote an agent or a group in a fixed revision.
   The host defines eligibility, the cost oracle and the initial ranked list.
   No claim about the accuracy of these inputs, models, or a Python refinement. -/
namespace CollectivePolicy

inductive Channel where
  | peer
  | parent

structure Edge (V : Type) where
  sender : V
  recipient : V
  revision : Nat
  channel : Channel

variable {V : Type}

structure Gate (V : Type) where
  offered : Edge V → Bool
  mayShare : Edge V → Bool
  fresh : Edge V → Bool
  requested : Edge V → Bool

def allowed (g : Gate V) (e : Edge V) : Bool :=
  g.offered e && g.mayShare e && g.fresh e && g.requested e

-- Per-edge additive reservations. A repeated transmission is charged again.
def bill (cost : Edge V → Nat) (xs : List (Edge V)) : Nat := (xs.map cost).sum

def reserve (g : Gate V) (cost : Edge V → Nat) :
    List (Edge V) → Nat → List (Edge V)
  | [], _ => []
  | e :: es, b =>
      if allowed g e = true ∧ cost e ≤ b then
        e :: reserve g cost es (b - cost e)
      else reserve g cost es b

theorem bounded (g : Gate V) (cost : Edge V → Nat)
    (xs : List (Edge V)) (b : Nat) :
    bill cost (reserve g cost xs b) ≤ b := by
  induction xs generalizing b with
  | nil => simp [reserve, bill]
  | cons e es ih =>
    rw [reserve]
    split
    · have h := ih (b - cost e)
      simp only [bill, List.map_cons, List.sum_cons] at *
      omega
    · exact ih b

theorem admissible (g : Gate V) (cost : Edge V → Nat)
    (xs : List (Edge V)) (b : Nat) (e : Edge V)
    (h : e ∈ reserve g cost xs b) :
    e ∈ xs ∧ allowed g e = true := by
  induction xs generalizing b with
  | nil => simp [reserve] at h
  | cons x xs ih =>
    rw [reserve] at h
    split at h
    · rename_i ok
      rcases List.mem_cons.mp h with he | rest
      · subst x
        exact ⟨List.mem_cons_self, ok.1⟩
      · obtain ⟨hx, hy⟩ := ih _ rest
        exact ⟨List.mem_cons_of_mem _ hx, hy⟩
    · obtain ⟨hx, hy⟩ := ih _ h
      exact ⟨List.mem_cons_of_mem _ hx, hy⟩

-- A delivered (possibly reduced) mask cannot add an unauthorized edge.
theorem delivery_gate (g : Gate V) (cost : Edge V → Nat)
    (xs : List (Edge V)) (b : Nat) (delivered : Edge V → Prop)
    (shrinks : ∀ e, delivered e → e ∈ reserve g cost xs b)
    (e : Edge V) (h : delivered e) :
    g.offered e = true ∧ g.mayShare e = true ∧
    g.fresh e = true ∧ g.requested e = true := by
  have ok := (admissible g cost xs b e (shrinks e h)).2
  simpa only [allowed, Bool.and_eq_true, and_assoc] using ok

-- Compare after a common reservation, holding other edges fixed. Re-running
-- reserve after withholding can otherwise invite a different replacement edge.
theorem withhold (xs : List (Edge V)) (remove : Edge V → Bool) (e : Edge V) :
    e ∈ xs.filter (fun x => !(remove x)) ↔ e ∈ xs ∧ remove e = false := by
  simp

theorem withholding_cost (xs : List (Edge V)) (cost : Edge V → Nat)
    (remove : Edge V → Bool) :
    bill cost (xs.filter (fun x => !(remove x))) ≤ bill cost xs := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    cases h : remove x <;>
      simp only [List.filter_cons, h, Bool.not_false, Bool.not_true, if_true,
        Bool.false_eq_true, if_false, bill, List.map_cons, List.sum_cons] at * <;> omega

-- A small catalogue of proposals may contain duplicate masks. The empty
-- plan is always a fallback. Utilities need not be additive or monotone.
def pick (u : List (Edge V) → Int) : List (List (Edge V)) → List (Edge V)
  | [] => []
  | a :: as =>
    let b := pick u as
    if u a > u b then a else b

theorem listed (u : List (Edge V) → Int) (xs : List (List (Edge V))) :
    pick u xs = [] ∨ pick u xs ∈ xs := by
  induction xs with
  | nil => exact .inl rfl
  | cons x xs ih =>
    simp only [pick]
    split
    · exact .inr List.mem_cons_self
    · exact ih.imp_right (List.mem_cons_of_mem _)

theorem best_offered (u : List (Edge V) → Int)
    (xs : List (List (Edge V))) (a : List (Edge V)) (h : a ∈ xs) :
    u a ≤ u (pick u xs) := by
  induction xs with
  | nil => simp at h
  | cons x xs ih =>
    simp only [pick]
    rcases List.mem_cons.mp h with he | rest
    · subst x
      split <;> omega
    · have := ih rest
      split <;> omega

theorem best_bounded (g : Gate V) (cost : Edge V → Nat) (b : Nat)
    (u : List (Edge V) → Int) (xs : List (List (Edge V))) :
    bill cost (pick u (xs.map (fun x => reserve g cost x b))) ≤ b := by
  rcases listed u (xs.map (fun x => reserve g cost x b)) with empty | member
  · rw [empty]
    simp [bill]
  · obtain ⟨x, _, h⟩ := List.mem_map.mp member
    rw [← h]
    exact bounded g cost x b

-- An independently scored pair of continuation slots. The same potential
-- outcomes must be fixed in both allocations. In particular there is no
-- spillover between slots, and all assigned slots receive a score.
structure Slot where
  on : Int
  off : Int

def effect (s : Slot) := s.on - s.off
def contrast (a b : Slot) (firstTreated : Bool) : Int :=
  if firstTreated then a.on - b.off else b.on - a.off

-- Numerators for an equiprobable coin. Divide both sides by two in ℚ.
theorem paired_sum (a b : Slot) :
    contrast a b true + contrast a b false = effect a + effect b := by
  simp [contrast, effect]
  omega

-- Sum over any fixed list of paired snapshots. Each marginal assignment
-- must be fair for the corresponding expectation argument.
theorem across_pairs (xs : List (Slot × Slot)) :
    (xs.map fun p => contrast p.1 p.2 true).sum +
    (xs.map fun p => contrast p.1 p.2 false).sum =
    (xs.map fun p => effect p.1 + effect p.2).sum := by
  induction xs with
  | nil => rfl
  | cons p xs ih =>
    simp only [List.map_cons, List.sum_cons]
    have := paired_sum p.1 p.2
    omega

-- A binary score cannot move by more than the number of slots where an
-- optional intervention could change the input, under the exclusion condition.
theorem exposure_bound (s : Slot) (reachable : Bool)
    (binary : 0 ≤ s.on ∧ s.on ≤ 1 ∧ 0 ≤ s.off ∧ s.off ≤ 1)
    (exclusion : reachable = false → s.on = s.off) :
    - (reachable.toNat : Int) ≤ effect s ∧ effect s ≤ (reachable.toNat : Int) := by
  cases reachable <;> simp [effect] at * <;> omega

structure UnitScore where
  potential : Slot
  reachable : Bool
  binary : 0 ≤ potential.on ∧ potential.on ≤ 1 ∧ 0 ≤ potential.off ∧ potential.off ≤ 1
  exclusion : reachable = false → potential.on = potential.off

theorem exposure_total (xs : List UnitScore) :
    let m := (xs.map fun x => (x.reachable.toNat : Int)).sum
    let d := (xs.map fun x => effect x.potential).sum
    (-m ≤ d ∧ d ≤ m) := by
  induction xs with
  | nil => decide
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons] at *
    have := exposure_bound x.potential x.reachable x.binary x.exclusion
    omega

-- Two messages can be complements. The value 1 for both and 0 otherwise
-- violates the submodular inequality on the two-bit Boolean lattice.
def jointOnly (h v : Bool) := (h && v).toNat
theorem complementarity :
    jointOnly true false + jointOnly false true <
      jointOnly false false + jointOnly true true := by decide

end CollectivePolicy

namespace CollectivePolicy

-- Runtime uses a fresh uniform draw from 0..7, with k of the eight outcomes
-- selecting the card. Condition on pre-draw history (including any earlier
-- interventions). For fixed binary endpoints y1,y0 and 0 < k < 8, multiply
-- the expectation of the inverse-propensity contrast by 8*k*(8-k).
-- This identity is pointwise. It does not assert that observations are iid,
-- that later tasks benefit, or that delivery itself is unconfounded.
theorem adaptive_contrast (k : Int) (lo : 0 < k) (hi : k < 8)
    (y1 y0 : Int) :
    0 < 8 * k * (8 - k) ∧
    k * (8 * y1 * (8 - k)) - (8 - k) * (8 * y0 * k) =
      8 * k * (8 - k) * (y1 - y0) := by
  constructor
  · exact Int.mul_pos (Int.mul_pos (by decide) lo) (by omega)
  · rw [Int.mul_sub _ y1 y0]
    congr 1 <;> ac_rfl

-- No evidence of failure can be erased by joining two partial fixes
-- without verifying the result. Even accepting strict progress only
-- against a stable actual *set* is stronger than accepting fewer failures.
theorem stable_descent (parent child : List Nat)
    (subset : ∀ i, i ∈ child → i ∈ parent)
    (lost : ∃ i, i ∈ parent ∧ i ∉ child)
    (d : child.Nodup) : child.length < parent.length := by
  obtain ⟨i, hi, absent⟩ := lost
  have nodup : (i :: child).Nodup := List.nodup_cons.mpr ⟨absent, d⟩
  have inc : i :: child ⊆ parent := by
    intro j hj
    rcases List.mem_cons.mp hj with equal | mem
    · exact equal.symm ▸ hi
    · exact subset j mem
  exact List.Nodup.length_le_of_subset nodup inc

end CollectivePolicy
