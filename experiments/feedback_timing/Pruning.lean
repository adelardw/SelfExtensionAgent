import Std

/- A checked reason to abandon a search prefix. Every capacity must finish
   at zero. This assumption is essential, including at a terminal state. -/
namespace Pruning

def Fill : List Nat → List Nat → Prop
  | [], caps => ∀ r ∈ caps, r = 0
  | w :: ws, caps =>
    ∃ c ∈ caps, w ≤ c ∧ Fill ws ((c-w) :: caps.erase c)

def sums : List Nat → Nat
  | [] => 1
  | w :: ws => sums ws ||| (sums ws <<< w)

theorem necessary {ws caps : List Nat} (ok : Fill ws caps) :
    ∀ r ∈ caps, (sums ws).testBit r = true := by
  induction ws generalizing caps with
  | nil =>
    intro r hr
    rw [ok r hr]
    exact Nat.testBit_one_zero
  | cons w ws ih =>
    obtain ⟨c,hc,hw,rest⟩ := ok
    intro r hr
    rw [sums, Nat.testBit_or, Nat.testBit_shiftLeft]
    rcases List.mem_cons.mp ((List.perm_cons_erase hc).mem_iff.mp hr) with h | h
    · subst r
      exact Bool.or_eq_true _ _ |>.mpr (.inr (Bool.and_eq_true _ _ |>.mpr
        ⟨decide_eq_true hw, ih rest _ List.mem_cons_self⟩))
    · exact Bool.or_eq_true _ _ |>.mpr (.inl
        (ih rest _ (List.mem_cons_of_mem _ h)))

theorem reject_changed {ws caps : List Nat} {c w : Nat}
    (miss : (sums ws).testBit (c-w) = false) :
    ¬ Fill ws ((c-w) :: caps.erase c) := by
  intro ok
  have := necessary ok _ List.mem_cons_self
  simp [miss] at this

theorem reject_any {ws caps : List Nat}
    (miss : caps.all (sums ws).testBit = false) : ¬ Fill ws caps := by
  intro ok
  have yes := List.all_eq_true.mpr (necessary ok)
  rw [yes] at miss
  contradiction

-- Skipping a dead branch preserves existence under unrestricted search.
def Guarded : List Nat → List Nat → Prop
  | [], caps => ∀ r ∈ caps, r = 0
  | w :: ws, caps =>
    ∃ c ∈ caps, w ≤ c ∧ (sums ws).testBit (c-w) = true ∧
        Guarded ws ((c-w) :: caps.erase c)

theorem preserves (ws caps : List Nat) : Guarded ws caps ↔ Fill ws caps := by
  induction ws generalizing caps with
  | nil => rfl
  | cons w ws ih =>
    constructor
    · rintro ⟨c,hc,hw,_,ok⟩
      exact ⟨c,hc,hw,(ih _).mp ok⟩
    · rintro ⟨c,hc,hw,ok⟩
      exact ⟨c,hc,hw,necessary ok _ List.mem_cons_self,(ih _).mpr ok⟩

-- A concrete warning against an unconditional "passes => feasible" rule.
-- Each of the two bins could individually take the single item.
example : [2,2].all (sums [2]).testBit = true ∧ ¬ Fill [2] [2,2] := by
  constructor
  · decide
  · simp [Fill]

#print axioms necessary
#print axioms reject_any
#print axioms preserves
end Pruning

namespace Pruning

-- Inclusive accounting. Each nonterminal assignment on the successful
-- path has to pass every check. Backtracking only adds work.
inductive Successful (checks : Nat) : Nat → Nat → Prop where
  | last (cost : Nat) (h : 1 ≤ cost) : Successful checks 1 cost
  | step {n tail : Nat} (extra : Nat) (rest : Successful checks n tail) :
      Successful checks (n+1) (1 + checks + extra + tail)

theorem path_floor {checks n used : Nat} (h : Successful checks n used) :
    n + (n-1)*checks ≤ used := by
  induction h with
  | last cost hc => simpa
  | @step n tail extra rest ih =>
    have pos : 0 < n := by cases rest <;> omega
    have eq : n * checks = (n-1) * checks + checks := by
      conv => lhs; lhs; rw [← Nat.sub_add_cancel pos]
      rw [Nat.add_mul, Nat.one_mul]
    rw [Nat.add_sub_cancel, eq]
    omega

def minimum (pre n checks : Nat) := pre + n + (n-1)*checks

theorem excluded {pre n checks limit : Nat} (h : limit < minimum pre n checks) :
    ¬ ∃ cost, Successful checks n cost ∧ pre + cost ≤ limit := by
  rintro ⟨cost,ok,cap⟩
  have := path_floor ok
  unfold minimum at h
  omega

theorem impossible : minimum 18 18 6 = 138 ∧ minimum 21 21 7 = 182 ∧
    (¬ ∃ c, Successful 6 18 c ∧ 18 + c ≤ 128) ∧
    (¬ ∃ c, Successful 7 21 c ∧ 21 + c ≤ 128) :=
  ⟨rfl,rfl,excluded (by decide),excluded (by decide)⟩

#print axioms impossible
end Pruning
