import Std
namespace RecursiveBudget

-- A trace is a forest of siblings. Each node reserves its own model slots
-- before it can delegate, and divides the rest between children and siblings.
inductive Forest where
  | empty
  | branch (slots : Nat) (children siblings : Forest)

def spent : Forest → Nat
  | .empty => 0
  | .branch n c s => n + spent c + spent s

inductive Admitted : Forest → Nat → Prop where
  | empty (budget : Nat) : Admitted .empty budget
  | branch {n b c s x y} :
      0 < n → n + x + y ≤ b → Admitted c x → Admitted s y →
      Admitted (.branch n c s) b

theorem reserve_preserved {f : Forest} {b reserve : Nat}
    (admission : Admitted f b) :
    spent f + reserve ≤ b + reserve := by
  induction admission with
  | empty => simp [spent]
  | branch _ _ _ _ ih isib =>
    simp only [spent]
    omega

theorem failure_charged {n b c s x y : Nat} (h : n + x + y ≤ b)
    (failed : c ≤ x) (rest : s ≤ y) : n + c + s ≤ b := by omega

def twice (a b ab : Int) := a + ab - b

theorem credit_conservation (a b ab : Int) :
    twice a b ab + twice b a ab = 2 * ab := by
  unfold twice
  omega
#print axioms reserve_preserved
#print axioms credit_conservation
end RecursiveBudget

namespace RecursiveBudget

-- A wave is charged before the outcome is known. A final return consumes
-- the one outstanding slot. An interrupted or successful run may stop early.
inductive Run : Nat → Nat → Nat → Prop where
  | stop (left : Nat) : Run left 0 left
  | wave {left width used rest : Nat} :
      0 < width → width < left → Run (left - width) used rest →
      Run left (width + used) rest
  | integrate : Run 1 1 0

theorem exact_accounting {budget used rest : Nat} (h : Run budget used rest) :
    used + rest = budget := by
  induction h with
  | stop => omega
  | wave _ _ _ ih => omega
  | integrate => omega

-- If all available slots were spent, the trace necessarily ended by integration.
inductive Returned : Nat → Nat → Prop where
  | last : Returned 1 1
  | earlier {b w u : Nat} :
      0 < w → w < b → Returned (b - w) u → Returned b (w + u)

theorem exhausted_returns {b u r : Nat} (h : Run b u r) (active : 0 < b) (done : r = 0) :
    Returned b u := by
  induction h with
  | stop => omega
  | wave pos lt _ ih => exact .earlier pos lt (ih (by omega) done)
  | integrate => exact .last

#print axioms exact_accounting
#print axioms exhausted_returns
end RecursiveBudget
