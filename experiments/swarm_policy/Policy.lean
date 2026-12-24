import Std

/- Coverage of a fixed portfolio. A hit is an accepted preview in a fixed
   environment. Changing a prompt or truncating the portfolio is outside
   the equivalence claim. -/
namespace WorkerPortfolio

def bit (a : Bool) : Nat := if a then 1 else 0

def pivot (a earlier : Bool) := bit (a && !earlier)

/-- Sum over all six orders with a as focal worker. -/
def pivots (a b c : Bool) : Nat :=
  pivot a false + pivot a false +
  pivot a b + pivot a c +
  pivot a (b || c) + pivot a (c || b)

theorem exact_shapley (a b c : Bool) :
    pivots a b c =
      if a then 6 / (bit a + bit b + bit c) else 0 := by
  cases a <;> cases b <;> cases c <;> decide

theorem credit_conserved (a b c : Bool) :
    pivots a b c + pivots b a c + pivots c a b = 6 * bit (a || b || c) := by
  cases a <;> cases b <;> cases c <;> decide

structure Wave where
  hit : Bool
  cost : Nat

def stopped : List Wave → Bool × Nat
  | [] => (false, 0)
  | w :: rest =>
    if w.hit then (true, w.cost)
    else ((stopped rest).1, w.cost + (stopped rest).2)

def fullCost (ws : List Wave) := (ws.map Wave.cost).sum

theorem early_stop (ws : List Wave) :
    (stopped ws).1 = ws.any Wave.hit ∧ (stopped ws).2 ≤ fullCost ws := by
  induction ws with
  | nil => simp [stopped, fullCost]
  | cons w rest ih =>
    cases h : w.hit
    · simp [stopped, h, ih.left, fullCost]
      exact ih.right
    · simp [stopped, h, fullCost]

theorem integration_reserve (ws : List Wave) (keep cap : Nat)
    (admission : fullCost ws + keep ≤ cap) :
    (stopped ws).2 + keep ≤ cap :=
  Nat.le_trans (Nat.add_le_add_right (early_stop ws).right keep) admission

#print axioms exact_shapley
#print axioms credit_conserved
#print axioms early_stop
#print axioms integration_reserve
end WorkerPortfolio
