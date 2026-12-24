import Std

/- Integer score used for one branch. gain includes the prior and cost is positive.
   Correctness concerns dispatch against a proxy, not the true success probability. -/
namespace Utility

def value (gain cost repeats : Nat) := (1000 * gain) / (cost * (1 + repeats))
def threshold (stalls remaining : Nat) := 90 + 55 * stalls + 480000 / remaining

theorem dispatch_iff (gain cost repeats floor : Nat) (hc : 0 < cost) :
    floor < value gain cost repeats ↔
      (floor + 1) * (cost * (1 + repeats)) ≤ 1000 * gain := by
  have pos : 0 < cost * (1 + repeats) := Nat.mul_pos hc (by omega)
  exact Nat.le_div_iff_mul_le pos

theorem stall_penalty (n left : Nat) :
    threshold (n+1) left = threshold n left + 55 := by
  unfold threshold
  omega

theorem no_reward (gain cost repeats extra : Nat) (hc : 0 < cost) :
    value gain (cost+extra) repeats ≤ value gain cost repeats := by
  apply Nat.div_le_div_left
  · exact Nat.mul_le_mul_right _ (by omega)
  · exact Nat.mul_pos hc (by omega)

theorem duplicate (gain cost repeats : Nat) (hc : 0 < cost) :
    value gain cost (repeats+1) ≤ value gain cost repeats := by
  apply Nat.div_le_div_left
  · exact Nat.mul_le_mul_left _ (by omega)
  · exact Nat.mul_pos hc (by omega)

/- If both action estimates and the parent estimate are within e of true utility,
   the selected action is within 2e of any alternative. A margin larger than 2e
   certifies strict improvement over that alternative, conditional on calibration. -/
theorem regret {A : Type} (score actual : A → Int) (pick : A) (e : Int)
    (best : ∀ a, score a ≤ score pick)
    (lo : ∀ a, score a - e ≤ actual a)
    (hi : ∀ a, actual a ≤ score a + e) (other : A) :
    actual other - actual pick ≤ 2 * e := by
  have := best other
  have := lo pick
  have := hi other
  omega

theorem margin {A : Type} (score actual : A → Int) (pick parent : A) (e : Int)
    (gap : score pick - score parent > 2 * e)
    (lo : score pick - e ≤ actual pick)
    (hi : actual parent ≤ score parent + e) :
    actual parent < actual pick := by omega

#print axioms dispatch_iff
#print axioms no_reward
#print axioms duplicate
#print axioms regret
#print axioms margin
end Utility
