import Std
namespace PairedExchange

-- With k successes and m failures in n=k+m equally likely outcomes, division
-- by 2*n^2 yields the expected pair mean. The mean is p, the maximum
-- exceeds p by p*(1-p), for p=k/n and independent identically distributed trials.
theorem pair_mean (k m : Nat) :
    k*m + m*k + 2*(k*k) = 2*(k*(k+m)) := by
  simp only [Nat.mul_add, Nat.two_mul]
  ac_rfl

theorem pair_max (k m : Nat) :
    k*m + m*k + k*k = k*(k+m) + k*m := by
  rw [Nat.mul_add]
  ac_rfl

-- Replicating all members preserves their mean via cross-multiplication.
theorem replicate_mean (total : Int) (n r : Nat) :
    (r:Int) * total * n = total * ((r:Int) * n) := by
  ac_rfl

-- Contrast is a sufficient statistic for two probes on a ternary domain.
inductive Choice where | a | b | other
  deriving DecidableEq

def peer (x : Choice) : Bool × Bool := (decide (x = .b), decide (x = .a))

def restore (bits : Bool × Bool) : Choice :=
  if bits.1 then .b else if bits.2 then .a else .other

theorem reconstruct (x : Choice) : restore (peer x) = x := by
  cases x <;> rfl

theorem reconstruct_all {n : Nat} (x : Fin n → Choice) :
    (fun i => restore (peer (x i))) = x := by
  funext i
  exact reconstruct (x i)

theorem one_probe_ambiguous (solver : Bool → Choice) :
    ∃ x : Choice, solver (decide (x = .a)) ≠ x := by
  cases h : solver false with
  | a => exact ⟨.b, by simp [h]⟩
  | b => exact ⟨.other, by simp [h]⟩
  | other => exact ⟨.b, by simp [h]⟩

end PairedExchange
