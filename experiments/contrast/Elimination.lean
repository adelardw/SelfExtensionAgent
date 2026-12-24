import Std

/- The bank lists eligible programs, including duplicates. A full match here
   concerns only the declared probes. Held-out correctness is a separate matter. -/
namespace Contrast

structure Panel (Program Probe Value : Type) where
  probes : List Probe
  output : Program → Probe → Value
  reference : Probe → Value

namespace Panel
variable {Program Probe Value : Type} [DecidableEq Value]
variable (t : Panel Program Probe Value)

def passes (p : Probe) (x : Program) := decide (t.output x p = t.reference p)
def full (x : Program) := t.probes.all fun p => t.passes p x
def query (p : Probe) (bank : List Program) := bank.filter (t.passes p)

def splits (bank : List Program) (p : Probe) : Prop :=
  ∃ x ∈ bank, ∃ y ∈ bank, t.output x p ≠ t.output y p

def unanimous (bank : List Program) : Prop :=
  ∀ p ∈ t.probes, ∀ x ∈ bank, ∀ y ∈ bank, t.output x p = t.output y p

-- Only informative requests are counted. The probe may depend on the entire history.
inductive Chain : List Program → Nat → List Program → Prop where
  | start (bank) : Chain bank 0 bank
  | step {bank n live p} : Chain bank n live → p ∈ t.probes → t.splits live p →
      Chain bank (n + 1) (t.query p live)

variable {t} {bank live : List Program} {p : Probe} {n : Nat}

theorem shrinks (split : t.splits bank p) :
    (t.query p bank).length < bank.length := by
  obtain ⟨x, hx, y, hy, different⟩ := split
  apply Nat.lt_of_not_ge
  intro le
  have sub : (t.query p bank).Sublist bank := List.filter_sublist
  have all := List.filter_eq_self.mp (sub.eq_of_length_le le)
  exact different ((of_decide_eq_true (all x hx)).trans (of_decide_eq_true (all y hy)).symm)

theorem preserves (hp : p ∈ t.probes) :
    (t.query p bank).filter t.full = bank.filter t.full := by
  unfold query
  rw [List.filter_filter]
  congr 1
  funext x
  cases h : t.full x with
  | false => rfl
  | true => exact List.all_eq_true.mp h p hp

theorem invariant (run : t.Chain bank n live) :
    live.filter t.full = bank.filter t.full ∧ live.length + n ≤ bank.length := by
  induction run with
  | start => simp
  | step prior hp split ih =>
    exact ⟨(preserves hp).trans ih.1, by have := shrinks split; omega⟩

theorem survives (run : t.Chain bank n live)
    (existsFull : ∃ x ∈ bank, t.full x = true) :
    ∃ x ∈ live, t.full x = true := by
  obtain ⟨x, hx⟩ := existsFull
  refine ⟨x, List.mem_filter.mp ?_⟩
  rw [(invariant run).1]
  exact List.mem_filter.mpr hx

theorem queryBound (run : t.Chain bank n live)
    (existsFull : ∃ x ∈ bank, t.full x = true) : n ≤ bank.length - 1 := by
  obtain ⟨_, hx, _⟩ := survives run existsFull
  have := List.length_pos_of_mem hx
  have := (invariant run).2
  omega

theorem terminalBank (run : t.Chain bank n live)
    (existsFull : ∃ x ∈ bank, t.full x = true) (done : t.unanimous live) :
    live = bank.filter t.full := by
  obtain ⟨x, hx, right⟩ := survives run existsFull
  rw [← (invariant run).1]
  apply Eq.symm
  refine List.filter_eq_self.mpr fun y hy => List.all_eq_true.mpr fun p hp => ?_
  have h : t.passes p x = true := List.all_eq_true.mp right p hp
  unfold passes at h ⊢
  rw [done p hp y hy x hx]
  exact h

theorem firstFull (run : t.Chain bank n live)
    (existsFull : ∃ x ∈ bank, t.full x = true) (done : t.unanimous live) :
    live.head? = bank.find? t.full := by
  rw [terminalBank run existsFull done, List.head?_filter]

end Panel
end Contrast

#print axioms Contrast.Panel.shrinks
#print axioms Contrast.Panel.preserves
#print axioms Contrast.Panel.invariant
#print axioms Contrast.Panel.survives
#print axioms Contrast.Panel.queryBound
#print axioms Contrast.Panel.terminalBank
#print axioms Contrast.Panel.firstFull
