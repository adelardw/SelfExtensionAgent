import Std

/- A completed trajectory has a conservative charge, and a binary delivery outcome.
   The queue cannot look at this outcome before reserving the next full allowance. -/
namespace Contrast.Backlog

structure Job where
  tokens : Nat
  hit : Bool

def debit (jobs : List Job) : Nat := (jobs.map Job.tokens).sum

def admitted (reserve : Nat) : Nat → List Job → List Job
  | _, [] => []
  | budget, j :: rest =>
    if reserve ≤ budget then j :: admitted reserve (budget - j.tokens) rest
    else []

theorem sound (reserve budget : Nat) (jobs : List Job)
    (h : ∀ j ∈ jobs, j.tokens ≤ reserve) :
    debit (admitted reserve budget jobs) ≤ budget := by
  induction jobs generalizing budget with
  | nil => simp [admitted, debit]
  | cons j rest ih =>
    have hj := h j (by simp)
    have ht := ih (budget - j.tokens) (by
      intro x hx
      exact h x (by simp [hx]))
    rw [admitted]
    split
    · simp [debit] at ht ⊢
      omega
    · simp [debit]

/-- Exactly the prefix whose successive reservations fit can run. -/
theorem reaches (reserve budget : Nat) (before : List Job) (j : Job)
    (after : List Job) (h : ∀ x ∈ before, x.tokens ≤ reserve) :
    before.length < (admitted reserve budget (before ++ j :: after)).length ↔
      debit before + reserve ≤ budget := by
  induction before generalizing budget with
  | nil =>
    simp only [List.nil_append, List.length_nil, admitted, debit, List.map_nil, List.sum_nil]
    split <;> simp_all
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (budget - x.tokens) (by
      intro y hy
      exact h y (by simp [hy]))
    rw [List.cons_append, admitted]
    split
    · simp only [List.length_cons, Nat.succ_lt_succ_iff]
      rw [ht]
      simp only [debit, List.map_cons, List.sum_cons]
      omega
    · simp only [List.length_cons, List.length_nil, debit, List.map_cons, List.sum_cons]
      omega

end Contrast.Backlog

namespace Contrast.Agreement

/- First wins ties, invalid lines are absent. A third answer cannot overturn
   two equal valid lines, including when all three copies are wrong. -/
def vote {α : Type} [DecidableEq α] (a b c : Option α) : Option α :=
  if b.isSome && b == c then b else a.or (b.or c)

def early {α : Type} [DecidableEq α] (a b : Option α) (next : Unit → Option α) :
    Option α :=
  if a.isSome && a == b then a else vote a b (next ())

theorem same {α : Type} [DecidableEq α] (a b : Option α) (next : Unit → Option α) :
    early a b next = vote a b (next ()) := by
  unfold early
  split
  · rename_i h
    simp at h
    obtain ⟨_, rfl⟩ := h
    cases a <;> simp_all [vote]
  · rfl

end Contrast.Agreement
#print axioms Contrast.Backlog.sound
#print axioms Contrast.Backlog.reaches
#print axioms Contrast.Agreement.same

namespace Contrast.Gates

/- An audited success requires an offer, even when the audit is run later.
   The accounting also holds under any nonnegative integer replication weights. -/
structure Counts where
  offers : Nat
  hits : Nat
  subset : hits ≤ offers

def falseOffers (x : Counts) : Int := (x.offers : Int) - x.hits

theorem improvement (x y : Counts) :
    x.hits < y.hits ↔ falseOffers y - falseOffers x < (y.offers : Int) - x.offers := by
  unfold falseOffers
  omega

/-- Two panels with any specified offer counts and no additional observations
    can exhibit every integer strict difference between the two extremes. -/
theorem sharp (a b : Nat) (d : Int) (lo : -(a : Int) ≤ d) (hi : d ≤ (b : Int)) :
    ∃ x y : Counts, x.offers = a ∧ y.offers = b ∧ (y.hits : Int) - x.hits = d := by
  refine ⟨⟨a, (-d).toNat, by omega⟩, ⟨b, d.toNat, by omega⟩, rfl, rfl, ?_⟩
  simp only
  omega

end Contrast.Gates
#print axioms Contrast.Gates.improvement
#print axioms Contrast.Gates.sharp
