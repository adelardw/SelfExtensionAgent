import Std

/- A trajectory is a finite list of archived candidates, a nominated revision
   (if any), and the combined live/status/budget gate. The audit predicate is
   external. Requiring membership even for delivery rules out phantom hits. -/
namespace Contrast.Delivery

structure Run where
  candidates : List Nat
  chosen : Option Nat
  gate : Bool

abbrev Audit := Nat → Bool

def available (p : Audit) (r : Run) : Bool := r.candidates.any p

def submitted (p : Audit) (r : Run) : Bool :=
  match r.chosen with
  | none => false
  | some h => r.gate && r.candidates.contains h && p h

def missed (p : Audit) (r : Run) := available p r && !submitted p r

def count (f : Run → Bool) (xs : List Run) : Nat := (xs.filter f).length

theorem included (p : Audit) (r : Run) :
    submitted p r = true → available p r = true := by
  intro h
  unfold submitted at h
  split at h
  · contradiction
  · rename_i id _
    simp at h
    exact List.any_eq_true.mpr ⟨id, h.1.2, h.2⟩

theorem partition (p : Audit) (xs : List Run) :
    count (available p) xs = count (submitted p) xs + count (missed p) xs := by
  induction xs with
  | nil => simp [count]
  | cons r rs ih =>
    have inc := included p r
    cases a : available p r <;> cases b : submitted p r <;>
      simp_all [count, missed] <;> omega

/-- A new selector with the same candidate sets cannot gain more than the
    missed successes. This bound allows perfect knowledge and free integration. -/
theorem selectionGain (p : Audit) (xs : List Run) (select : Run → Run)
    (fixed : ∀ r, (select r).candidates = r.candidates) :
    count (submitted p) (xs.map select) ≤
      count (submitted p) xs + count (missed p) xs := by
  have invariant : count (available p) (xs.map select) = count (available p) xs := by
    induction xs with
    | nil => rfl
    | cons r rs ih =>
      have eq : available p (select r) = available p r := by simp [available, fixed]
      cases h : available p r <;> simp [count, eq, h] at ih ⊢ <;> exact ih
  rw [← partition p xs, ← invariant, partition p (xs.map select)]
  omega

end Contrast.Delivery
#print axioms Contrast.Delivery.selectionGain

/- A sensitivity analysis for missing outcomes. Only the flagged slots may
   change. Pairwise contrasts are evaluated on a duplicated list when necessary
   to give every exercise equal integer weight. No model is assumed for loss. -/
namespace Contrast.Sensitivity

structure Slot where
  observed : Bool
  flagged : Bool

def lower (s : Slot) := s.observed && !s.flagged
def upper (s : Slot) := s.observed || s.flagged

def Compatible (f : Slot → Bool) := ∀ s, s.flagged = false → f s = s.observed

def hits (f : Slot → Bool) (xs : List Slot) : Int := (xs.filter f).length

theorem bounds (xs : List Slot) (f : Slot → Bool) (hf : Compatible f) :
    hits lower xs ≤ hits f xs ∧ hits f xs ≤ hits upper xs := by
  induction xs with
  | nil => simp [hits]
  | cons s xs ih =>
    cases s with
    | mk observed flagged =>
      have same := hf ⟨observed,flagged⟩
      cases h : f ⟨observed,flagged⟩ <;> cases observed <;> cases flagged <;>
        simp_all [lower, upper, hits] <;> omega

theorem paired (xs ys : List Slot) (f g : Slot → Bool)
    (hf : Compatible f) (hg : Compatible g) :
    hits lower xs - hits upper ys ≤ hits f xs - hits g ys ∧
    hits f xs - hits g ys ≤ hits upper xs - hits lower ys := by
  have hx := bounds xs f hf
  have hy := bounds ys g hg
  omega

theorem attainable : Compatible lower ∧ Compatible upper := by
  constructor <;> intro s hs <;> simp [hs, lower, upper]

end Contrast.Sensitivity
#print axioms Contrast.Sensitivity.paired

/- If the second policy delivered a hit while the owner's archive has none,
   every fixed-archive owner selector loses this particular pair. Count losses
   even when a selector could trade gains on other pairs for them. -/
namespace Contrast.Delivery

def beyond (p : Audit) (b : Run × Run) : Bool :=
  submitted p b.2 && !available p b.1

def win (p : Audit) (f : Run → Run) (b : Run × Run) : Bool :=
  submitted p b.2 && !submitted p (f b.1)

theorem unavoidable (p : Audit) (pairs : List (Run × Run)) (f : Run → Run)
    (fixed : ∀ r, (f r).candidates = r.candidates) :
    (pairs.filter (beyond p)).length ≤ (pairs.filter (win p f)).length := by
  induction pairs with
  | nil => simp
  | cons b xs ih =>
    have inc : beyond p b = true → win p f b = true := by
      intro h
      have eq : available p (f b.1) = available p b.1 := by simp [available, fixed]
      have h' := included p (f b.1)
      simp [beyond] at h
      cases a : submitted p (f b.1) <;> simp_all [win]
    cases a : beyond p b <;> cases c : win p f b <;> simp_all <;> omega

end Contrast.Delivery
#print axioms Contrast.Delivery.unavoidable
