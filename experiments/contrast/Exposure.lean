import Std

/- What can one change to routing achieve if unchanged requests share one response?
   All counts are integers. No probabilistic independence between blocks is needed. -/
namespace Contrast.Exposure

structure Block where
  id : Nat
  changes : Bool
  baseline : Bool

abbrev Score := Block → Bool

def count (f : Score) (xs : List Block) : Nat := (xs.filter f).length

def upside (b : Block) := b.changes && !b.baseline
def downside (b : Block) := b.changes && b.baseline

def best (b : Block) := b.changes || b.baseline
def worst (b : Block) := !b.changes && b.baseline

def Coupled (f : Score) := ∀ b, b.changes = false → f b = b.baseline

theorem upper (xs : List Block) (f : Score) (h : Coupled f) :
    count f xs ≤ count Block.baseline xs + count upside xs := by
  induction xs with
  | nil => simp [count]
  | cons b xs ih =>
    cases b with
    | mk id changes baseline =>
      have same := h ⟨id,changes,baseline⟩
      cases val : f ⟨id,changes,baseline⟩ <;> cases changes <;> cases baseline <;>
        simp_all [count, upside] <;> omega

theorem lower (xs : List Block) (f : Score) (h : Coupled f) :
    count Block.baseline xs ≤ count f xs + count downside xs := by
  induction xs with
  | nil => simp [count]
  | cons b xs ih =>
    cases b with
    | mk id changes baseline =>
      have same := h ⟨id,changes,baseline⟩
      cases val : f ⟨id,changes,baseline⟩ <;> cases changes <;> cases baseline <;>
        simp_all [count, downside] <;> omega

theorem sharp (xs : List Block) :
    (∃ f, Coupled f ∧ count f xs = count Block.baseline xs + count upside xs) ∧
    (∃ f, Coupled f ∧ count Block.baseline xs = count f xs + count downside xs) := by
  have high : Coupled best := by intro b hb; simp [best, hb]
  have low : Coupled worst := by intro b hb; simp [worst, hb]
  suffices count best xs = count Block.baseline xs + count upside xs ∧
      count Block.baseline xs = count worst xs + count downside xs from
    ⟨⟨best,high,this.1⟩,⟨worst,low,this.2⟩⟩
  induction xs with
  | nil => simp [count]
  | cons b xs ih =>
    cases b with
    | mk _ c v =>
      cases c <;> cases v <;> simp [count, best, worst, upside, downside] at ih ⊢ <;> omega

end Contrast.Exposure
#print axioms Contrast.Exposure.sharp
