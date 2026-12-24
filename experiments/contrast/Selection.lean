import Std

namespace Contrast

/- The list contains only eligible candidates, in generation order. A fully
   correct candidate matches the queried reference. No converse is assumed. -/
variable {α : Type} (correct : α → Prop) (passes : α → Bool)
  (sound : ∀ x, correct x → passes x = true)
  (badPrefix : List α) (first : α) (suffix : List α)
  (bad : ∀ x ∈ badPrefix, ¬ correct x) (good : correct first)

include sound good in
theorem selectFirst (reject : ∀ x ∈ badPrefix, passes x = false) :
    (badPrefix ++ first :: suffix).find? passes = some first := by
  induction badPrefix with
  | nil => simp [sound first good]
  | cons x xs ih =>
    have hx := reject x (by simp)
    have tail := ih (fun y hy => reject y (by simp [hy]))
    simpa [List.find?, hx] using tail

include bad in
theorem falseDelivery (miss : ¬ ∀ x ∈ badPrefix, passes x = false) :
    ∃ x ∈ badPrefix, (badPrefix ++ first :: suffix).find? passes = some x ∧
      passes x = true ∧ ¬ correct x := by
  induction badPrefix with
  | nil => simp at miss
  | cons x xs ih =>
    cases hx : passes x with
    | true => exact ⟨x, by simp, by simp [hx], hx, bad x (by simp)⟩
    | false =>
      obtain ⟨y, hy, selected, matchesProbe, wrong⟩ :=
        ih (fun y hy => bad y (by simp [hy])) (fun all => miss (by simp [hx]; exact all))
      exact ⟨y, by simp [hy], by simpa [List.find?, hx] using selected,
             matchesProbe, wrong⟩

include sound good bad in
theorem selectionIff :
    (∃ x, (badPrefix ++ first :: suffix).find? passes = some x ∧ correct x) ↔
      ∀ x ∈ badPrefix, passes x = false := by
  constructor
  · rintro ⟨x, selected, right⟩
    intro z hz
    cases hp : passes z with
    | false => rfl
    | true =>
      have miss : ¬ ∀ a ∈ badPrefix, passes a = false := by
        intro reject
        exact Bool.noConfusion (hp.symm.trans (reject z hz))
      obtain ⟨y, _, chosen, _, wrong⟩ :=
        falseDelivery correct passes badPrefix first suffix bad miss
      rw [selected] at chosen
      exact False.elim <| wrong (Option.some.inj chosen ▸ right)
  · intro reject
    exact ⟨first, selectFirst correct passes sound badPrefix first suffix good reject, good⟩

namespace Three

-- Two Boolean probes, both reference labels false. Only the middle row is correct.
abbrev Row := Bool × Bool
def bank : List Row := [(false, true), (false, false), (true, false)]
def answer (probe : Bool) (row : Row) := if probe then row.2 else row.1
def agrees (probe : Bool) (row : Row) := !(answer probe row)
def fullyCorrect (row : Row) := ∀ p : Bool, agrees p row = true

-- Count each unordered pair of positions exactly once.
def separation (probe : Bool) : List Row → Nat
  | [] => 0
  | x :: xs =>
    (xs.filter fun y => answer probe x != answer probe y).length + separation probe xs

def chosen := if separation false bank ≥ separation true bank then false else true

theorem tiedMaximum :
    bank.map (answer false) = [false, false, true] ∧
    bank.map (answer true) = [true, false, false] ∧
    (∀ p : Bool, separation p bank = 2) ∧ chosen = false ∧
    bank.find? (agrees chosen) = some (false, true) ∧
    ¬ fullyCorrect (false, true) ∧
    bank.find? (agrees true) = some (false, false) ∧
    fullyCorrect (false, false) := by
  unfold fullyCorrect
  decide

end Three
end Contrast

#print axioms Contrast.selectFirst
#print axioms Contrast.falseDelivery
#print axioms Contrast.selectionIff
#print axioms Contrast.Three.tiedMaximum
