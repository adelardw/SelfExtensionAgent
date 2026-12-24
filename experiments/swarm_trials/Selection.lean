import Std

/- A model of the replacement gate, not a proof of the Python runtime.
   A single world fixes all source dependencies and the public test predicate.
   The selector may be arbitrary, including adversarial or absent. -/
namespace CheckedSearch

variable {α : Type}

def choose (current : Bool) (check : α → Bool) (draft : α)
    (pool : List α) (pick : Nat) : α :=
  if current then
    let accepted := pool.filter check
    (accepted[pick]?).getD draft
  else draft

theorem stale_keeps_draft (check : α → Bool) (draft : α)
    (pool : List α) (pick : Nat) :
    choose false check draft pool pick = draft := by
  simp [choose]

theorem replacement (current : Bool) (check : α → Bool) (draft : α)
    (pool : List α) (pick : Nat)
    (changed : choose current check draft pool pick ≠ draft) :
    current = true ∧ choose current check draft pool pick ∈ pool ∧
    check (choose current check draft pool pick) = true := by
  cases current with
  | false => simp [choose] at changed
  | true =>
    simp only [choose, if_true] at changed ⊢
    cases h : (pool.filter check)[pick]? with
    | none => simp [h] at changed
    | some x =>
      have mem : x ∈ pool.filter check := List.mem_of_getElem? h
      exact ⟨True.intro, List.mem_filter.mp mem⟩

theorem public_nonregression (current : Bool) (check : α → Bool) (draft : α)
    (pool : List α) (pick : Nat) (ok : check draft = true) :
    check (choose current check draft pool pick) = true := by
  by_cases h : choose current check draft pool pick = draft
  · rw [h, ok]
  · exact (replacement current check draft pool pick h).2.2

-- Public nonregression alone cannot certify unobserved behavior.
theorem hidden_regression_possible :
    ∃ (publicTest finalTest : Bool → Bool) (draft : Bool) (pool : List Bool) (pick : Nat),
      publicTest draft = true ∧ finalTest draft = true ∧
      publicTest (choose true publicTest draft pool pick) = true ∧
      finalTest (choose true publicTest draft pool pick) = false := by
  exact ⟨fun _ => true, id, true, [false], 0, rfl, rfl, rfl, rfl⟩

-- The auxiliary admission bound is used before admitting ONE more child call.
theorem integration_reserve (limit usedMain usedAux floor : Nat)
    (admit : 0 < limit - usedAux - max floor (usedMain + min 3 floor)) :
    usedAux + 1 + floor ≤ limit ∧
    usedAux + 1 + usedMain + min 3 floor ≤ limit := by
  omega

#print axioms replacement
#print axioms public_nonregression
#print axioms hidden_regression_possible
#print axioms integration_reserve

end CheckedSearch
