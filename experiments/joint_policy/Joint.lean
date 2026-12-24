import Std

/-! Resources are in fixed units. These lemmas model admission, not LLM accuracy. -/
namespace Joint

abbrev Budget := Fin 4 → Nat

def Affordable (limit reserve check repair : Budget) : Prop :=
  ∀ i, check i + repair i + reserve i ≤ limit i

theorem after_detection (limit reserve check repair actual : Budget)
    (admit : Affordable limit reserve check repair)
    (covered : ∀ i, actual i ≤ check i) :
    ∀ i, repair i + reserve i ≤ limit i - actual i := by
  intro i
  have := admit i
  have := covered i
  omega

theorem reject_if_short (limit reserve check repair : Budget)
    (i : Fin 4) (short : limit i < check i + repair i + reserve i) :
    ¬ Affordable limit reserve check repair :=
  fun admit => Nat.not_lt_of_ge (admit i) short

theorem reprice (limit reserve check repair spent newCheck : Budget)
    (sent : ∀ i, spent i ≤ limit i)
    (next : Affordable (fun i => limit i - spent i) reserve newCheck repair)
    (actual : ∀ i, check i ≤ newCheck i) :
    ∀ i, spent i + check i + repair i + reserve i ≤ limit i := by
  intro i
  have := sent i
  have := actual i
  have h := next i
  simp only at h
  omega

theorem more_probes_keep_witness {α : Type} (previous extra : List α)
    (failure : α → Prop) (h : ∃ x ∈ previous, failure x) :
    ∃ x ∈ previous ++ extra, failure x := by
  obtain ⟨x, hx, bad⟩ := h
  exact ⟨x, List.mem_append_left _ hx, bad⟩

end Joint
