import Std

/-! A finite decision with precomputed integer scores in millionths and four
    nonnegative resource quotes in fixed units. The zero option returns control
    to the owner. Estimates need not bound actual costs. -/
namespace RecoveryCost

abbrev Resources := Fin 4 → Nat

structure Action where
  id : Nat
  quote : Resources
  score : Int

def stop : Action := ⟨0, fun _ => 0, 0⟩

def Fits (room : Resources) (a : Action) : Prop := ∀ i, a.quote i ≤ room i

instance (room : Resources) (a : Action) : Decidable (Fits room a) := by
  unfold Fits
  infer_instance

def step (room : Resources) (best next : Action) : Action :=
  if Fits room next ∧ best.score < next.score then next else best

theorem finite_choice (room : Resources) (xs : List Action) (start : Action)
    (h : Fits room start) :
    let a := xs.foldl (step room) start
    Fits room a ∧ (a = start ∨ a ∈ xs) ∧ start.score ≤ a.score ∧
      ∀ b ∈ xs, Fits room b → b.score ≤ a.score := by
  induction xs generalizing start with
  | nil => simp [h]
  | cons x xs ih =>
    simp only [List.foldl_cons, List.mem_cons]
    by_cases hwin : Fits room x ∧ start.score < x.score
    · rw [show step room start x = x by simp [step, hwin]]
      obtain ⟨ok, member, lower, best⟩ := ih x hwin.1
      refine ⟨ok, Or.inr member, Int.le_trans (Int.le_of_lt hwin.2) lower, ?_⟩
      intro b hb fits
      rcases hb with rfl | tail
      · exact lower
      · exact best b tail fits
    · rw [show step room start x = start by simp [step, hwin]]
      obtain ⟨ok, member, lower, best⟩ := ih start h
      refine ⟨ok, member.imp_right Or.inr, lower, ?_⟩
      intro b hb fits
      rcases hb with rfl | tail
      · exact Int.le_trans (Int.le_of_not_gt (fun gt => hwin ⟨fits, gt⟩)) lower
      · exact best b tail fits

theorem choice_from_stop (room : Resources) (xs : List Action) :
    let a := xs.foldl (step room) stop
    Fits room a ∧ (a = stop ∨ a ∈ xs) ∧ 0 ≤ a.score ∧
      ∀ b ∈ xs, Fits room b → b.score ≤ a.score :=
  finite_choice room xs stop (fun _ => Nat.zero_le _)

theorem no_positive_gain (room : Resources) (xs : List Action)
    (h : ∀ a ∈ xs, Fits room a → a.score ≤ 0) :
    xs.foldl (step room) stop = stop := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hskip : ¬ (Fits room x ∧ stop.score < x.score) :=
      fun hw => Int.not_lt_of_ge (h x (by simp) hw.1) hw.2
    rw [List.foldl_cons, show step room stop x = stop by simp [step, hskip]]
    exact ih (fun a ha => h a (List.mem_cons_of_mem _ ha))

theorem reserve_if_covered (total reserve room spent : Resources) (a : Action)
    (limits : ∀ i, room i + reserve i ≤ total i)
    (fits : Fits room a) (covered : ∀ i, spent i ≤ a.quote i) :
    ∀ i, spent i + reserve i ≤ total i := by
  intro i
  exact Nat.le_trans (Nat.add_le_add_right (Nat.le_trans (covered i) (fits i)) _) (limits i)

end RecoveryCost
