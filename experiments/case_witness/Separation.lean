import Std

namespace Separation
variable {Case : Type}

def hit (anchor history : Case → Bool) (panel : List Case) : Bool :=
  panel.any (fun k => anchor k != history k)

/-- Adding a public test cannot erase a distinction. -/
theorem refine (a b : Case → Bool) (p q : List Case) (h : hit a b p = true) :
    hit a b (p ++ q) = true := by
  simp [hit] at h ⊢
  exact Or.inl h

/-- Count historical masks separated from the current proposal. -/
def cover (a : Case → Bool) (p : List Case) (hs : List (Case → Bool)) :=
  (hs.filter (fun b => hit a b p)).length

/-- Pointwise coverage has diminishing returns. No probabilistic model of LLMs. -/
theorem submodular (a : Case → Bool) (p q : List Case)
    (hs : List (Case → Bool)) (k : Case) :
    cover a (k :: (p ++ q)) hs + cover a p hs ≤
      cover a (p ++ q) hs + cover a (k :: p) hs := by
  induction hs with
  | nil => simp [cover]
  | cons b hs ih =>
    unfold cover at *
    have mono := refine a b p q
    have extend (s : List Case) : hit a b (k :: s) = ((a k != b k) || hit a b s) := by
      simp [hit]
    simp only [List.filter_cons, extend]
    cases h : hit a b p <;> cases g : hit a b (p ++ q) <;> cases d : (a k != b k) <;>
      simp [h,g] at mono ⊢ <;> omega

/-- A reference pass and a rejected candidate separated by an admitted case
    cannot be indistinguishable on the selected panel. -/
theorem witness (a b : Case → Bool) (p : List Case) (k : Case)
    (mem : k ∈ p) (fail : a k = false) (pass : b k = true) :
    hit a b p = true := by
  unfold hit
  apply List.any_eq_true.mpr
  exact ⟨k,mem,by simp [fail,pass]⟩
end Separation
