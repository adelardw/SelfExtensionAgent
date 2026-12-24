import Std

/- A read exposes a whole program row or one reference label. Program and
   Probe index the eligible bank and the tests covered by the certificate.
   Unobserved bits can vary freely. There is no promise of a full match. -/
namespace Contrast.Certificate

variable {Program Probe : Type}

structure World (Program Probe : Type) where
  output : Program → Probe → Bool
  label : Probe → Bool

def World.full (w : World Program Probe) (x : Program) : Prop :=
  ∀ p, w.output x p = w.label p

structure Transcript (Program Probe : Type) where
  actual : World Program Probe
  rows : Program → Prop
  labels : Probe → Prop

namespace Transcript
variable (t : Transcript Program Probe) (x : Program)

def compatible (w : World Program Probe) : Prop :=
  (∀ y, t.rows y → ∀ p, w.output y p = t.actual.output y p) ∧
  (∀ p, t.labels p → w.label p = t.actual.label p)

def guarantees (claim : World Program Probe → Prop) : Prop :=
  ∀ w, t.compatible w → claim w

theorem actualCompatible : t.compatible t.actual :=
  ⟨fun _ _ _ => rfl, fun _ _ => rfl⟩

-- An unread label can disagree with the selected row even if every row is known.
theorem allLabels (cert : t.guarantees fun w => w.full x) : ∀ p, t.labels p := by
  classical
  intro p
  apply Classical.byContradiction
  intro unread
  let alt : World Program Probe :=
    { t.actual with label := fun q =>
        if q = p then !(t.actual.output x p) else t.actual.label q }
  have compatible : t.compatible alt := by
    refine ⟨fun _ _ _ => rfl, fun q read => ?_⟩
    have ne : q ≠ p := fun eq => unread (eq ▸ read)
    exact if_neg ne
  have contra := cert alt compatible p
  cases h : t.actual.output x p <;> simp [alt, h] at contra

-- Empty test domains admit a vacuous success without reading any row.
theorem successIff :
    (t.guarantees fun w => w.full x) ↔
      ∀ p, t.rows x ∧ t.labels p ∧ t.actual.output x p = t.actual.label p := by
  classical
  constructor
  · intro cert p
    refine ⟨?_, t.allLabels x cert p, cert t.actual t.actualCompatible p⟩
    apply Classical.byContradiction
    intro unread
    let alt : World Program Probe :=
      { t.actual with output := fun y q =>
          if y = x then !(t.actual.label q) else t.actual.output y q }
    have compatible : t.compatible alt := by
      refine ⟨fun y read q => ?_, fun _ _ => rfl⟩
      have ne : y ≠ x := fun eq => unread (eq ▸ read)
      exact if_neg ne
    have contra := cert alt compatible p
    cases h : t.actual.label p <;> simp [alt, h] at contra
  · intro seen w hw p
    obtain ⟨row, label, same⟩ := seen p
    exact (hw.1 x row p).trans (same.trans (hw.2 p label).symm)

-- An unread program can be completed by copying the reference.
theorem failureRequiresRow (cert : t.guarantees fun w => ¬ w.full x) : t.rows x := by
  classical
  apply Classical.byContradiction
  intro unread
  let alt : World Program Probe :=
    { t.actual with output := fun y =>
        if y = x then t.actual.label else t.actual.output y }
  have compatible : t.compatible alt := by
    refine ⟨fun y read p => ?_, fun _ _ => rfl⟩
    have ne : y ≠ x := fun eq => unread (eq ▸ read)
    simp [alt, ne]
  exact cert alt compatible (fun p => by simp [alt])

def refuted : Prop :=
  t.rows x ∧ ∃ p, t.labels p ∧ t.actual.output x p ≠ t.actual.label p

-- If no observed label contradicts x, fill every unseen label from x.
theorem failureIff :
    (t.guarantees fun w => ¬ w.full x) ↔ t.refuted x := by
  classical
  constructor
  · intro cert
    refine ⟨t.failureRequiresRow x cert, ?_⟩
    apply Classical.byContradiction
    intro missing
    let alt : World Program Probe :=
      { t.actual with label := fun p =>
              if t.labels p then t.actual.label p else t.actual.output x p }
    have compatible : t.compatible alt :=
      ⟨fun _ _ _ => rfl, fun _ read => if_pos read⟩
    apply cert alt compatible
    intro p
    by_cases read : t.labels p
    · have eq : t.actual.output x p = t.actual.label p :=
        Classical.byContradiction fun ne => missing ⟨p, read, ne⟩
      simp [alt, read, eq]
    · simp [alt, read]
  · rintro ⟨row, p, label, ne⟩ w hw full
    exact ne ((hw.1 x row p).symm.trans ((full p).trans (hw.2 p label)))

theorem absenceIff :
    (t.guarantees fun w => ¬ ∃ y, w.full y) ↔ ∀ y, t.refuted y := by
  constructor
  · intro cert y
    exact (t.failureIff y).mp fun w hw matchY => cert w hw ⟨y, matchY⟩
  · rintro witnesses w hw ⟨y, matchY⟩
    exact (t.failureIff y).mpr (witnesses y) w hw matchY

-- For an ordered bank prefix ++ x :: suffix, nothing is required of the suffix.
theorem firstIff (prior : List Program) :
    (t.guarantees fun w => w.full x ∧ ∀ y ∈ prior, ¬ w.full y) ↔
      (∀ p, t.rows x ∧ t.labels p ∧ t.actual.output x p = t.actual.label p) ∧
      ∀ y ∈ prior, t.refuted y := by
  constructor
  · intro cert
    exact ⟨(t.successIff x).mp fun w hw => (cert w hw).1,
      fun y hy => (t.failureIff y).mp fun w hw => (cert w hw).2 y hy⟩
  · rintro ⟨seen, excluded⟩ w hw
    exact ⟨(t.successIff x).mpr seen w hw,
      fun y hy => (t.failureIff y).mpr (excluded y hy) w hw⟩

end Transcript
end Contrast.Certificate

#print axioms Contrast.Certificate.Transcript.allLabels
#print axioms Contrast.Certificate.Transcript.successIff
#print axioms Contrast.Certificate.Transcript.failureRequiresRow
#print axioms Contrast.Certificate.Transcript.failureIff
#print axioms Contrast.Certificate.Transcript.absenceIff
#print axioms Contrast.Certificate.Transcript.firstIff
